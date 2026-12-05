"""GPU XGBoost + Multi-Core CPU LightGBM ensemble trained on [Chart Patterns + News]."""

import hashlib
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb

from hybrid_agent.core.models import Bar
from hybrid_agent.features.chart_features import ChartFeatureExtractor
from hybrid_agent.features.sentiment import SentimentResult
from hybrid_agent.models.experience import MarketExperienceRecord

DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    # Trend & Momentum
    "macd_line",
    "macd_signal",
    "macd_hist",
    "rsi_14",
    "roc_12",
    "adx_14",
    "plus_di_14",
    "minus_di_14",
    # Candlestick Reversal & Breakout Patterns
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "is_pin_bar_bull",
    "is_pin_bar_bear",
    "is_bullish_engulfing",
    "is_bearish_engulfing",
    # Multi-Horizon Returns (short, medium, long)
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "ret_50",
    "ret_100",
    # Support / Resistance & Volatility Regime
    "dist_high_20",
    "dist_low_20",
    "dist_high_100",
    "dist_low_100",
    "atr_pct",
    "close_to_ema20",
    "ema20_to_sma50",
    "sma50_slope",
    "bb_pct_b_20",
    "bb_bandwidth_20",
    # Causal News & Sentiment Impact (fed directly into model)
    "news_favorability",
    "news_confidence",
    "news_article_count",
)


@dataclass(frozen=True)
class ModelMetadata:
    """Versioned model persistence metadata for validation and auditability."""

    model_version: str
    symbol: str
    timeframe: str
    feature_names: tuple[str, ...]
    train_start: str
    train_end: str
    dataset_hash: str
    val_accuracy: float
    val_logloss: float
    created_at: str


@dataclass(frozen=True)
class ModelTrainingReport:
    """Summary metrics from fitting the regularized GPU+CPU ensemble."""

    samples: int
    positive_rate: float
    train_accuracy: float
    val_accuracy: float
    device_used: str
    feature_names: tuple[str, ...]
    val_logloss: float = 0.0
    purge_bars: int = 0
    embargo_bars: int = 0


class LightGBMSignalModel:
    """Regularized GPU (XGBoost CUDA) + CPU (LightGBM) ensemble for [Chart + News] prediction."""

    def __init__(
        self,
        feature_names: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
        *,
        n_estimators: int = 250,
        learning_rate: float = 0.03,
        max_depth: int = 3,
        num_leaves: int = 7,
        min_child_samples: int = 40,
        random_state: int = 42,
        use_gpu: bool = True,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.random_state = random_state
        self.use_gpu = use_gpu
        self._model: lgb.Booster | None = None
        self._xgb_model: xgb.Booster | None = None
        self._device_used: str = "cpu"
        self.metadata: ModelMetadata | None = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None or self._xgb_model is not None

    @classmethod
    def build_dataset(
        cls,
        bars: Sequence[Bar],
        sentiment_by_time: Mapping[datetime, float] | None = None,
        *,
        news_timeline: Mapping[datetime, SentimentResult] | None = None,
        horizon_bars: int = 10,
        min_return_threshold: float = 0.0,
        triple_barrier: bool = True,
        tp_atr_mult: float = 2.0,
        sl_atr_mult: float = 1.5,
        feature_names: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build causal (X, y) arrays using triple-barrier profit labels or fixed-horizon return."""
        if len(bars) <= horizon_bars + 50:
            raise ValueError(
                f"Need more than {horizon_bars + 50} bars to build dataset, got {len(bars)}"
            )

        ordered = sorted(bars, key=lambda b: b.end_time)
        chart_series = ChartFeatureExtractor.extract_series(ordered)
        rows: list[list[float]] = []
        labels: list[int] = []

        for i in range(len(ordered) - horizon_bars):
            feats = dict(chart_series[i])
            ts = ordered[i].end_time
            if news_timeline is not None and ts in news_timeline:
                nr = news_timeline[ts]
                feats["news_favorability"] = nr.score
                feats["news_confidence"] = nr.confidence
                feats["news_article_count"] = float(nr.article_count)
            else:
                fav = (sentiment_by_time or {}).get(ts, 0.0)
                feats["news_favorability"] = fav
                feats["news_confidence"] = abs(fav)
                feats["news_article_count"] = 1.0 if fav != 0.0 else 0.0

            if not all(k in feats for k in feature_names):
                continue

            entry_px = float(ordered[i].close)
            if entry_px <= 0.0:
                continue

            label = 0
            if triple_barrier and "atr_14" in feats and feats["atr_14"] > 0.0:
                atr = feats["atr_14"]
                tp_lvl = entry_px + tp_atr_mult * atr
                sl_lvl = entry_px - sl_atr_mult * atr
                hit = 0
                for j in range(i + 1, i + horizon_bars + 1):
                    # Conservative: check stop-loss first if both hit in same bar
                    if float(ordered[j].low) <= sl_lvl:
                        hit = 0
                        break
                    if float(ordered[j].high) >= tp_lvl:
                        hit = 1
                        break
                else:
                    hit = 1 if float(ordered[i + horizon_bars].close) > entry_px else 0
                label = hit
            else:
                future_close = float(ordered[i + horizon_bars].close)
                fwd_ret = (future_close - entry_px) / entry_px
                label = 1 if fwd_ret > min_return_threshold else 0

            rows.append([float(feats[k]) for k in feature_names])
            labels.append(label)

        if not rows:
            raise ValueError("No complete feature rows could be constructed from the supplied bars")

        return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int32)

    @classmethod
    def build_dataset_from_experience(
        cls,
        records: Sequence[MarketExperienceRecord],
        *,
        horizon_bars: int = 3,
        min_return_threshold: float = 0.0,
        feature_names: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build training dataset from accumulated live/paper ExperienceStore records."""
        if len(records) <= horizon_bars + 10:
            raise ValueError(f"Need more experience records to train, got {len(records)}")

        ordered = sorted(records, key=lambda r: r.timestamp)
        rows: list[list[float]] = []
        labels: list[int] = []
        for i in range(len(ordered) - horizon_bars):
            feats = ordered[i].features
            if not all(k in feats for k in feature_names):
                continue
            c0 = ordered[i].close_price
            c1 = ordered[i + horizon_bars].close_price
            fwd_ret = (c1 - c0) / c0 if c0 > 0 else 0.0
            rows.append([float(feats[k]) for k in feature_names])
            labels.append(1 if fwd_ret > min_return_threshold else 0)

        if not rows:
            raise ValueError("No complete feature rows in experience records")
        return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int32)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        purge_bars: int = 10,
        embargo_bars: int = 5,
    ) -> ModelTrainingReport:
        """Fit regularized XGBoost + LightGBM with purged/embargoed chronological validation."""
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected X shape (N, {len(self.feature_names)}), got {X.shape}")
        if len(X) < 10:
            raise ValueError(f"Need at least 10 training samples, got {len(X)}")

        # Purged & embargoed chronological 80/20 split so overlapping labels cannot leak
        val_split = max(int(len(X) * 0.8), len(X) - max(10, len(X) // 5))
        eff_purge = max(0, purge_bars)
        eff_embargo = max(0, embargo_bars)
        tr_end = val_split - eff_purge
        val_start = val_split + eff_embargo
        if tr_end >= 10 and val_start <= len(X) - 4:
            X_tr, y_tr = X[:tr_end], y[:tr_end]
            X_val, y_val = X[val_start:], y[val_start:]
        elif val_split >= len(X) - 2:
            eff_purge = 0
            eff_embargo = 0
            X_tr, y_tr, X_val, y_val = X, y, X, y
        else:
            eff_purge = 0
            eff_embargo = 0
            X_tr, y_tr = X[:val_split], y[:val_split]
            X_val, y_val = X[val_split:], y[val_split:]

        eff_min_child = min(self.min_child_samples, max(5, len(X_tr) // 10))

        # 1. Train LightGBM (multi-core CPU)
        tr_ds = lgb.Dataset(X_tr, label=y_tr, feature_name=list(self.feature_names))
        val_ds = lgb.Dataset(X_val, label=y_val, reference=tr_ds)
        lgb_params: dict[str, Any] = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "min_child_samples": eff_min_child,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "n_jobs": -1,
            "seed": self.random_state,
            "verbose": -1,
        }
        self._model = lgb.train(
            lgb_params,
            tr_ds,
            num_boost_round=self.n_estimators,
            valid_sets=[val_ds],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )

        # 2. Train XGBoost (GPU CUDA on RTX 4050 if available, fallback to CPU hist)
        dtrain = xgb.DMatrix(X_tr, label=y_tr, feature_names=list(self.feature_names))
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(self.feature_names))
        xgb_base_params: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": float(eff_min_child),
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "seed": self.random_state,
        }
        if self.use_gpu:
            try:
                gpu_params = {**xgb_base_params, "device": "cuda"}
                self._xgb_model = xgb.train(
                    gpu_params,
                    dtrain,
                    num_boost_round=self.n_estimators,
                    evals=[(dval, "val")],
                    early_stopping_rounds=25,
                    verbose_eval=False,
                )
                self._device_used = "cuda+cpu"
            except xgb.core.XGBoostError:
                cpu_params = {**xgb_base_params, "device": "cpu", "nthread": -1}
                self._xgb_model = xgb.train(
                    cpu_params,
                    dtrain,
                    num_boost_round=self.n_estimators,
                    evals=[(dval, "val")],
                    early_stopping_rounds=25,
                    verbose_eval=False,
                )
                self._device_used = "cpu"
        else:
            cpu_params = {**xgb_base_params, "device": "cpu", "nthread": -1}
            self._xgb_model = xgb.train(
                cpu_params,
                dtrain,
                num_boost_round=self.n_estimators,
                evals=[(dval, "val")],
                early_stopping_rounds=25,
                verbose_eval=False,
            )
            self._device_used = "cpu"

        tr_probs = self._predict_batch(X_tr)
        val_probs = self._predict_batch(X_val)
        tr_acc = float(np.mean((tr_probs >= 0.5).astype(np.int32) == y_tr))
        val_acc = float(np.mean((val_probs >= 0.5).astype(np.int32) == y_val))
        clipped = np.clip(val_probs, 1e-7, 1.0 - 1e-7)
        val_ll = float(-np.mean(y_val * np.log(clipped) + (1 - y_val) * np.log(1 - clipped)))
        return ModelTrainingReport(
            samples=len(y),
            positive_rate=float(np.mean(y)),
            train_accuracy=tr_acc,
            val_accuracy=val_acc,
            device_used=self._device_used,
            feature_names=self.feature_names,
            val_logloss=val_ll,
            purge_bars=eff_purge,
            embargo_bars=eff_embargo,
        )

    def _predict_batch(self, X: np.ndarray) -> np.ndarray:
        probs_list: list[np.ndarray] = []
        if self._model is not None:
            probs_list.append(np.asarray(self._model.predict(X), dtype=np.float64))
        if self._xgb_model is not None:
            dm = xgb.DMatrix(X, feature_names=list(self.feature_names))
            probs_list.append(np.asarray(self._xgb_model.predict(dm), dtype=np.float64))
        if not probs_list:
            return np.full(len(X), 0.5, dtype=np.float64)
        return np.mean(probs_list, axis=0)

    def predict_up_probability(
        self,
        features: Mapping[str, float],
        sentiment_score: float = 0.0,
        news_confidence: float = 0.0,
        news_article_count: int = 0,
    ) -> float | None:
        """Predict ensemble probability [0.0, 1.0] of favorable upward move."""
        if not self.is_fitted:
            return None

        merged = dict(features)
        merged.setdefault("news_favorability", sentiment_score)
        merged.setdefault("news_confidence", news_confidence)
        merged.setdefault("news_article_count", float(news_article_count))
        if not all(k in merged for k in self.feature_names):
            return None

        vec = np.asarray([[float(merged[k]) for k in self.feature_names]], dtype=np.float64)
        return float(self._predict_batch(vec)[0])

    def save(
        self,
        path: str | Path,
        *,
        symbol: str = "UNKNOWN",
        timeframe: str = "1d",
        train_start: str = "",
        train_end: str = "",
        dataset_hash: str = "",
        val_accuracy: float = 0.0,
        val_logloss: float = 0.0,
    ) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = self.metadata or ModelMetadata(
            model_version="2.0",
            symbol=symbol.upper(),
            timeframe=timeframe,
            feature_names=self.feature_names,
            train_start=train_start,
            train_end=train_end,
            dataset_hash=dataset_hash
            or hashlib.sha256(str(self.feature_names).encode()).hexdigest()[:16],
            val_accuracy=val_accuracy,
            val_logloss=val_logloss,
            created_at=datetime.now(UTC).isoformat(),
        )
        self.metadata = meta
        payload: dict[str, Any] = {
            "feature_names": self.feature_names,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "random_state": self.random_state,
            "use_gpu": self.use_gpu,
            "device_used": self._device_used,
            "model": self._model,
            "xgb_model": self._xgb_model,
            "metadata": meta,
        }
        with target.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(
        cls, path: str | Path, *, expected_timeframe: str | None = None
    ) -> "LightGBMSignalModel":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        meta = payload.get("metadata")
        if (
            expected_timeframe is not None
            and isinstance(meta, ModelMetadata)
            and meta.timeframe != expected_timeframe
        ):
            raise ValueError(
                f"Model timeframe mismatch: expected {expected_timeframe}, got {meta.timeframe}"
            )
        instance = cls(
            feature_names=payload["feature_names"],
            n_estimators=payload.get("n_estimators", 250),
            learning_rate=payload.get("learning_rate", 0.03),
            max_depth=payload.get("max_depth", 3),
            num_leaves=payload.get("num_leaves", 7),
            min_child_samples=payload.get("min_child_samples", 40),
            random_state=payload.get("random_state", 42),
            use_gpu=payload.get("use_gpu", True),
        )
        instance._model = payload.get("model")
        instance._xgb_model = payload.get("xgb_model")
        instance._device_used = payload.get("device_used", "cpu")
        instance.metadata = meta if isinstance(meta, ModelMetadata) else None
        return instance
