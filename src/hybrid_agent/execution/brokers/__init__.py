"""Broker adapters for Paper, XM MetaTrader 5, Alpaca, and CCXT Crypto markets."""

from hybrid_agent.execution.brokers.alpaca import AlpacaBroker, AlpacaConfig
from hybrid_agent.execution.brokers.ccxt_broker import CCXTBroker, CCXTConfig
from hybrid_agent.execution.brokers.mt5 import MT5Broker, MT5Config
from hybrid_agent.execution.brokers.paper import PaperBroker

__all__ = [
    "AlpacaBroker",
    "AlpacaConfig",
    "CCXTBroker",
    "CCXTConfig",
    "MT5Broker",
    "MT5Config",
    "PaperBroker",
]
