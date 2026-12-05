"""Deterministic priority event queue for historical backtesting."""

import heapq
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from hybrid_agent.core.constants import TemporalOrderViolationError
from hybrid_agent.core.events import BaseEvent
from hybrid_agent.core.models import validate_utc_timestamp
from hybrid_agent.execution.backtest.clock import SimulationClock
from hybrid_agent.execution.backtest.events import EventPriority
from hybrid_agent.execution.backtest.exceptions import (
    EmptyQueueError,
    ForgedPublicationTokenError,
    InvalidEventPriorityError,
    RepeatedPublicationTokenError,
    RetroactiveEventError,
    SequenceIdOverflowError,
    StalePublicationTokenError,
    UnknownPublicationTokenError,
)

# Unsigned 64-bit integer limit: 2**64 - 1
MAX_SEQUENCE_ID: int = (1 << 64) - 1


@dataclass(order=True, frozen=True)
class PrioritizedEvent:
    """Heap-sortable wrapper prioritizing events by (timestamp, priority, sequence_id).

    The underlying event is excluded from comparisons to guarantee 100% deterministic
    ordering based strictly on temporal milestones and monotonic sequence IDs.
    """

    timestamp: datetime
    priority: int
    sequence_id: int
    event: BaseEvent = field(compare=False)


@dataclass(frozen=True)
class PublicationBatchToken:
    """Opaque capability token for non-empty atomic EventQueue batch publication."""

    token_id: str
    queue_id: str
    count: int
    first_sequence_id: int
    last_sequence_id: int
    expected_sequence_counter: int
    staged_schedule_generation: int
    staged_token_epoch: int


@dataclass(frozen=True)
class EmptyPublicationBatchToken:
    """Opaque capability token for zero-item EventQueue batch publication."""

    token_id: str
    queue_id: str
    staged_token_epoch: int
    count: int = 0


@dataclass(frozen=True)
class _InternalPublicationBatch:
    token: PublicationBatchToken
    replacement_heap: list[PrioritizedEvent]


@dataclass(frozen=True)
class EventQueueRollbackSnapshot:
    """Deeply immutable rollback snapshot of EventQueue pre-dispatch state."""

    heap_items: tuple[PrioritizedEvent, ...]
    sequence_counter: int
    current_dispatch_timestamp: datetime | None
    current_dispatch_priority: int | None
    schedule_generation: int
    reset_epoch: int


class EventQueue:
    """Deterministic, priority-ordered event queue for historical market simulations."""

    def __init__(self, clock: SimulationClock | None = None) -> None:
        """Initialize the EventQueue with an optional external SimulationClock."""
        self._clock: SimulationClock = clock if clock is not None else SimulationClock()
        self._queue_id: str = uuid.uuid4().hex
        self._heap: list[PrioritizedEvent] = []
        self._sequence_counter: int = 0
        self._current_dispatch_timestamp: datetime | None = None
        self._current_dispatch_priority: int | None = None
        self._schedule_generation: int = 0
        self._reset_epoch: int = 0
        self._token_epoch: int = 0
        self._pending_tokens: dict[
            str, tuple[PublicationBatchToken, _InternalPublicationBatch]
        ] = {}
        self._pending_empty_tokens: dict[str, EmptyPublicationBatchToken] = {}
        self._consumed_or_discarded_tokens: set[str] = set()

    @property
    def clock(self) -> SimulationClock:
        """Return the simulation clock associated with this event queue."""
        return self._clock

    @property
    def schedule_generation(self) -> int:
        return self._schedule_generation

    @property
    def reset_epoch(self) -> int:
        return self._reset_epoch

    @property
    def token_epoch(self) -> int:
        return self._token_epoch

    def __len__(self) -> int:
        """Return the number of events currently waiting in the queue."""
        return len(self._heap)

    def is_empty(self) -> bool:
        """Return True if no events remain in the queue."""
        return len(self._heap) == 0

    def _validate_and_normalize_event(
        self, event: BaseEvent, priority: EventPriority | int
    ) -> tuple[datetime, int]:
        if not isinstance(event, BaseEvent):
            raise TypeError(f"Expected BaseEvent instance, got {type(event).__name__}")

        try:
            p_val = int(priority)
        except (ValueError, TypeError) as e:
            raise InvalidEventPriorityError(f"Invalid priority value: {priority}") from e

        if p_val < 1 or p_val > 8:
            raise InvalidEventPriorityError(f"Priority must be between 1 and 8 (got {p_val})")

        event_time = validate_utc_timestamp(event.timestamp)

        if self._clock.is_initialized:
            clock_time = self._clock.now()
            if event_time < clock_time:
                raise TemporalOrderViolationError(
                    f"Temporal causality violation: Cannot enqueue event at past timestamp "
                    f"{event_time.isoformat()} when simulation clock is at {clock_time.isoformat()}"
                )

        if (
            self._current_dispatch_timestamp is not None
            and event_time == self._current_dispatch_timestamp
            and self._current_dispatch_priority is not None
            and p_val < self._current_dispatch_priority
        ):
            raise RetroactiveEventError(
                f"Retroactive event violation: Cannot enqueue priority {p_val} event at timestamp "
                f"{event_time.isoformat()} because priority {self._current_dispatch_priority} "
                f"has already been dispatched or is currently executing."
            )

        return event_time, p_val

    def enqueue(self, event: BaseEvent, priority: EventPriority | int) -> PrioritizedEvent:
        """Enqueue an event with a validated priority and assign an unsigned 64-bit sequence ID."""
        event_time, p_val = self._validate_and_normalize_event(event, priority)

        if self._sequence_counter > MAX_SEQUENCE_ID:
            raise SequenceIdOverflowError(
                f"EventQueue sequence ID counter exceeded unsigned 64-bit integer maximum ({MAX_SEQUENCE_ID})"
            )

        seq_id = self._sequence_counter
        self._sequence_counter += 1

        prioritized = PrioritizedEvent(
            timestamp=event_time,
            priority=p_val,
            sequence_id=seq_id,
            event=event,
        )
        heapq.heappush(self._heap, prioritized)
        self._schedule_generation += 1
        return prioritized

    def prepare_publication_batch(
        self,
        items: Sequence[tuple[BaseEvent, EventPriority | int]],
    ) -> PublicationBatchToken | EmptyPublicationBatchToken:
        """Validate and stage an atomic publication batch without mutating queue state."""
        n = len(items)
        token_id = uuid.uuid4().hex
        if n == 0:
            empty_tok = EmptyPublicationBatchToken(
                token_id=token_id,
                queue_id=self._queue_id,
                staged_token_epoch=self._token_epoch,
            )
            self._pending_empty_tokens[token_id] = empty_tok
            return empty_tok

        s = self._sequence_counter
        if s > MAX_SEQUENCE_ID or n > (MAX_SEQUENCE_ID + 1 - s):
            raise SequenceIdOverflowError(
                f"EventQueue sequence ID counter would exceed unsigned 64-bit integer maximum ({MAX_SEQUENCE_ID})"
            )

        replacement_heap = list(self._heap)
        first_seq = s
        next_seq = s
        for event, priority in items:
            event_time, p_val = self._validate_and_normalize_event(event, priority)
            heapq.heappush(
                replacement_heap,
                PrioritizedEvent(
                    timestamp=event_time,
                    priority=p_val,
                    sequence_id=next_seq,
                    event=event,
                ),
            )
            next_seq += 1

        tok = PublicationBatchToken(
            token_id=token_id,
            queue_id=self._queue_id,
            count=n,
            first_sequence_id=first_seq,
            last_sequence_id=next_seq - 1,
            expected_sequence_counter=next_seq,
            staged_schedule_generation=self._schedule_generation,
            staged_token_epoch=self._token_epoch,
        )
        batch = _InternalPublicationBatch(token=tok, replacement_heap=replacement_heap)
        self._pending_tokens[token_id] = (tok, batch)
        return tok

    def commit_publication(
        self,
        token: PublicationBatchToken | EmptyPublicationBatchToken,
    ) -> int:
        """Atomically commit a prepared publication batch via irrevocable heap swap."""
        if isinstance(token, EmptyPublicationBatchToken):
            if token.token_id in self._consumed_or_discarded_tokens:
                raise RepeatedPublicationTokenError(
                    f"EmptyPublicationBatchToken '{token.token_id}' already consumed or discarded"
                )
            reg_empty = self._pending_empty_tokens.get(token.token_id)
            if reg_empty is None:
                raise UnknownPublicationTokenError(
                    f"Unknown EmptyPublicationBatchToken '{token.token_id}'"
                )
            if token is not reg_empty:
                raise ForgedPublicationTokenError(
                    "EmptyPublicationBatchToken failed identity check"
                )
            if self._token_epoch != token.staged_token_epoch:
                raise StalePublicationTokenError(
                    f"Stale token epoch: expected {self._token_epoch}, got {token.staged_token_epoch}"
                )
            self._pending_empty_tokens.pop(token.token_id)
            self._consumed_or_discarded_tokens.add(token.token_id)
            return 0

        if not isinstance(token, PublicationBatchToken):
            raise TypeError(f"Expected PublicationBatchToken, got {type(token).__name__}")

        if token.token_id in self._consumed_or_discarded_tokens:
            raise RepeatedPublicationTokenError(
                f"PublicationBatchToken '{token.token_id}' already consumed or discarded"
            )

        entry = self._pending_tokens.get(token.token_id)
        if entry is None:
            raise UnknownPublicationTokenError(f"Unknown PublicationBatchToken '{token.token_id}'")

        registered_token, internal_batch = entry
        if token is not registered_token:
            raise ForgedPublicationTokenError("PublicationBatchToken failed object identity check")

        if self._token_epoch != token.staged_token_epoch:
            raise StalePublicationTokenError(
                f"Stale token epoch: expected {self._token_epoch}, got {token.staged_token_epoch}"
            )
        if self._schedule_generation != token.staged_schedule_generation:
            raise StalePublicationTokenError(
                f"Stale schedule generation: expected {self._schedule_generation}, got {token.staged_schedule_generation}"
            )

        ref = internal_batch.token
        if (
            token.count != ref.count
            or token.first_sequence_id != ref.first_sequence_id
            or token.last_sequence_id != ref.last_sequence_id
            or token.expected_sequence_counter != ref.expected_sequence_counter
            or token.queue_id != ref.queue_id
        ):
            raise ForgedPublicationTokenError("PublicationBatchToken metadata mismatch")

        # Irrevocable point of no return: swap heap and invalidate outstanding tokens
        self._heap = internal_batch.replacement_heap
        self._sequence_counter = token.expected_sequence_counter
        self._schedule_generation += 1
        self._token_epoch += 1
        self._consumed_or_discarded_tokens.update(self._pending_tokens.keys())
        self._consumed_or_discarded_tokens.update(self._pending_empty_tokens.keys())
        self._pending_tokens.clear()
        self._pending_empty_tokens.clear()
        return token.count

    def discard_publication(
        self,
        token: PublicationBatchToken | EmptyPublicationBatchToken,
    ) -> None:
        """Discard a pending publication token without mutating heap or schedule generation."""
        if token.token_id in self._consumed_or_discarded_tokens:
            raise RepeatedPublicationTokenError(
                f"Token '{token.token_id}' already consumed or discarded"
            )
        if isinstance(token, EmptyPublicationBatchToken):
            reg = self._pending_empty_tokens.get(token.token_id)
            if reg is None:
                raise UnknownPublicationTokenError(
                    f"Unknown EmptyPublicationBatchToken '{token.token_id}'"
                )
            if token is not reg:
                raise ForgedPublicationTokenError(
                    "EmptyPublicationBatchToken failed identity check"
                )
            self._pending_empty_tokens.pop(token.token_id)
            self._consumed_or_discarded_tokens.add(token.token_id)
            return

        if not isinstance(token, PublicationBatchToken):
            raise TypeError(f"Expected PublicationBatchToken, got {type(token).__name__}")
        entry = self._pending_tokens.get(token.token_id)
        if entry is None:
            raise UnknownPublicationTokenError(f"Unknown PublicationBatchToken '{token.token_id}'")
        registered_token, _ = entry
        if token is not registered_token:
            raise ForgedPublicationTokenError("PublicationBatchToken failed object identity check")
        self._pending_tokens.pop(token.token_id)
        self._consumed_or_discarded_tokens.add(token.token_id)

    def peek(self) -> PrioritizedEvent | None:
        """Inspect the next event to be dispatched without popping it."""
        if not self._heap:
            return None
        return self._heap[0]

    def pop(self) -> PrioritizedEvent:
        """Pop and return the highest-priority event from the queue."""
        if not self._heap:
            raise EmptyQueueError("Cannot pop from an empty EventQueue")

        item = heapq.heappop(self._heap)
        self._clock.advance_to(item.timestamp)

        self._current_dispatch_timestamp = item.timestamp
        self._current_dispatch_priority = item.priority
        self._schedule_generation += 1
        return item

    def snapshot_state(self) -> EventQueueRollbackSnapshot:
        """Capture an immutable pre-dispatch rollback snapshot of EventQueue state."""
        return EventQueueRollbackSnapshot(
            heap_items=tuple(self._heap),
            sequence_counter=self._sequence_counter,
            current_dispatch_timestamp=self._current_dispatch_timestamp,
            current_dispatch_priority=self._current_dispatch_priority,
            schedule_generation=self._schedule_generation,
            reset_epoch=self._reset_epoch,
        )

    def restore_state(self, snapshot: EventQueueRollbackSnapshot) -> None:
        """Restore EventQueue state from an EventQueueRollbackSnapshot and advance token_epoch."""
        self._heap = list(snapshot.heap_items)
        heapq.heapify(self._heap)
        self._sequence_counter = snapshot.sequence_counter
        self._current_dispatch_timestamp = snapshot.current_dispatch_timestamp
        self._current_dispatch_priority = snapshot.current_dispatch_priority
        self._schedule_generation = snapshot.schedule_generation + 1
        self._reset_epoch = snapshot.reset_epoch
        self._consumed_or_discarded_tokens.update(self._pending_tokens.keys())
        self._consumed_or_discarded_tokens.update(self._pending_empty_tokens.keys())
        self._pending_tokens.clear()
        self._pending_empty_tokens.clear()
        self._token_epoch += 1

    def clear(self) -> None:
        """Clear all pending events from the queue."""
        self._heap.clear()
        self._schedule_generation += 1
        self._reset_epoch += 1
        self._token_epoch += 1
        self._pending_tokens.clear()
        self._pending_empty_tokens.clear()

    def reset(self) -> None:
        """Reset all queue state, sequence counter, and dispatch pointers."""
        self._heap.clear()
        self._sequence_counter = 0
        self._current_dispatch_timestamp = None
        self._current_dispatch_priority = None
        self._schedule_generation += 1
        self._reset_epoch += 1
        self._token_epoch += 1
        self._pending_tokens.clear()
        self._pending_empty_tokens.clear()
        self._consumed_or_discarded_tokens.clear()
