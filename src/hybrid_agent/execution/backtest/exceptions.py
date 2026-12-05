"""Exception types for the backtest execution engine."""

from hybrid_agent.core.constants import TemporalOrderViolationError


class ClockNotInitializedError(RuntimeError):
    """Raised when an operation requires an initialized SimulationClock."""


class EmptyQueueError(IndexError):
    """Raised when an attempt is made to pop from an empty EventQueue."""


class RetroactiveEventError(TemporalOrderViolationError):
    """Raised when an event is enqueued retroactively at or before an already executed stage."""


class InvalidEventPriorityError(ValueError):
    """Raised when an event is enqueued with an unrecognized or out-of-range priority."""


class SequenceIdOverflowError(OverflowError):
    """Raised when the EventQueue sequence ID counter reaches the maximum unsigned 64-bit integer limit (2**64 - 1)."""


class PublicationTokenError(RuntimeError):
    """Base error for EventQueue publication token validation failures."""


class UnknownPublicationTokenError(PublicationTokenError):
    """Raised when a publication token is not registered in EventQueue."""


class ForgedPublicationTokenError(PublicationTokenError):
    """Raised when a token fails queue-owned object identity verification."""


class StalePublicationTokenError(PublicationTokenError):
    """Raised when a token's schedule generation or token epoch is stale."""


class RepeatedPublicationTokenError(PublicationTokenError):
    """Raised when a token has already been committed or discarded."""


class CommissionCommitMismatchError(RuntimeError):
    """Raised when committed commission differs from validated CommissionPreview."""


class UnsupportedEventTypeError(TypeError):
    """Raised when EngineCoordinator receives an unsupported event type."""


class EngineHaltedError(RuntimeError):
    """Raised when EngineCoordinator is permanently HALTED after a rollback/reset failure."""
