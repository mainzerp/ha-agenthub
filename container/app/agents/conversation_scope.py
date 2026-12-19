"""Scope conversational state without changing the HA or voice correlation ID."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

ConversationKey = str | tuple[str, str]
_device: ContextVar[str | None] = ContextVar("conversation_device", default=None)


@contextmanager
def conversation_device(device_id: str | None) -> Iterator[None]:
    """Bind the origin while the orchestrator runs, including its child tasks."""
    token = _device.set(device_id or None)
    try:
        yield
    finally:
        _device.reset(token)


def current_device_id() -> str | None:
    return _device.get()


def conversation_key(conversation_id: str) -> ConversationKey:
    """A tuple cannot collide with any caller-supplied conversation string."""
    device_id = current_device_id()
    return (conversation_id, device_id) if device_id else conversation_id
