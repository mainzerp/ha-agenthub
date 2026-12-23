"""Scope conversational state without changing the HA or voice correlation ID."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from app.agents.preferences import PreferenceTurn


@dataclass(slots=True)
class ConversationIdentity:
    """One per pipeline turn. Resolve the profile before the first scoped lookup."""

    user_id: str | None
    speaker_profile_id: int | None = None
    isolated_turn: str | None = field(default=None, init=False)
    preferences: "PreferenceTurn | None" = field(default=None, init=False, repr=False)

    def isolate(self) -> None:
        """Never put a timed-out speaker's exchange into the shared unknown history."""
        self.isolated_turn = uuid4().hex


_identity: ContextVar[ConversationIdentity | None] = ContextVar("conversation_identity", default=None)
ConversationKey = str | tuple[str, str] | tuple[str, str | None, str]
_device: ContextVar[str | None] = ContextVar("conversation_device", default=None)


@contextmanager
def conversation_identity(identity: ConversationIdentity) -> Iterator[None]:
    """Rebind the same turn identity for every step of a streamed response."""
    token = _identity.set(identity)
    try:
        yield
    finally:
        _identity.reset(token)


def current_identity() -> ConversationIdentity | None:
    return _identity.get()


def history_scope() -> str:
    """Keep even anonymous turns distinct from legacy rows with unknown ownership."""
    identity = current_identity()
    if identity and identity.isolated_turn:
        return f"isolated:{identity.isolated_turn}"
    owner = (identity.user_id, identity.speaker_profile_id) if identity else (None, None)
    return json.dumps(owner, separators=(",", ":"))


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
    identity = current_identity()
    if identity and (identity.user_id is not None or identity.speaker_profile_id is not None or identity.isolated_turn):
        return conversation_id, device_id, history_scope()
    return (conversation_id, device_id) if device_id else conversation_id
