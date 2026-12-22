"""Per-satellite settings stored as one JSON profile per Home Assistant device_id.

Stored rows are read with ``extra="ignore"`` so a profile written by a newer
build (with fields this build does not know) still loads after a downgrade.
A field is added only together with the code that reads it.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

DEVICE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
MEDIA_PLAYER_ENTITY_PATTERN = r"^media_player\.[a-z0-9_]+$"

MediaPlayerEntityId = Annotated[str, StringConstraints(pattern=MEDIA_PLAYER_ENTITY_PATTERN)]


class TimerEscalation(BaseModel):
    """One announcement target for a timer that keeps ringing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_device_id: str = Field(pattern=DEVICE_ID_PATTERN)
    delay_seconds: int = Field(default=30, strict=True, ge=5, le=600)


class SatelliteProfile(BaseModel):
    """Settings for one Assist satellite device."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    # media_player the user prefers for music started from this satellite.
    preferred_player: MediaPlayerEntityId | None = None
    # media_player that plays through this satellite's own speaker (for example
    # its Music Assistant player), treated like an automatic Music Assistant link.
    linked_player: MediaPlayerEntityId | None = None
    # Keep the existing player-only profile shape while escalation is disabled.
    timer_escalation: TimerEscalation | None = Field(default=None, exclude_if=lambda value: value is None)

    def is_empty(self) -> bool:
        """True when every field is unset (the stored row is then deleted)."""
        return not self.model_dump(exclude_none=True)
