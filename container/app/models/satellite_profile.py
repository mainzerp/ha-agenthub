"""Per-satellite settings stored as one JSON profile per Home Assistant device_id.

Stored rows are read with ``extra="ignore"`` so a profile written by a newer
build (with fields this build does not know) still loads after a downgrade.
A field is added only together with the code that reads it.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

MEDIA_PLAYER_ENTITY_PATTERN = r"^media_player\.[a-z0-9_]+$"

MediaPlayerEntityId = Annotated[str, StringConstraints(pattern=MEDIA_PLAYER_ENTITY_PATTERN)]


class SatelliteProfile(BaseModel):
    """Settings for one Assist satellite device."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    # media_player the user prefers for music started from this satellite.
    preferred_player: MediaPlayerEntityId | None = None
    # media_player that plays through this satellite's own speaker (for example
    # its Music Assistant player), treated like an automatic Music Assistant link.
    linked_player: MediaPlayerEntityId | None = None

    def is_empty(self) -> bool:
        """True when every field is unset (the stored row is then deleted)."""
        return not self.model_dump(exclude_none=True)
