"""Entity index entry models."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr


class EntityIndexEntry(BaseModel):
    """A Home Assistant entity stored in the pre-embedded entity index."""

    entity_id: str = Field(..., description="HA entity ID (e.g., light.kitchen_ceiling)")
    friendly_name: str = Field(
        "",
        description=(
            "Name the index matches and speaks: the entity's own name for a user-named device entity "
            "(see app.entity.naming), else HA's friendly_name attribute."
        ),
    )
    ha_friendly_name: str | None = Field(
        None,
        description=(
            "HA's friendly_name attribute as received, for audit and the dashboard. None when unknown "
            "(entries built outside ingest). Not part of content_hash or embedding_text."
        ),
    )
    domain: str = Field("", description="HA domain (e.g., light, switch, climate)")
    area: str | None = Field(None, description="HA area/room ID assignment")
    area_name: str | None = Field(
        None,
        description="Human-readable area name resolved from the HA area registry.",
    )
    device_class: str | None = Field(None, description="HA device class")
    aliases: list[str] = Field(default_factory=list, description="HA per-entity aliases or user-defined aliases")
    device_name: str | None = Field(
        None,
        description="Parent device name resolved from the HA device registry.",
    )
    id_tokens: list[str] = Field(
        default_factory=list,
        description="Distinctive tokens parsed from entity_id (split on . and _).",
    )
    entity_category: str | None = Field(
        None,
        description=(
            "HA entity-registry entity_category when it is 'config' or 'diagnostic' (None otherwise); "
            "agent keyword recall skips such entities unless their name is spoken in full."
        ),
    )
    state: str | None = Field(None, description="Current runtime state for background readers that need it")
    has_date: bool = Field(False, description="input_datetime runtime flag")
    has_time: bool = Field(False, description="input_datetime runtime flag")
    supported_features: int | None = Field(
        None, exclude=True, description="Runtime assist_satellite feature mask. None means unknown, zero means none."
    )
    group_members: list[str] = Field(
        default_factory=list,
        exclude=True,
        repr=False,
        description="Runtime media player group in HA order. Check member visibility before use.",
    )
    _content_hash: str | None = PrivateAttr(default=None)

    @property
    def raw_friendly_name(self) -> str:
        """HA's friendly_name attribute; falls back to ``friendly_name`` when it is unknown."""
        return self.ha_friendly_name if self.ha_friendly_name is not None else self.friendly_name

    def with_name(self, name: str) -> EntityIndexEntry:
        """Copy of this entry with ``friendly_name`` replaced (cached content hash dropped)."""
        updated = self.model_copy(update={"friendly_name": name})
        updated._content_hash = None
        return updated

    @property
    def embedding_text(self) -> str:
        """Text representation used for embedding.

        Order favours the most distinctive tokens first so that the
        sentence-transformer can latch onto the human-readable name
        and the originating room before lower-signal fields.
        """
        parts: list[str] = []
        if self.friendly_name:
            parts.append(self.friendly_name)
        if self.area:
            parts.append(self.area)
        if self.area_name:
            parts.append(self.area_name)
        if self.id_tokens:
            parts.append(" ".join(self.id_tokens))
        if self.aliases:
            parts.append(" ".join(self.aliases))
        if self.device_name:
            parts.append(self.device_name)
        if self.domain:
            parts.append(self.domain)
        if self.device_class:
            parts.append(self.device_class)
        return " ".join(p for p in parts if p)

    @property
    def content_hash(self) -> str:
        """Stable SHA-256 of the identity-bearing fields.

        Used by the entity index to short-circuit redundant upserts on
        Home Assistant ``state_changed`` events whose runtime ``state``
        changed but whose identity (name, area, aliases, device, etc.)
        did not. ``None`` is coerced to ``""`` so the hash matches the
        coercion already done by ``EntityIndex._build_metadata``.
        """
        if self._content_hash is not None:
            return self._content_hash
        payload: dict[str, Any] = {
            "entity_id": self.entity_id or "",
            "friendly_name": self.friendly_name or "",
            "domain": self.domain or "",
            "area": self.area or "",
            "area_name": self.area_name or "",
            "device_class": self.device_class or "",
            "aliases": sorted(self.aliases or []),
            "device_name": self.device_name or "",
            "id_tokens": sorted(self.id_tokens or []),
        }
        # Only set for config / diagnostic entities, so the hash of every
        # other entity stays unchanged.
        if self.entity_category:
            payload["entity_category"] = self.entity_category
        if self.domain == "input_datetime":
            payload["state"] = self.state or ""
            payload["has_date"] = self.has_date
            payload["has_time"] = self.has_time
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
