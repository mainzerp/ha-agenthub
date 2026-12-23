"""One local tool for a single explicit preference-management turn."""

from __future__ import annotations

import json
import logging
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.agents.base import sanitize_untrusted_text, wrap_untrusted_data
from app.agents.preferences import PreferenceTurn, preference_repository
from app.agents.tool_calling import LocalTool

logger = logging.getLogger(__name__)


class _PreferenceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    operation: Literal["save", "list", "forget"]
    kind: Literal["station", "playlist", "music_player", "music", "lighting"] | None = None
    room: str = Field(default="", max_length=64, description="Explicit room name, or empty for a general default")
    value: str = Field(default="", max_length=160, description="Short preference value, only for save")

    @field_validator("room", "value", mode="before")
    @classmethod
    def clean_text(cls, value: object) -> str:
        if not isinstance(value, str) or any(unicodedata.category(c).startswith("C") for c in value):
            raise ValueError("Expected plain text")
        text = " ".join(value.split())
        if text != sanitize_untrusted_text(text) or (value and not text):
            raise ValueError("Invalid preference text")
        return text

    @field_validator("room", mode="before")
    @classmethod
    def normalize_room(cls, value: object) -> object:
        return value.casefold() if isinstance(value, str) else value


class PreferenceTool:
    """Keep the owner and the single-use guard outside the model's control."""

    def __init__(self, turn: PreferenceTurn) -> None:
        self._turn = turn
        self._used = False
        self.outcome = "clarify"

    @property
    def confirmed(self) -> bool:
        return self.outcome in {"saved", "removed", "listed"}

    def as_local_tool(self) -> LocalTool:
        return LocalTool(
            name="personal_preference",
            description="Save or forget one preference for the current person, or list their preferences. Call once.",
            parameters=_PreferenceArgs.model_json_schema(),
            handler=self.execute,
        )

    async def execute(self, arguments: dict) -> str:
        owner = self._turn.owner
        if not owner or not self._turn.manage:
            return "No identified user. Preferences unavailable."
        if self._used:
            return "No further operations allowed. Report only the first result."
        # Claim before any await. A list result can never authorize a subsequent write.
        self._used = True
        try:
            args = _PreferenceArgs.model_validate(arguments)
        except ValidationError:
            return self.outcome
        try:
            if args.operation == "list" and not (args.kind or args.room or args.value):
                rows = await preference_repository().list_for(owner)
                data = [{key: sanitize_untrusted_text(row[key]) for key in ("kind", "room", "value")} for row in rows]
                self.outcome = "listed"
                return wrap_untrusted_data(json.dumps(data, ensure_ascii=False))
            if args.operation == "save" and args.kind and args.value:
                await preference_repository().save(owner, args.kind, args.room, args.value)
                self.outcome = "saved"
            elif args.operation == "forget" and args.kind and not args.value:
                removed = await preference_repository().forget(owner, args.kind, args.room)
                self.outcome = "removed" if removed else "not_found"
        except Exception:
            logger.warning("Personal preference operation failed")
            self.outcome = "unavailable"
        return self.outcome
