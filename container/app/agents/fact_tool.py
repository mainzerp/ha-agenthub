"""One scoped operation on explicitly saved facts. The model never chooses the owner."""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.agents.base import sanitize_untrusted_text, wrap_untrusted_data
from app.agents.preferences import FactIntent, clean_memory_text
from app.agents.tool_calling import LocalTool
from app.db.repositories.facts import FactRepository

logger = logging.getLogger(__name__)


class _FactArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    operation: Literal["read", "list", "save", "forget"]
    reference: int = Field(default=0, ge=0, le=64, description="Local number of one matching topic, 0 for a new fact")
    topic: str = Field(default="", max_length=80, description="Short subject label for a new fact only")
    value: str = Field(default="", max_length=240, description="One durable fact from the request, only for save")

    @field_validator("topic", "value", mode="before")
    @classmethod
    def plain_text(cls, value: object) -> str:
        return clean_memory_text(value)


class FactTool:
    """Present only scoped topics for selection, keeping values out of the write prompt."""

    def __init__(self, owner: str, intent: FactIntent):
        self._owner = owner
        self._intent = intent
        self._rows: dict[int, tuple[str, dict]] = {}
        self._used = False
        self.outcome = "clarify"

    @property
    def confirmed(self) -> bool:
        return self.outcome in {"saved", "removed", "read", "listed"}

    async def context(self) -> str:
        topics = []
        scopes = ("personal", "household") if self._intent.scope == "both" else (self._intent.scope,)
        for scope in scopes:
            for row in await FactRepository.list_for(self._owner, household=scope == "household"):
                ref = len(self._rows) + 1
                self._rows[ref] = scope, row
                topics.append({"reference": ref, "scope": scope, "topic": sanitize_untrusted_text(row["topic"], 80)})
        index = wrap_untrusted_data(json.dumps(topics, ensure_ascii=False))
        return f"Allowed operation: {self._intent.action}. Scope: {self._intent.scope}. Available topics:\n{index}"

    def as_local_tool(self) -> LocalTool:
        return LocalTool(
            name="stored_fact",
            description="Use one allowed fact operation for this request. A read may list topic names instead.",
            parameters=_FactArgs.model_json_schema(),
            handler=self.execute,
        )

    async def execute(self, arguments: dict) -> str:
        if self._used or not self._owner:
            return "No further operations permitted."
        self._used = True
        try:
            args = _FactArgs.model_validate(arguments)
        except ValidationError:
            return self.outcome
        if self._intent.action == "read":
            if args.topic or args.value:
                return self.outcome
            if args.operation == "list" and not args.reference:
                self.outcome = "listed" if self._rows else "not_found"
                return self.outcome
            if args.operation != "read":
                return self.outcome
            if args.reference not in self._rows:
                self.outcome = "not_found"
                return self.outcome
            scope, row = self._rows[args.reference]
            self.outcome = "read"
            data = {"scope": scope, "value": sanitize_untrusted_text(row["value"], 240)}
            return wrap_untrusted_data(json.dumps(data, ensure_ascii=False))
        if args.operation != self._intent.action or self._intent.scope == "both":
            return self.outcome
        household = self._intent.scope == "household"
        fact_id = None
        topic = args.topic
        if args.reference:
            if args.reference not in self._rows or args.topic:
                return self.outcome
            _, row = self._rows[args.reference]
            fact_id, topic = row["id"], row["topic"]
        try:
            if args.operation == "save" and topic and args.value:
                saved = await FactRepository.save(self._owner, topic, args.value, household=household, fact_id=fact_id)
                self.outcome = "saved" if saved else "not_found"
            elif args.operation == "forget" and fact_id and not args.value:
                removed = await FactRepository.forget(self._owner, fact_id, household=household)
                self.outcome = "removed" if removed else "not_found"
        except Exception:
            logger.warning("Stored fact operation failed")
            self.outcome = "unavailable"
        return self.outcome
