"""Bound personal defaults to the current domain and its visible candidates."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from app.agents.base import sanitize_untrusted_text, wrap_untrusted_data
from app.agents.preferences import PREFERENCE_KINDS, current_preferences

if TYPE_CHECKING:
    from app.models.entity_index import EntityIndexEntry


def _player_matches(value: str, candidates: list[EntityIndexEntry]) -> list[str]:
    """Keep every matching visible player for the LLM, without selecting a target."""
    name = value.casefold()
    return [
        entry.entity_id
        for entry in candidates
        if entry.entity_id.startswith("media_player.")
        and entry.state != "unavailable"
        and (
            name == entry.entity_id.casefold()
            or name == (entry.friendly_name or "").casefold()
            or any(name == alias.casefold() for alias in entry.aliases or ())
        )
    ]


def preferred_player_ids(candidates: list[EntityIndexEntry]) -> set[str]:
    """Keep visible preferences recallable even without a matching query token."""
    turn = current_preferences()
    if not turn:
        return set()
    return {
        entity_id
        for item in turn.items
        if item["kind"] == "music_player"
        for entity_id in _player_matches(item["value"], candidates)
    }


def preference_hints(agent_id: str, candidates: list[EntityIndexEntry]) -> str | None:
    """Render relevant untrusted data only. Never copy a stored player ID into a prompt."""
    turn = current_preferences()
    kinds = PREFERENCE_KINDS.get(agent_id)
    if not turn or not kinds:
        return None
    hints = []
    for item in turn.items:
        kind = item["kind"]
        if kind not in kinds:
            continue
        room = sanitize_untrusted_text(item["room"], 64)
        if kind == "music_player":
            players = _player_matches(item["value"], candidates)
            if players:
                hints.append({"room": room, "music_player_candidates": players})
        else:
            hints.append({"room": room, kind: sanitize_untrusted_text(item["value"], 160)})
    if not hints:
        return None
    return wrap_untrusted_data(json.dumps(hints, ensure_ascii=False))
