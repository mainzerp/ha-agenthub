"""Music-specific action execution via Music Assistant and media_player services."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.agents.action_executor import (
    VERIFY_REACHED,
    build_verified_speech,
    call_service_with_verification,
    resolve_and_validate_entity,
)
from app.agents.base import sanitize_untrusted_text
from app.agents.executor_state_check import (
    TransportNoop,
    failure_speech,
    is_unavailable,
    lacks_feature,
    media_pause_accepted_states,
    player_transport_noop,
    unavailable_result,
    verification_previous_state,
)
from app.agents.media_executor import normalize_volume_level
from app.entity.naming import entity_display_name
from app.entity.visibility import entity_is_visible
from app.ha_client.rest import allow_internal_ha_service_calls
from app.models.agent import TaskContext

logger = logging.getLogger(__name__)

_MUSIC_ACTION_MAP: dict[str, tuple[str, str]] = {
    "play_media": ("music_assistant", "play_media"),
    "transfer_queue": ("music_assistant", "transfer_queue"),
    "join": ("media_player", "join"),
    "group_players": ("media_player", "join"),
    "unjoin": ("media_player", "unjoin"),
    "search": ("music_assistant", "search"),
    "volume_set": ("media_player", "volume_set"),
    "volume_up": ("media_player", "volume_up"),
    "volume_down": ("media_player", "volume_down"),
    "media_play": ("media_player", "media_play"),
    "media_pause": ("media_player", "media_pause"),
    "media_stop": ("media_player", "media_stop"),
    "media_next_track": ("media_player", "media_next_track"),
    "media_previous_track": ("media_player", "media_previous_track"),
    "shuffle_set": ("media_player", "shuffle_set"),
    "repeat_set": ("media_player", "repeat_set"),
}

# FLOW-VERIFY-SHARED (0.18.5): transport actions land in deterministic
# media_player states. Search is a read-only service and handled below.
_EXPECTED_STATE_BY_ACTION: dict[str, str] = {
    "media_play": "playing",
    "media_pause": "paused",
    "media_stop": "idle",
    "play_media": "playing",
}

_ACTION_PHRASES: dict[str, str] = {
    "volume_set": "volume updated",
    "volume_up": "volume turned up",
    "volume_down": "volume turned down",
    "media_next_track": "skipped to the next track",
    "media_previous_track": "skipped to the previous track",
    "shuffle_set": "shuffle updated",
    "repeat_set": "repeat mode updated",
}

_GROUP_VERIFY_SEC = 1.5
# HA MediaPlayerEntityFeature bits.
_FEATURE_GROUPING = 524288
_FEATURE_VOLUME_SET = 4
_FEATURE_VOLUME_STEP = 1024
_REQUIRED_FEATURES: dict[str, tuple[int, str]] = {
    "volume_set": (_FEATURE_VOLUME_SET, "setting the volume"),
    "volume_up": (_FEATURE_VOLUME_SET | _FEATURE_VOLUME_STEP, "changing the volume"),
    "volume_down": (_FEATURE_VOLUME_SET | _FEATURE_VOLUME_STEP, "changing the volume"),
}

# Deadline for ``music_assistant.play_media``; it must stay below the agent
# dispatch timeout so the player state can still be checked and spoken.
_PLAY_MEDIA_TIMEOUT_SEC = 6.0
# After the deadline the player is polled this long (the call still runs in Music Assistant), because a
# slow source often starts a moment later. Deadline plus grace stays under the 10 s dispatch timeout.
_PLAY_MEDIA_GRACE_SEC = 2.0
_PLAY_MEDIA_POLL_SEC = 0.4

_ALLOWED_DOMAINS: frozenset[str] = frozenset({"media_player"})

# FLOW-DOMAIN-1 (0.19.2): music_assistant.* services still target a media_player.*
# entity_id, so all music actions resolve into the media_player domain.
_ACTION_DOMAINS: frozenset[str] = frozenset({"media_player"})

# Entity-candidate declaration (read by the agent's ``@agent`` call, see
# ``ActionableAgent._entity_actions``): every action this executor
# dispatches, split into actions that act on one target entity (they need a
# recalled entity candidate) and actions that run without one. Derived from
# the dispatch tables so the declaration cannot drift from the executor.
_READ_ACTIONS: frozenset[str] = frozenset({"query_music_state", "list_music_players"})
ENTITY_FREE_ACTIONS: frozenset[str] = frozenset({"list_music_players"})
ENTITY_ACTIONS: frozenset[str] = (frozenset(_MUSIC_ACTION_MAP) | _READ_ACTIONS) - ENTITY_FREE_ACTIONS


def _validate_domain(entity_id: str) -> bool:
    """Check that entity_id belongs to an allowed domain for this executor."""
    domain = entity_id.split(".")[0] if "." in entity_id else ""
    return domain in _ALLOWED_DOMAINS


def _build_music_service_data(action: dict) -> dict[str, Any]:
    """Build HA service_data from a music action's parameters."""
    params = action.get("parameters") or {}
    action_name = action.get("action", "")
    data: dict[str, Any] = {}

    if action_name == "play_media":
        if "media_id" in params:
            data["media_id"] = params["media_id"]
        if "media_type" in params:
            data["media_type"] = params["media_type"]
        if "enqueue" in params:
            data["enqueue"] = params["enqueue"]
        if "artist" in params:
            data["artist"] = params["artist"]
        if "album" in params:
            data["album"] = params["album"]
        if "radio_mode" in params:
            data["radio_mode"] = bool(params["radio_mode"])
    elif action_name == "search":
        if "name" in params:
            data["name"] = params["name"]
        if "media_type" in params:
            data["media_type"] = params["media_type"]
        if "limit" in params:
            data["limit"] = int(params["limit"])
        if "artist" in params:
            data["artist"] = params["artist"]
        if "album" in params:
            data["album"] = params["album"]
        if "library_only" in params:
            data["library_only"] = bool(params["library_only"])
    elif action_name == "volume_set":
        if "volume_level" in params:
            data["volume_level"] = normalize_volume_level(params["volume_level"])
    elif action_name == "shuffle_set":
        if "shuffle" in params:
            data["shuffle"] = bool(params["shuffle"])
    elif action_name == "repeat_set" and "repeat" in params:
        data["repeat"] = params["repeat"]

    return data


def _format_search_results(results: Any) -> str:
    """Format search results from music_assistant.search into readable speech."""
    if not results:
        return "No results found for that search."

    if isinstance(results, dict):
        items = results.get("items") or results.get("result") or []
        if not items:
            # Music Assistant groups results per media type
            # ({"artists": [...], "tracks": [...], ...}).
            for value in results.values():
                if isinstance(value, list):
                    items = [*items, *value]
    elif isinstance(results, list):
        items = results
    else:
        return "No results found for that search."

    if not items:
        return "No results found for that search."

    lines = []
    for i, item in enumerate(items[:10], 1):
        if isinstance(item, dict):
            name = item.get("name") or item.get("title") or "Unknown"
            artist = item.get("artist") or item.get("artists") or ""
            if isinstance(artist, list):
                artist = ", ".join(str(a.get("name", "")) if isinstance(a, dict) else str(a) for a in artist if a)
            if artist:
                lines.append(f"{i}. {name} by {artist}")
            else:
                lines.append(f"{i}. {name}")
        else:
            lines.append(f"{i}. {item}")

    return "I found: " + "; ".join(lines) + "."


async def _read_player_state(ha_client: Any, entity_id: str) -> dict | None:
    """Current state object of a player, or None when it cannot be read."""
    try:
        state = await ha_client.get_state(entity_id)
    except Exception:
        logger.debug("Player state read failed for %s", entity_id, exc_info=True)
        return None
    return state if isinstance(state, dict) else None


def _playing_media_id(state: dict | None) -> tuple[bool, Any]:
    """``(is_playing, media_content_id)`` of a player state object."""
    if state is None:
        return False, None
    attrs = state.get("attributes")
    media_id = attrs.get("media_content_id") if isinstance(attrs, dict) else None
    return state.get("state") == "playing", media_id


async def _verify_stalled_play_media(ha_client: Any, entity_id: str, before: dict | None) -> dict | None:
    """Verify result for a play_media call that outlived its deadline, else None.

    Music Assistant blocks ``music_assistant.play_media`` until its source
    resolves (a slow or rate-limited provider can take from seconds to over a
    minute). The call is only a success when the player is playing a different
    item than before it; the player is polled for a short grace period because
    playback often starts just after the deadline. Still idle, or still on the
    old item, after that means nothing started yet.
    """
    was_playing, was_media = _playing_media_id(before)
    loop = asyncio.get_running_loop()
    give_up_at = loop.time() + _PLAY_MEDIA_GRACE_SEC
    while True:
        now_playing, now_media = _playing_media_id(await _read_player_state(ha_client, entity_id))
        if now_playing and not (was_playing and now_media == was_media):
            return {
                "success": True,
                "call_succeeded": True,
                "outcome": VERIFY_REACHED,
                "entity_id": entity_id,
                "call_result": None,
                "observed_state": "playing",
                "verified": True,
                "cacheable": False,
                "error": None,
            }
        if loop.time() >= give_up_at:
            return None
        await asyncio.sleep(_PLAY_MEDIA_POLL_SEC)


async def _transport_noop_result(
    noop: TransportNoop,
    ha_client: Any,
    domain: str,
    service: str,
    entity_id: str,
    friendly_name: str,
    action_name: str,
    state_resp: Any,
) -> dict:
    """Result of a pause/stop that finds nothing playing (see ``player_transport_noop``)."""
    if noop.send_command:
        verify = await call_service_with_verification(
            ha_client, domain, service, entity_id, expected_state=None, wait_for_state=False
        )
        if not verify["success"]:
            return {
                "success": False,
                "entity_id": entity_id,
                "new_state": None,
                "speech": failure_speech(action_name, friendly_name, verify),
            }
    return {
        "success": True,
        "entity_id": entity_id,
        "new_state": state_resp.get("state") if isinstance(state_resp, dict) else None,
        "noop": True,
        "cacheable": False,
        "speech": noop.speech,
    }


def _relative_volume_level(state_resp: Any, delta: float) -> float | None:
    """Absolute volume (0.0-1.0) for a relative change, or None when unknown."""
    attrs = state_resp.get("attributes") if isinstance(state_resp, dict) else None
    current = attrs.get("volume_level") if isinstance(attrs, dict) else None
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        return None
    return round(min(1.0, max(0.0, float(current) + delta)), 2)


def _music_failure(speech: str) -> dict:
    return {"success": False, "entity_id": None, "new_state": None, "speech": speech, "cacheable": False}


async def _validated_players(
    players: tuple[str, ...],
    ha_client: Any,
    entity_index: Any,
    entity_matcher: Any,
    agent_id: str | None,
    span_collector: Any,
) -> dict[str, str]:
    """Require exact visible Music Assistant candidates for every role before any state reads."""
    if entity_index is None or not agent_id:
        return {}
    names = {}
    for player in players:
        resolved = await resolve_and_validate_entity(
            "",
            entity_index,
            entity_matcher,
            agent_id,
            _ACTION_DOMAINS,
            _validate_domain,
            span_collector=span_collector,
            direct_entity_id=player,
        )
        if resolved["entity_id"] != player:
            return {}
        names[player] = resolved["friendly_name"]

    if any(ha_client.cached_entity_platform(player) is None for player in names):
        try:
            await ha_client.get_entity_registry()
        except TimeoutError:
            return {}
    if any(ha_client.cached_entity_platform(player) != "music_assistant" for player in names):
        return {}
    return names


async def _transfer_queue(
    action: dict, ha_client: Any, entity_index: Any, entity_matcher: Any, agent_id: str | None, span_collector: Any
) -> dict:
    """Move a live queue between two independently validated Music Assistant players."""
    params = action.get("parameters")
    source = params.get("source_player") if isinstance(params, dict) else None
    target = action.get("entity_id")
    # HA defaults an omitted source to the first playing player, even outside the agent's candidate set.
    if not isinstance(source, str) or not isinstance(target, str) or not source or not target or source == target:
        return _music_failure("Which player is playing the music and where should I move it?")

    names = await _validated_players(
        (source, target), ha_client, entity_index, entity_matcher, agent_id, span_collector
    )
    if not names:
        return _music_failure("I could not identify both Music Assistant players for this transfer.")

    before, destination = await asyncio.gather(
        _read_player_state(ha_client, source), _read_player_state(ha_client, target)
    )
    if not before or before.get("state") != "playing":
        return _music_failure(f"I could not confirm active playback on {names[source]}.")
    inactive_states = {"idle", "paused", "off", "standby"}
    if not destination or destination.get("state") not in inactive_states:
        if destination and destination.get("state") == "playing":
            return _music_failure(f"{names[target]} is already playing. I left both players unchanged.")
        return _music_failure(f"{names[target]} is not ready for a transfer.")

    domain, service = _MUSIC_ACTION_MAP["transfer_queue"]
    data = {"source_player": source, "auto_play": True}
    try:
        verify = await asyncio.wait_for(
            call_service_with_verification(
                ha_client,
                domain,
                service,
                target,
                service_data=data,
                expected_state="playing",
                previous_state=destination["state"],
            ),
            timeout=_PLAY_MEDIA_TIMEOUT_SEC,
        )
    except TimeoutError:
        return _music_failure("Music Assistant has not confirmed the transfer yet.")
    if not verify["success"]:
        return _music_failure(failure_speech(service, names[target], verify))
    after = await _read_player_state(ha_client, source)
    if not verify["verified"] or not after or after.get("state") not in inactive_states:
        return _music_failure("I sent the transfer request but could not confirm that playback moved.")
    return {
        "success": True,
        "action": service,
        "entity_id": target,
        "new_state": "playing",
        "speech": f"Playback moved from {names[source]} to {names[target]}.",
        "executed_command": {"domain": domain, "service": service, "entity_id": target, "service_data": data},
        "cacheable": False,
    }


def _group_members(state: dict | None) -> list[str] | None:
    """Return HA's leader-first membership, distinguishing unknown from ungrouped."""
    if not state or state.get("state") not in {"playing", "idle", "paused", "off", "standby"}:
        return None
    attrs = state.get("attributes")
    if not isinstance(attrs, dict):
        return None
    features = attrs.get("supported_features")
    if not isinstance(features, int) or not features & _FEATURE_GROUPING:
        return None
    members = attrs.get("group_members")
    if not isinstance(members, list) or not all(isinstance(eid, str) and eid for eid in members):
        return None
    return members


async def _verify_group_change(ha_client: Any, target: str, expected: set[str], keep_playing: bool) -> str | None:
    """Poll only the commanded player. A grouping change can leave its transport state unchanged."""
    deadline = asyncio.get_running_loop().time() + _GROUP_VERIFY_SEC
    while True:
        state = await _read_player_state(ha_client, target)
        members = _group_members(state)
        if state and members is not None:
            if expected:
                transport_ok = not keep_playing or state["state"] == "playing"
                if transport_ok and members and members[0] == target and set(members) == expected:
                    return state["state"]
            elif not members or members == [target]:
                return state["state"]
        if asyncio.get_running_loop().time() >= deadline:
            return None
        await asyncio.sleep(0.25)


async def _change_group(
    action: dict, ha_client: Any, entity_index: Any, entity_matcher: Any, agent_id: str | None, span_collector: Any
) -> dict:
    action_name = action["action"].lower()
    starting_music = action_name == "play_media"
    domain, service = _MUSIC_ACTION_MAP["group_players" if starting_music else action_name]
    target = action.get("entity_id")
    params = action.get("parameters") or {}
    if not isinstance(target, str) or not target or not isinstance(params, dict):
        return _music_failure("Which Music Assistant player should I use?")
    additions = params.get("group_members", [])
    if (
        not isinstance(additions, list)
        or not all(isinstance(item, str) and item for item in additions)
        or len(set(additions)) != len(additions)
        or target in additions
        or bool(additions) != (service == "join")
    ):
        return _music_failure("I need distinct players for this group change.")

    players = (target, *additions)
    names = await _validated_players(players, ha_client, entity_index, entity_matcher, agent_id, span_collector)
    if not names:
        return _music_failure("I could not identify all the Music Assistant players.")
    primary, *others = await asyncio.gather(*(_read_player_state(ha_client, player) for player in players))
    members = _group_members(primary)
    if not primary or members is None:
        return _music_failure(f"I could not confirm grouping support on {names[target]}.")
    playing = primary["state"] == "playing"
    if starting_music and (members not in ([], [target]) or playing or primary["state"] == "paused"):
        return _music_failure("Choose an idle, ungrouped player to lead the new music group.")
    expected: set[str] = set()
    data = None
    if service == "unjoin":
        if target not in members[1:]:
            return _music_failure(f"{names[target]} is not a follower in a group.")
        speech = f"{names[target]} left the group."
    else:
        if action_name == "join" and not playing:
            return _music_failure(f"I could not confirm active playback on {names[target]}.")
        if members and members[0] != target:
            return _music_failure(f"{names[target]} already follows another player.")
        for player, state in zip(additions, others, strict=True):
            if not state or player in members or _group_members(state) not in ([], [player]):
                return _music_failure(f"{names[player]} is not available to join this group.")
            if state["state"] == "playing" or (starting_music and state["state"] == "paused"):
                return _music_failure(f"{names[player]} already has a session. I left the group unchanged.")
        expected = {*members, *players}
        data = {"group_members": additions}
        speech = f"{', '.join(names[player] for player in additions)} joined {names[target]}."

    try:
        async with asyncio.timeout(_PLAY_MEDIA_TIMEOUT_SEC + _GROUP_VERIFY_SEC):
            result = await call_service_with_verification(
                ha_client, domain, service, target, service_data=data, wait_for_state=False
            )
            if not result["success"]:
                return _music_failure(failure_speech(action_name, names[target], result))
            observed = await _verify_group_change(ha_client, target, expected, playing)
    except TimeoutError:
        observed = None
    if observed is None:
        return _music_failure("I could not confirm the requested group change.")
    return {
        "success": True,
        "action": action_name,
        "entity_id": target,
        "new_state": observed,
        "speech": speech,
        "executed_command": {"domain": domain, "service": service, "entity_id": target, "service_data": data or {}},
        "cacheable": False,
    }


async def _start_group_playback(
    action: dict, ha_client: Any, entity_index: Any, entity_matcher: Any, agent_id: str | None, span_collector: Any
) -> dict:
    """Form the explicit group first so a failed join cannot start music in just one room."""
    data = _build_music_service_data(action)
    media = data.get("media_id")
    items = media if isinstance(media, list) else [media]
    if not items or not all(isinstance(item, str) and item.strip() for item in items):
        return _music_failure("What should I play in those rooms?")
    if data.get("enqueue", "play") not in ("play", "replace"):
        return _music_failure("I can only start new playback when creating a group.")

    grouped = await _change_group(action, ha_client, entity_index, entity_matcher, agent_id, span_collector)
    if not grouped["success"]:
        return grouped
    leader = grouped["entity_id"]
    expected = {leader, *action["parameters"]["group_members"]}
    domain, service = _MUSIC_ACTION_MAP["play_media"]
    try:
        async with asyncio.timeout(_PLAY_MEDIA_TIMEOUT_SEC + _GROUP_VERIFY_SEC):
            result = await call_service_with_verification(
                ha_client, domain, service, leader, service_data=data, wait_for_state=False
            )
            if not result["success"]:
                return _music_failure("I created the group but could not start the music.")
            observed = await _verify_group_change(ha_client, leader, expected, keep_playing=True)
    except TimeoutError:
        observed = None
    if observed is None:
        return _music_failure("I created the group but could not confirm playback in all requested rooms.")
    return {
        "success": True,
        "action": service,
        "entity_id": leader,
        "new_state": observed,
        "speech": "Music is playing on the new group.",
        "executed_command": {"domain": domain, "service": service, "entity_id": leader, "service_data": data},
        "cacheable": False,
    }


async def execute_music_action(
    action: dict,
    ha_client: Any,
    entity_index: Any,
    entity_matcher: Any,
    agent_id: str | None = None,
    span_collector=None,
    *,
    preferred_area_id: str | None = None,
    task_context: TaskContext | None = None,
) -> dict:
    """Resolve an entity, call a music HA service, and verify the result.

    Args:
        action: Parsed action dict with "action", "entity", and optional "parameters".
        ha_client: HARestClient instance.
        entity_index: EntityIndex instance.
        entity_matcher: EntityMatcher instance.
        preferred_area_id: Origin area of the request; used as the area
            tie-breaker when resolving the target speaker.

    Returns:
        dict with "success", "entity_id", "new_state", "speech" and, for
        executed writes, "executed_command" (the exact HA call).
    """
    action_name = action.get("action", "").lower()
    entity_query = action.get("entity", "")

    params = action.get("parameters")
    if action_name == "play_media" and isinstance(params, dict) and "group_members" in params:
        return await _start_group_playback(action, ha_client, entity_index, entity_matcher, agent_id, span_collector)
    if action_name in {"join", "group_players", "unjoin"}:
        return await _change_group(action, ha_client, entity_index, entity_matcher, agent_id, span_collector)
    if action_name == "transfer_queue":
        return await _transfer_queue(action, ha_client, entity_index, entity_matcher, agent_id, span_collector)

    # Read-only actions (no service call)
    if action_name in _READ_ACTIONS:
        return await _handle_music_read_action(
            action_name,
            entity_query,
            ha_client,
            entity_index,
            entity_matcher,
            agent_id,
            span_collector=span_collector,
            preferred_area_id=preferred_area_id,
            action=action,
        )

    # Validate action name
    mapping = _MUSIC_ACTION_MAP.get(action_name)
    if not mapping:
        return {
            "success": False,
            "entity_id": None,
            "new_state": None,
            "speech": f"Unknown action: {action_name}",
        }

    domain, service = mapping

    # Directive 4: shared deterministic-first resolver; an LLM-picked
    # entity_id is validation input only and must pass the candidate gate.
    resolved = await resolve_and_validate_entity(
        entity_query,
        entity_index,
        entity_matcher,
        agent_id,
        _ACTION_DOMAINS,
        _validate_domain,
        preferred_area_id=preferred_area_id,
        span_collector=span_collector,
        direct_entity_id=action.get("entity_id"),
    )
    if resolved["not_found_result"] is not None:
        return resolved["not_found_result"]
    entity_id = resolved["entity_id"]
    friendly_name = resolved["friendly_name"]

    # Build service data
    try:
        service_data = _build_music_service_data(action)
    except (TypeError, ValueError):
        logger.warning("Invalid music parameters for %s: %r", entity_id, action.get("parameters"))
        return {
            "success": False,
            "entity_id": entity_id,
            "new_state": None,
            "speech": f"I could not understand the requested value for {friendly_name}.",
            "cacheable": False,
        }

    # Special case: search is read-only and returns its results as speech.
    if action_name == "search":
        try:
            with allow_internal_ha_service_calls(f"music-search:{agent_id or 'unknown'}"):
                results = await ha_client.call_service(
                    domain, service, entity_id, service_data or None, return_response=True
                )
        except Exception:
            logger.error("Search service call failed on %s", entity_id, exc_info=True)
            return {
                "success": False,
                "entity_id": entity_id,
                "new_state": None,
                "speech": failure_speech("search", friendly_name),
                "cacheable": False,
            }
        return {
            "success": True,
            "action": action_name,
            "entity_id": entity_id,
            "new_state": None,
            "speech": _format_search_results(results),
            "cacheable": False,
        }

    relative = False
    params = action.get("parameters") or {}
    state_resp = await _read_player_state(ha_client, entity_id)
    if is_unavailable(state_resp):
        # A command to an unavailable player can never be confirmed; say so
        # instead of reporting it as sent.
        return unavailable_result(entity_id, friendly_name)

    # A pause or stop on a player that reports nothing playing: the state may
    # be stale (polling integrations), so the command is still sent once, but
    # no state is awaited; the answer is the truthful "nothing is playing".
    transport = {"media_pause": "pause", "media_stop": "stop"}.get(action_name, "")
    noop = player_transport_noop(transport, state_resp, friendly_name)
    if noop is not None:
        return await _transport_noop_result(
            noop, ha_client, domain, service, entity_id, friendly_name, action_name, state_resp
        )

    if action_name == "volume_set" and "volume_level" not in service_data and isinstance(params, dict):
        delta = params.get("volume_delta")
        if isinstance(delta, (int, float)) and not isinstance(delta, bool):
            level = _relative_volume_level(state_resp, float(delta))
            if level is None:
                return {
                    "success": False,
                    "entity_id": entity_id,
                    "new_state": None,
                    "speech": f"I could not read the current volume of {friendly_name}.",
                    "cacheable": False,
                }
            service_data["volume_level"] = level
            relative = True

    required = _REQUIRED_FEATURES.get(action_name)
    if required is not None and lacks_feature(state_resp, required[0]):
        return {
            "success": False,
            "entity_id": entity_id,
            "new_state": state_resp.get("state") if isinstance(state_resp, dict) else None,
            "speech": f"{friendly_name} does not support {required[1]}.",
            "cacheable": False,
        }

    expected_state = _EXPECTED_STATE_BY_ACTION.get(action_name)
    previous_state = verification_previous_state(state_resp)
    accepted_states = media_pause_accepted_states(transport, previous_state)
    verify_call = call_service_with_verification(
        ha_client,
        domain,
        service,
        entity_id,
        service_data=service_data,
        expected_state=expected_state,
        previous_state=previous_state,
        accepted_states=accepted_states,
    )
    if action_name == "play_media":
        before = state_resp
        try:
            verify = await asyncio.wait_for(verify_call, timeout=_PLAY_MEDIA_TIMEOUT_SEC)
        except TimeoutError:
            logger.warning(
                "music_assistant.play_media on %s did not return within %.1fs", entity_id, _PLAY_MEDIA_TIMEOUT_SEC
            )
            stalled = await _verify_stalled_play_media(ha_client, entity_id, before)
            if stalled is None:
                return {
                    "success": False,
                    "entity_id": entity_id,
                    "new_state": None,
                    "speech": (
                        f"Music Assistant is still loading the music on {friendly_name} and has not started "
                        "playback yet. It may still start in a moment; if not, the music source may be slow, "
                        "rate limited or unavailable."
                    ),
                    "cacheable": False,
                }
            verify = stalled
    else:
        verify = await verify_call
    if not verify["success"]:
        return {
            "success": False,
            "entity_id": entity_id,
            "new_state": None,
            "speech": failure_speech(action_name, friendly_name, verify),
        }

    new_state = verify["observed_state"]
    # An accepted state (Alexa: idle after pause) is spoken as observed.
    speech_state = new_state if accepted_states and new_state in accepted_states else expected_state
    result: dict[str, Any] = {
        "success": True,
        "action": action_name,
        "entity_id": entity_id,
        "new_state": new_state,
        "speech": build_verified_speech(
            friendly_name=friendly_name,
            action_name=action_name,
            expected_state=speech_state,
            observed_state=new_state,
            verified=verify["verified"],
            action_phrases=_ACTION_PHRASES,
        ),
        "executed_command": {
            "domain": domain,
            "service": service,
            "entity_id": entity_id,
            "service_data": service_data,
        },
    }
    if relative:
        # The absolute level was derived from the current volume; replaying
        # it would not repeat "a bit louder".
        result["cacheable"] = False
    return result


# ---------------------------------------------------------------------------
# Read-only music action handlers
# ---------------------------------------------------------------------------


def _format_music_player_state(entity_id: str, state_resp: dict, *, name: str | None = None) -> str:
    state = state_resp.get("state", "unknown")
    attrs = state_resp.get("attributes", {})
    friendly_name = name or attrs.get("friendly_name", entity_id)

    parts = [f"{friendly_name} is {state}"]
    if state in ("playing", "paused"):
        title = attrs.get("media_title")
        artist = attrs.get("media_artist")
        album = attrs.get("media_album")
        if title:
            parts.append(f'track "{title}"')
        if artist:
            parts.append(f"by {artist}")
        if album:
            parts.append(f"from {album}")
    volume = attrs.get("volume_level")
    if volume is not None:
        parts.append(f"volume {round(float(volume) * 100)}%")
    shuffle = attrs.get("shuffle")
    if shuffle is not None:
        parts.append(f"shuffle {'on' if shuffle else 'off'}")
    source = attrs.get("source")
    if source:
        parts.append(f"source {source}")
    return ", ".join(parts) + "."


def _format_track_detail(name: str, state: str, attrs: dict, detail: str) -> str:
    """Use only current track metadata. Idle players can retain the previous item."""
    if state in ("idle", "off", "standby"):
        return f"Nothing is playing on {name}."
    if state not in ("playing", "paused"):
        return f"Playback information is unavailable for {name}."

    def field(key: str) -> str:
        value = attrs.get(key)
        return sanitize_untrusted_text(value) if isinstance(value, str) else ""

    title = field("media_title")
    artist = field("media_artist")
    paused = f"{name} is paused. " if state == "paused" else ""
    if detail == "artist":
        return paused + (f"The artist is {artist}." if artist else "The artist is unknown.")
    if detail == "title":
        return paused + (f'The title is "{title}".' if title else "The title is unknown.")
    if title and artist:
        transport = "is paused on" if paused else "is playing"
        return f'{name} {transport} "{title}" by {artist}.'
    if title:
        return paused + f'The title is "{title}". The artist is unknown.'
    if artist:
        return paused + f"The artist is {artist}. The title is unknown."
    return paused + "The title and artist are unknown."


async def _query_music_state(
    entity_query: str,
    ha_client: Any,
    entity_index: Any,
    entity_matcher: Any,
    agent_id: str | None,
    span_collector=None,
    *,
    preferred_area_id: str | None = None,
    action: dict | None = None,
) -> dict:
    params = (action or {}).get("parameters")
    detail = params.get("detail") if isinstance(params, dict) else None
    focused = detail in ("track", "title", "artist")
    player = (action or {}).get("entity_id")
    if focused and (entity_index is None or not agent_id):
        return _music_failure("I could not check access to the music player.")
    if focused and (not isinstance(player, str) or not player.strip()):
        return {
            **_music_failure("Which player should I check?"),
            "voice_followup": True,
            "metadata": {"resolution_path": "music_player_ambiguous"},
        }
    resolved = await resolve_and_validate_entity(
        "" if focused else entity_query,
        entity_index,
        entity_matcher,
        agent_id,
        _ACTION_DOMAINS,
        _validate_domain,
        preferred_area_id=preferred_area_id,
        span_collector=span_collector,
        direct_entity_id=player,
    )
    if resolved["not_found_result"] is not None:
        result = resolved["not_found_result"]
        result["cacheable"] = False
        return result
    entity_id = resolved["entity_id"]
    if focused and entity_id != player:
        return _music_failure("I could not identify that player.")
    resolution_metadata = resolved["resolution"].get("metadata", {})

    try:
        state_resp = await ha_client.get_state(entity_id)
        if not state_resp:
            return {
                "success": False,
                "entity_id": entity_id,
                "new_state": None,
                "speech": f"Could not retrieve state for {entity_id}.",
                "cacheable": False,
                "metadata": resolution_metadata,
            }
        attrs = state_resp.get("attributes")
        attrs = attrs if isinstance(attrs, dict) else {}
        name = entity_display_name(entity_index, entity_id, attrs)
        if focused:
            speech = _format_track_detail(name, state_resp.get("state", "unknown"), attrs, detail)
        else:
            speech = _format_music_player_state(entity_id, state_resp, name=name)
        return {
            "success": True,
            "entity_id": entity_id,
            "new_state": state_resp.get("state"),
            "speech": speech,
            "cacheable": False,
            "metadata": resolution_metadata,
        }
    except Exception:
        logger.error("State query failed for %s", entity_id, exc_info=True)
        return {
            "success": False,
            "entity_id": entity_id,
            "new_state": None,
            "speech": "Sorry, I could not read the music player status.",
            "cacheable": False,
            "metadata": resolution_metadata,
        }


async def _list_music_players(ha_client: Any, agent_id: str | None = None, entity_index: Any = None) -> dict:
    try:
        states = await ha_client.get_states()
    except Exception:
        logger.error("Failed to fetch states for list_music_players", exc_info=True)
        return {
            "success": False,
            "entity_id": "",
            "new_state": None,
            "speech": "Sorry, I could not list the music players.",
            "cacheable": False,
        }

    players = [s for s in states if s.get("entity_id", "").startswith("media_player.")]
    if agent_id and entity_index is not None:
        visibility = await asyncio.gather(
            *[entity_is_visible(agent_id, s.get("entity_id", ""), entity_index) for s in players]
        )
        players = [s for s, ok in zip(players, visibility, strict=True) if ok]

    if not players:
        return {"success": True, "entity_id": "", "new_state": None, "speech": "No music players found."}

    lines = []
    for p in players:
        attrs = p.get("attributes", {})
        name = entity_display_name(entity_index, p.get("entity_id", ""), attrs)
        state = p.get("state", "unknown")
        info = f"{name}: {state}"
        if state in ("playing", "paused"):
            title = attrs.get("media_title")
            artist = attrs.get("media_artist")
            if title:
                info += f' - "{title}"'
                if artist:
                    info += f" by {artist}"
        lines.append(info)

    speech = "Music players: " + "; ".join(lines) + "."
    return {"success": True, "entity_id": "", "new_state": None, "speech": speech, "cacheable": False}


async def _handle_music_read_action(
    action_name: str,
    entity_query: str,
    ha_client: Any,
    entity_index: Any,
    entity_matcher: Any,
    agent_id: str | None,
    span_collector=None,
    *,
    preferred_area_id: str | None = None,
    action: dict | None = None,
) -> dict:
    if action_name == "query_music_state":
        return await _query_music_state(
            entity_query,
            ha_client,
            entity_index,
            entity_matcher,
            agent_id,
            span_collector=span_collector,
            preferred_area_id=preferred_area_id,
            action=action,
        )
    if action_name == "list_music_players":
        return await _list_music_players(ha_client, agent_id=agent_id, entity_index=entity_index)
    return {"success": False, "entity_id": "", "new_state": None, "speech": f"Unknown read action: {action_name}"}
