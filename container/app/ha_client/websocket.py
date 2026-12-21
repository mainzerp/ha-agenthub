"""HA WebSocket client for real-time state updates."""

import asyncio
import contextlib
import json
import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import aiohttp

from app.db.repository import SettingsRepository
from app.ha_client.action_marker import note_ha_action_started
from app.ha_client.auth import get_ha_token
from app.security.sensitive_actions import enforce_sensitive_call_policy
from app.util.tasks import spawn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MediaPlayerLinkIssue:
    """Why one Music Assistant media player has no HA counterpart.

    ``player_id`` is the raw registry unique_id. ``reason`` is one of
    ``source_hidden``, ``source_not_registered``, ``mac_ambiguous``,
    ``mac_without_esphome_player`` or ``unrecognized_player_id``.
    ``candidates`` lists the ESPHome media players sharing the MAC when it
    is ambiguous (sorted entity ids), else it is empty.
    """

    player_id: str
    reason: str
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityRegistryInfo:
    """What AgentHub keeps from one ``config/entity_registry/list`` response.

    ``hidden_ids``: entities HA hides or disables. ``user_names``: entity_id ->
    the entity's own name as HA's ``entity_name()`` sees it: the user-set
    registry ``name``, else the integration's ``original_name``. Rows with
    neither (a device's main entity) are absent. ``entity_categories``:
    entity_id -> ``config`` / ``diagnostic`` (other entities are absent).
    ``entity_ids``: every registry entity that is neither hidden nor
    disabled (the ids whose aliases ``get_entity_aliases`` reads).
    ``device_ids`` and ``platforms`` link satellites, media players, timer
    lists and ESPHome volume and ringing controls. ``media_player_sources`` maps
    Music Assistant players to their registered HA counterparts.
    ``media_player_link_issues`` maps every visible Music Assistant player
    that ``media_player_sources`` could not link to the reason why
    (diagnostics only; no voice path reads it).
    """

    hidden_ids: frozenset[str] = frozenset()
    user_names: dict[str, str] = field(default_factory=dict)
    entity_categories: dict[str, str] = field(default_factory=dict)
    entity_ids: frozenset[str] = frozenset()
    device_ids: dict[str, str] = field(default_factory=dict)
    platforms: dict[str, str] = field(default_factory=dict)
    media_player_sources: dict[str, tuple[str, ...]] = field(default_factory=dict)
    assistant_volume_ids: frozenset[str] = frozenset()
    media_player_link_issues: dict[str, MediaPlayerLinkIssue] = field(default_factory=dict)
    timer_ringing_ids: frozenset[str] = frozenset()
    stop_ringing_ids: frozenset[str] = frozenset()

    @cached_property
    def entities_by_device(self) -> dict[str, tuple[str, ...]]:
        """Index visible device members once per registry snapshot."""
        members: dict[str, list[str]] = {}
        for entity_id, device_id in self.device_ids.items():
            if entity_id not in self.hidden_ids:
                members.setdefault(device_id, []).append(entity_id)
        return {device_id: tuple(sorted(ids)) for device_id, ids in members.items()}


# Registry entity categories that mark configuration and diagnostic entities
# (LED rings, firmware switches, signal sensors) rather than user devices.
NON_PRIMARY_ENTITY_CATEGORIES = frozenset({"config", "diagnostic"})

# ``config/entity_registry/get_entries`` ids per request: the extended
# entries are larger than list rows, so the alias read is batched.
ENTITY_REGISTRY_ENTRIES_BATCH = 500


# ESPHome uses MAC-type-object_id, MAC-type-name or MAC/device_id/type/name.
_MAC = r"(?:[0-9a-f]{12}|(?:[0-9a-f]{2}:){5}[0-9a-f]{2})"
_ASSISTANT_VOLUME = re.compile(rf"{_MAC}(?:-number-|/0/number/)assistant[ _]volume", re.IGNORECASE)
_TIMER_RINGING = re.compile(rf"{_MAC}(?:-binary_sensor-|/0/binary_sensor/)timer[ _]ringing", re.IGNORECASE)
_STOP_RINGING = re.compile(rf"{_MAC}(?:-button-|/0/button/)stop[ _]ringing", re.IGNORECASE)
_ESPHOME_PLAYER = re.compile(rf"({_MAC})(?:-media_player-|/0/media_player/)", re.IGNORECASE)


def _esphome_players_by_mac(platforms: dict[str, str], unique_ids: dict[str, str]) -> dict[str, list[str]]:
    """Index ESPHome media player entity ids by the MAC their unique_id carries."""
    by_mac: dict[str, list[str]] = {}
    for eid, uid in unique_ids.items():
        if platforms[eid] == "esphome" and (match := _ESPHOME_PLAYER.match(uid)):
            by_mac.setdefault(match[1].lower().replace(":", ""), []).append(eid)
    return by_mac


def _media_player_link_issues(
    platforms: dict[str, str],
    unique_ids: dict[str, str],
    sources: dict[str, tuple[str, ...]],
    hidden: set[str],
) -> dict[str, MediaPlayerLinkIssue]:
    """Explain every visible Music Assistant player that ``sources`` left unlinked."""
    by_mac = _esphome_players_by_mac(platforms, unique_ids)
    issues: dict[str, MediaPlayerLinkIssue] = {}
    for eid, uid in unique_ids.items():
        if platforms[eid] != "music_assistant" or eid in sources:
            continue
        if uid.startswith("media_player."):
            reason = "source_hidden" if uid in hidden else "source_not_registered"
            issues[eid] = MediaPlayerLinkIssue(uid, reason)
        elif re.fullmatch(_MAC, uid, re.IGNORECASE):
            players = by_mac.get(uid.lower().replace(":", ""), [])
            if len(players) > 1:
                issues[eid] = MediaPlayerLinkIssue(uid, "mac_ambiguous", tuple(sorted(players)))
            else:
                issues[eid] = MediaPlayerLinkIssue(uid, "mac_without_esphome_player")
        else:
            issues[eid] = MediaPlayerLinkIssue(uid, "unrecognized_player_id")
    return issues


def _media_player_sources(platforms: dict[str, str], unique_ids: dict[str, str]) -> dict[str, tuple[str, ...]]:
    """Link MA player IDs only by the original HA entity ID or an exact ESPHome MAC."""
    by_mac = _esphome_players_by_mac(platforms, unique_ids)

    sources: dict[str, tuple[str, ...]] = {}
    for eid, uid in unique_ids.items():
        if platforms[eid] != "music_assistant":
            continue
        # MA's Home Assistant player provider uses the source entity ID verbatim.
        if uid.startswith("media_player.") and uid in platforms and platforms[uid] != "music_assistant":
            sources[eid] = (uid,)
        elif re.fullmatch(_MAC, uid, re.IGNORECASE):
            # Some Sendspin clients use a MAC as their entire player ID.
            players = by_mac.get(uid.lower().replace(":", ""), [])
            if len(players) == 1:
                sources[eid] = tuple(players)
    return sources


def parse_entity_registry_rows(rows: list[Any]) -> EntityRegistryInfo:
    """Extract visibility, names, categories and playback device links from registry list rows."""
    hidden: set[str] = set()
    visible: set[str] = set()
    user_names: dict[str, str] = {}
    categories: dict[str, str] = {}
    device_ids: dict[str, str] = {}
    platforms: dict[str, str] = {}
    player_ids: dict[str, str] = {}
    assistant_volume_ids: set[str] = set()
    timer_ringing_ids: set[str] = set()
    stop_ringing_ids: set[str] = set()
    controls = {
        "number": (_ASSISTANT_VOLUME, assistant_volume_ids),
        "binary_sensor": (_TIMER_RINGING, timer_ringing_ids),
        "button": (_STOP_RINGING, stop_ringing_ids),
    }
    for row in rows:
        if not isinstance(row, dict):
            continue
        eid = row.get("entity_id")
        if not isinstance(eid, str) or not eid:
            continue
        if row.get("hidden_by") or row.get("disabled_by"):
            hidden.add(eid)
        else:
            visible.add(eid)
            platform = row.get("platform")
            uid = row.get("unique_id")
            domain, _, object_id = eid.partition(".")
            linked = domain in {"assist_satellite", "media_player", "timer_list"}
            if domain in controls and platform == "esphome" and isinstance(uid, str):
                pattern, ids = controls[domain]
                if pattern.fullmatch(uid) and re.fullmatch(r"[a-z0-9_]+", object_id):
                    ids.add(eid)
                    linked = True
            if linked and re.fullmatch(r"[a-z0-9_]+", object_id):
                device_id = row.get("device_id")
                if isinstance(device_id, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", device_id):
                    device_ids[eid] = device_id
                if isinstance(platform, str) and re.fullmatch(r"[a-z0-9_]+", platform):
                    platforms[eid] = platform
                    if eid.startswith("media_player.") and isinstance(uid, str):
                        player_ids[eid] = uid
        for key in ("name", "original_name"):
            name = row.get(key)
            if isinstance(name, str) and name.strip():
                user_names[eid] = name
                break
        category = row.get("entity_category")
        if isinstance(category, str) and category in NON_PRIMARY_ENTITY_CATEGORIES:
            categories[eid] = category
    media_player_sources = _media_player_sources(platforms, player_ids)
    return EntityRegistryInfo(
        hidden_ids=frozenset(hidden),
        user_names=user_names,
        entity_categories=categories,
        entity_ids=frozenset(visible),
        device_ids=device_ids,
        platforms=platforms,
        media_player_sources=media_player_sources,
        assistant_volume_ids=frozenset(assistant_volume_ids),
        timer_ringing_ids=frozenset(timer_ringing_ids),
        stop_ringing_ids=frozenset(stop_ringing_ids),
        media_player_link_issues=_media_player_link_issues(platforms, player_ids, media_player_sources, hidden),
    )


def parse_entity_registry_aliases(result: Any) -> dict[str, list[str]]:
    """Extract ``{entity_id: [alias, ...]}`` from a ``config/entity_registry/get_entries`` result.

    HA answers with ``{entity_id: extended_entry_or_null}``; a list of
    entries is accepted too. ``null`` alias items are HA placeholders (the
    entity's own name) and are skipped, like blank or non-string items.
    """
    if isinstance(result, dict):
        entries: list[tuple[Any, Any]] = list(result.items())
    elif isinstance(result, list):
        entries = [(None, entry) for entry in result]
    else:
        return {}
    aliases: dict[str, list[str]] = {}
    for key, entry in entries:
        if not isinstance(entry, dict):
            continue
        eid = entry.get("entity_id") or key
        raw = entry.get("aliases")
        if not isinstance(eid, str) or not eid or not isinstance(raw, list):
            continue
        cleaned: list[str] = []
        for alias in raw:
            if isinstance(alias, str) and alias.strip() and alias not in cleaned:
                cleaned.append(alias)
        if cleaned:
            aliases[eid] = cleaned
    return aliases


BASE_DELAY = 1.0
MAX_DELAY = 60.0
MAX_JITTER = 1.0
# Liveness is owned by aiohttp's heartbeat: it sends a PING every
# HEARTBEAT_INTERVAL seconds and, when no PONG arrives within half of it,
# closes the socket and feeds an ERROR message into ``receive()``. PONG
# frames are consumed inside aiohttp, so a receive-level idle timeout
# cannot see them and would force reconnects on quiet instances; the
# receive loop therefore waits without its own idle timeout.
HEARTBEAT_INTERVAL = 15.0
# P3-2: bound the auth handshake receives. Without this, a half-open
# socket that accepted ``ws_connect`` but never sends the
# ``auth_required`` / ``auth_ok`` frames blocks ``connect()`` (and
# therefore the whole receive loop) forever.
AUTH_HANDSHAKE_TIMEOUT = 10.0
# FLOW-RECONN-1 (P2-4): cap the tight reconnect loop so a permanently
# unreachable HA does not burn CPU and log noise forever. After the cap
# we pause, then reset the attempt counter and resume. ``_use_rest_fallback``
# stays ON during the pause so callers keep short-circuiting WS waits.
MAX_RECONNECT_ATTEMPTS = 10
RECONNECT_PAUSE_DURATION = 300.0


class WebSocketResetError(Exception):
    """Raised on pending state waiters when the WebSocket is torn down.

    P3-5: callers awaiting :meth:`HAWebSocketClient.register_state_waiter`
    receive this exception instead of hanging forever once a reconnect
    drops the underlying socket. Catchers should fall back to REST polling
    or treat the action as unverified.
    """


def state_matches_expected(state: str | None, expected: str | frozenset[str] | None) -> bool:
    """True when ``state`` satisfies ``expected`` (a state, a set of accepted states, or ``None`` = any)."""
    if expected is None:
        return True
    if isinstance(expected, frozenset):
        return state in expected
    return state == expected


class HAWebSocketClient:
    def __init__(self) -> None:
        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._running: bool = False
        self._use_rest_fallback: bool = False
        self._message_id: int = 0
        self._listeners: dict[str, list[Callable]] = {}
        self._logger = logging.getLogger("ha_client.websocket")
        self._ws_lock: asyncio.Lock = asyncio.Lock()
        self._ws_last_active: float = time.monotonic()
        # FLOW-VERIFY-1: per-entity state waiters, resolved from the single
        # WebSocket receive task. Key = entity_id, value = list of
        # (future, expected_state_or_None) tuples. Ordered FIFO so multiple
        # concurrent actions on the same entity resolve in the order they
        # registered.
        self._state_waiters: dict[str, list[tuple[asyncio.Future[str], str | frozenset[str] | None]]] = {}
        # PENDING-RESP: track in-flight command/result pairs for
        # request-response style WebSocket calls (e.g. entity_registry).
        self._pending_responses: dict[int, asyncio.Future[dict]] = {}
        # Callbacks run (as background tasks) after a successful REconnect,
        # so consumers can resync state missed while the socket was down.
        self._reconnect_listeners: list[Callable[[], Any]] = []

    def is_connected(self) -> bool:
        """Return True if the WebSocket connection is active and running."""
        return self._running and self._ws is not None and not self._ws.closed

    def _next_id(self) -> int:
        self._message_id += 1
        return self._message_id

    async def connect(self) -> bool:
        ha_url = await SettingsRepository.get_value("ha_url")
        token = await get_ha_token()
        if not ha_url or not token:
            self._logger.warning("HA URL or token not configured, skipping connection")
            return False

        ha_url = ha_url.rstrip("/")
        if ha_url.startswith("https://"):
            ws_url = ha_url.replace("https://", "wss://") + "/api/websocket"
        else:
            ws_url = ha_url.replace("http://", "ws://") + "/api/websocket"

        try:
            async with self._ws_lock:
                # Never orphan a previous session: overwriting ``_session``
                # without closing it leaves the GC to report
                # "Unclosed client session" later.
                if self._ws is not None or self._session is not None:
                    await self._close_session_locked()
                connector = aiohttp.TCPConnector(limit=10, limit_per_host=5, enable_cleanup_closed=True)
                self._session = aiohttp.ClientSession(connector=connector)
                self._ws = await self._session.ws_connect(ws_url, heartbeat=HEARTBEAT_INTERVAL)
                self._ws_last_active = time.monotonic()

                # P3-2: bound both handshake receives. A half-open HA that
                # never replies must not block the receive loop forever.
                try:
                    msg = await asyncio.wait_for(self._ws.receive_json(), timeout=AUTH_HANDSHAKE_TIMEOUT)
                except TimeoutError:
                    self._logger.error("HA WebSocket handshake timed out waiting for auth_required")
                    self._cancel_all_state_waiters("websocket_closed")
                    await self._close_session_locked()
                    return False
                if msg.get("type") != "auth_required":
                    self._logger.error("Unexpected initial message from HA WebSocket")
                    self._cancel_all_state_waiters("websocket_closed")
                    await self._close_session_locked()
                    return False

                await self._ws.send_json({"type": "auth", "access_token": token})
                try:
                    auth_response = await asyncio.wait_for(self._ws.receive_json(), timeout=AUTH_HANDSHAKE_TIMEOUT)
                except TimeoutError:
                    self._logger.error("HA WebSocket handshake timed out waiting for auth_ok")
                    self._cancel_all_state_waiters("websocket_closed")
                    await self._close_session_locked()
                    return False

                if auth_response.get("type") != "auth_ok":
                    self._logger.error("HA WebSocket auth failed")
                    self._cancel_all_state_waiters("websocket_closed")
                    await self._close_session_locked()
                    return False

                # ``_running`` is owned by ``run()`` / ``disconnect()``; setting
                # it here could revive the client after a concurrent disconnect.
                self._logger.info("Connected to HA WebSocket")

                # Auto-subscribe to all registered event types
                for event_type in self._listeners:
                    await self.subscribe_events(event_type)

            return True
        except asyncio.CancelledError:
            # Cancelled mid-handshake (shutdown): release the half-open
            # session before propagating so it is not left to the GC.
            await self._close_session()
            raise
        except Exception:
            # Broad on purpose: besides transport errors the handshake can
            # raise TypeError (aiohttp WSMessageTypeError when HA sends CLOSE
            # instead of TEXT), ValueError (invalid JSON) or AttributeError /
            # KeyError (non-dict JSON). CancelledError / KeyboardInterrupt are
            # BaseException and still propagate.
            self._logger.error("Failed to connect to HA WebSocket", exc_info=True)
            await self._close_session()
            return False

    async def _close_session(self) -> None:
        # P3-5: fail any pending state waiters so callers in
        # ``expect_state`` / verifier paths unblock immediately and
        # can fall back to REST polling instead of hanging until the
        # next reconnect.
        self._cancel_all_state_waiters("websocket_closed")
        async with self._ws_lock:
            await self._close_session_locked()

    async def _close_session_locked(self) -> None:
        """Tear down ws + session; ``self._ws_lock`` must already be held.

        Also fails every pending ``send_command`` response future so
        callers return immediately instead of waiting out the timeout.
        """
        if self._pending_responses:
            pending = self._pending_responses
            self._pending_responses = {}
            for future in pending.values():
                if future.done():
                    continue
                with contextlib.suppress(asyncio.InvalidStateError):
                    future.set_exception(WebSocketResetError("websocket_closed"))
        ws, self._ws = self._ws, None
        session, self._session = self._session, None
        try:
            if ws is not None and not ws.closed:
                await ws.close()
        finally:
            # Close the session even when ``ws.close()`` raises or is
            # cancelled; dropping the reference unclosed would surface
            # later as an asyncio "Unclosed client session" error.
            if session is not None and not session.closed:
                await session.close()

    def _cancel_all_state_waiters(self, reason: str) -> None:
        """Resolve every pending state waiter with ``WebSocketResetError``.

        P3-5: invoked from ``_close_session`` so a reconnect (admin URL
        change, idle timeout, transport error) does not leave verifier
        callers waiting for an event that will never arrive on the new
        connection.
        """
        if not self._state_waiters:
            return
        snapshot = self._state_waiters
        self._state_waiters = {}
        for waiters in snapshot.values():
            for future, _expected in waiters:
                if future.done():
                    continue
                with contextlib.suppress(asyncio.InvalidStateError):
                    future.set_exception(WebSocketResetError(reason))

    async def disconnect(self) -> None:
        self._running = False
        await self._close_session()
        self._logger.info("Disconnected from HA WebSocket")

    async def drop_connection(self) -> None:
        """Close the live socket without stopping ``run()``.

        Used after admin updates ``ha_url`` / token so the receive loop
        exits and ``run()`` reconnects with fresh settings from the DB.
        """
        if not self._running:
            return
        await self._close_session()
        self._logger.info("HA WebSocket connection dropped for reconnect")

    async def _safe_connect(self) -> bool:
        """Call ``connect()`` and turn any unexpected error into ``False``."""
        try:
            return await self.connect()
        except Exception:
            self._logger.error("HA WebSocket connect attempt failed", exc_info=True)
            await self._close_session()
            return False

    async def run(self) -> None:
        self._running = True
        connected = False
        try:
            while self._running:
                if not connected:
                    connected = await self._safe_connect()
                    if not connected:
                        if not self._running:
                            return
                        # ``_reconnect_loop`` returns True only after its own
                        # successful ``connect()``; go straight to the receive
                        # loop instead of connecting a second time (which would
                        # leak the first session and HA connection).
                        connected = await self._reconnect_loop()
                        if connected:
                            self._notify_reconnected()
                        continue
                try:
                    await self._receive_loop()
                except Exception:
                    self._logger.error("WebSocket receive loop error", exc_info=True)
                connected = False
                if self._running:
                    await self._close_session()
                    connected = await self._reconnect_loop()
                    if connected:
                        self._notify_reconnected()
        finally:
            # A connect() that completed after a concurrent disconnect() may
            # leave a live socket behind; tear it down on exit.
            if not self._running and (self._ws is not None or self._session is not None):
                await self._close_session()

    async def _reconnect_loop(self) -> bool:
        """Retry ``connect()`` with backoff.

        Returns True once a connection is established (the caller must use
        it, not connect again) and False when ``run()`` was stopped.
        """
        attempt = 0
        max_delay = MAX_DELAY
        try:
            val = await SettingsRepository.get_value("communication.ws_reconnect_interval")
            if val is not None:
                max_delay = float(val)
        except Exception:
            self._logger.debug("Failed to read ws_reconnect_interval, using default", exc_info=True)
        while self._running:
            delay = min(BASE_DELAY * (2**attempt), max_delay) + random.uniform(0, MAX_JITTER)
            self._logger.info("Reconnecting in %.1fs (attempt %d)", delay, attempt + 1)
            await asyncio.sleep(delay)
            try:
                if await self.connect():
                    self._use_rest_fallback = False
                    return True
            except Exception:
                self._logger.error("Reconnect attempt failed", exc_info=True)
            attempt += 1
            if attempt >= 5 and not self._use_rest_fallback:
                self._use_rest_fallback = True
                self._logger.warning(
                    "WebSocket reconnect failed after %d attempts, enabling REST fallback",
                    attempt,
                )
            # FLOW-RECONN-1 (P2-4): after MAX_RECONNECT_ATTEMPTS cap the
            # loop with a long pause. This prevents an offline HA from
            # spinning the loop at max_delay + jitter indefinitely. We
            # then reset the attempt counter and resume the tight loop
            # so recovery is still quick once HA comes back.
            if attempt >= MAX_RECONNECT_ATTEMPTS:
                self._logger.warning(
                    "WebSocket reconnect capped at %d attempts; pausing for %.0fs",
                    MAX_RECONNECT_ATTEMPTS,
                    RECONNECT_PAUSE_DURATION,
                )
                try:
                    await asyncio.sleep(RECONNECT_PAUSE_DURATION)
                except asyncio.CancelledError:
                    raise
                if not self._running:
                    return False
                self._logger.info("Resuming WebSocket reconnect attempts after pause")
                attempt = 0
        return False

    async def _receive_loop(self) -> None:
        while self._running and self._ws and not self._ws.closed:
            # No idle timeout here: a dead connection surfaces as an ERROR /
            # CLOSED message from aiohttp's heartbeat (see HEARTBEAT_INTERVAL).
            try:
                msg = await self._ws.receive()
            except TimeoutError:
                self._logger.warning("HA WebSocket receive timed out, forcing reconnect")
                break
            self._ws_last_active = time.monotonic()
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    event_type = data.get("type", "")
                    if event_type == "event":
                        event = data.get("event", {})
                        et = event.get("event_type", "")
                        if et == "state_changed":
                            self._dispatch_state_waiters(event)
                        for callback in self._listeners.get(et, []):
                            try:
                                result = callback(event)
                                if asyncio.iscoroutine(result):
                                    await result
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                self._logger.error("Event callback error", exc_info=True)
                    elif event_type == "result":
                        msg_id = data.get("id")
                        self._logger.debug(
                            "_receive_loop: got result id=%s pending=%s", msg_id, msg_id in self._pending_responses
                        )
                        if isinstance(msg_id, int) and msg_id in self._pending_responses:
                            future = self._pending_responses.pop(msg_id)
                            if not future.done():
                                with contextlib.suppress(asyncio.InvalidStateError):
                                    future.set_result(data)
                except json.JSONDecodeError:
                    self._logger.warning("Received non-JSON WebSocket message")
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.ERROR,
            ):
                if msg.type == aiohttp.WSMsgType.ERROR:
                    self._logger.warning("HA WebSocket connection lost (%s); reconnecting", msg.data)
                break

    async def subscribe_events(self, event_type: str | None = None) -> int:
        msg_id = self._next_id()
        payload: dict[str, Any] = {"id": msg_id, "type": "subscribe_events"}
        if event_type:
            payload["event_type"] = event_type
        if self._ws and not self._ws.closed:
            await self._ws.send_json(payload)
        return msg_id

    async def send_command(self, msg_type: str, **kwargs: Any) -> dict | None:
        """Send a request-response command over the WebSocket and await the result.

        Returns the ``result`` payload dict on success, or ``None`` if the
        command could not be sent or the response indicated an error.
        """
        if not self._ws or self._ws.closed:
            return None
        msg_id = self._next_id()
        payload: dict[str, Any] = {"id": msg_id, "type": msg_type, **kwargs}
        future: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
        self._pending_responses[msg_id] = future
        try:
            async with self._ws_lock:
                await self._ws.send_json(payload)
            # PENDING-RESP: HA typically answers within a few hundred ms.
            # Cap at 10s so a lost message does not hang the sync forever.
            result_data = await asyncio.wait_for(future, timeout=10.0)
            self._logger.debug("send_command: received result for id=%d success=%s", msg_id, result_data.get("success"))
        except TimeoutError:
            self._logger.debug("WebSocket command %s (id=%d) timed out", msg_type, msg_id)
            return None
        except Exception:
            self._logger.debug("WebSocket command %s (id=%d) failed", msg_type, msg_id, exc_info=True)
            return None
        finally:
            # The caller may cancel a batch before the per-command timeout.
            self._pending_responses.pop(msg_id, None)
        if result_data.get("success"):
            return result_data.get("result")
        self._logger.debug(
            "WebSocket command %s (id=%d) returned error: %s",
            msg_type,
            msg_id,
            result_data.get("error"),
        )
        return None

    async def get_entity_registry(self) -> EntityRegistryInfo | None:
        """Read HA's entity registry (``config/entity_registry/list``) once.

        Returns the hidden/disabled ids and the user-set entity names
        (:func:`parse_entity_registry_rows`), or ``None`` when the query fails
        or times out so callers can distinguish "fetch failed" from "empty".
        """
        result = await self.send_command("config/entity_registry/list")
        if not isinstance(result, list):
            return None
        info = parse_entity_registry_rows(result)
        self._logger.info(
            "Fetched %d hidden/disabled entities and %d user-set entity names via WebSocket",
            len(info.hidden_ids),
            len(info.user_names),
        )
        return info

    async def get_entity_aliases(
        self, entity_ids: list[str] | set[str] | frozenset[str]
    ) -> dict[str, list[str]] | None:
        """Read the per-entity aliases of ``entity_ids`` from HA's entity registry.

        ``config/entity_registry/list`` omits aliases, so the extended
        entries are read with ``config/entity_registry/get_entries`` in
        batches of ``ENTITY_REGISTRY_ENTRIES_BATCH`` ids. Returns ``None``
        when any batch fails (the caller keeps its previous aliases).
        """
        ids = sorted({eid for eid in entity_ids if isinstance(eid, str) and eid})
        aliases: dict[str, list[str]] = {}
        for start in range(0, len(ids), ENTITY_REGISTRY_ENTRIES_BATCH):
            batch = ids[start : start + ENTITY_REGISTRY_ENTRIES_BATCH]
            result = await self.send_command("config/entity_registry/get_entries", entity_ids=batch)
            if not isinstance(result, (dict, list)):
                self._logger.warning(
                    "Entity alias read failed for %d of %d registry entities", len(ids) - start, len(ids)
                )
                return None
            aliases.update(parse_entity_registry_aliases(result))
        self._logger.info("Fetched aliases for %d of %d registry entities via WebSocket", len(aliases), len(ids))
        return aliases

    async def get_hidden_entity_ids(self) -> set[str] | None:
        """Query HA's entity registry via WebSocket for hidden/disabled entities.

        Returns ``None`` when the registry query fails or times out so
        callers can distinguish "fetch failed" from "no hidden entities".
        """
        info = await self.get_entity_registry()
        return None if info is None else set(info.hidden_ids)

    async def call_service(
        self,
        domain: str,
        service: str,
        entity_id: str | None = None,
        service_data: dict[str, Any] | None = None,
        *,
        return_response: bool = False,
    ) -> dict[str, Any] | None:
        """Call a Home Assistant service via WebSocket.

        Returns the response dict on success, or ``None`` if the call could not
        be sent, timed out, or returned an error result.
        """
        # Approval backstop (see HARestClient.call_service); the REST
        # fallback re-checks here with the same approval token.
        await enforce_sensitive_call_policy(domain, service, entity_id, service_data)
        if not self.is_connected():
            return None
        payload = {
            "domain": domain,
            "service": service,
            "service_data": service_data or {},
            "return_response": return_response,
        }
        if entity_id:
            payload["target"] = {"entity_id": entity_id}
        # Double-execution guard (app.ha_client.action_marker); idempotent
        # when the REST client already flagged this call before falling back.
        note_ha_action_started(service)
        self._logger.debug("call_service: sending %s.%s for %s", domain, service, entity_id)
        result_data = await self.send_command("call_service", **payload)
        self._logger.debug("call_service: result for %s.%s = %s", domain, service, result_data)
        if not isinstance(result_data, dict):
            return None
        return result_data.get("response", result_data)

    def on_reconnect(self, callback: Callable[[], Any]) -> None:
        """Register a callback invoked after every successful reconnect.

        Events emitted by HA while the socket was down are lost, so
        consumers (e.g. the entity index) resync from REST here. The
        callback runs as a background task: ``run()`` must reach the
        receive loop before any ``send_command`` reply can be delivered.
        """
        self._reconnect_listeners.append(callback)

    def _notify_reconnected(self) -> None:
        """Schedule all reconnect callbacks without blocking the receive loop."""
        for callback in list(self._reconnect_listeners):
            try:
                result = callback()
                if asyncio.iscoroutine(result):
                    spawn(result, name="ha-ws-reconnect-callback")
            except Exception:
                self._logger.error("Reconnect callback error", exc_info=True)

    def on_event(self, event_type: str, callback: Callable) -> None:
        if event_type not in self._listeners:
            self._listeners[event_type] = []
        self._listeners[event_type].append(callback)

    # -----------------------------------------------------------------
    # FLOW-VERIFY-1: state-change waiters for post-action verification
    # -----------------------------------------------------------------
    def register_state_waiter(
        self,
        entity_id: str,
        *,
        expected: str | frozenset[str] | None = None,
    ) -> asyncio.Future[str]:
        """Register a waiter that resolves on the next matching state_changed.

        Call this BEFORE issuing the action that is expected to cause the
        state change, to avoid a race where the event arrives before the
        waiter is registered.

        Args:
            entity_id: Entity to watch (e.g. ``"light.keller"``).
            expected: If given, only events whose ``new_state.state`` equals
                this string (or is a member of this set of accepted states)
                resolve the waiter. ``None`` resolves on the first
                ``state_changed`` event for the entity.

        Returns:
            An ``asyncio.Future`` that resolves with the observed
            ``new_state.state`` string. The caller is responsible for
            awaiting it with a timeout and for cancelling on its own error
            paths if desired.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str] = loop.create_future()
        self._state_waiters.setdefault(entity_id, []).append((future, expected))
        return future

    def _dispatch_state_waiters(self, event: dict) -> None:
        """Resolve pending waiters for a ``state_changed`` event."""
        data = event.get("data") or {}
        entity_id = data.get("entity_id") or ""
        new_state = data.get("new_state") or {}
        if not entity_id or not isinstance(new_state, dict):
            return
        state_value = new_state.get("state")
        if not isinstance(state_value, str):
            return
        waiters = self._state_waiters.get(entity_id)
        if not waiters:
            return
        kept: list[tuple[asyncio.Future[str], str | frozenset[str] | None]] = []
        for future, expected in waiters:
            if future.done():
                continue
            if expected is not None and not state_matches_expected(state_value, expected):
                kept.append((future, expected))
                continue
            with contextlib.suppress(asyncio.InvalidStateError):
                future.set_result(state_value)
        if kept:
            self._state_waiters[entity_id] = kept
        else:
            self._state_waiters.pop(entity_id, None)

    def cancel_state_waiter(self, entity_id: str, future: asyncio.Future[str]) -> None:
        """Remove a pending waiter (e.g. on timeout) without resolving it."""
        waiters = self._state_waiters.get(entity_id)
        if not waiters:
            return
        remaining = [(f, exp) for f, exp in waiters if f is not future]
        if remaining:
            self._state_waiters[entity_id] = remaining
        else:
            self._state_waiters.pop(entity_id, None)
        if not future.done():
            future.cancel()
