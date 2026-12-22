"""Async HA REST API client."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx

from app.db.repository import SettingsRepository
from app.ha_client.action_marker import note_ha_action_started
from app.ha_client.auth import get_auth_headers
from app.ha_client.websocket import EntityRegistryInfo, WebSocketResetError, state_matches_expected
from app.security.sensitive_actions import enforce_sensitive_call_policy, policy_already_enforced

if TYPE_CHECKING:
    from app.ha_client.websocket import HAWebSocketClient

logger = logging.getLogger(__name__)

_ha_service_call_context: ContextVar[str | None] = ContextVar("_ha_service_call_context", default=None)
# httpx errors raised before the request left this process: no TCP
# connection (ConnectError / ConnectTimeout) or no free pool slot
# (PoolTimeout). Only these allow a service-call retry over the WebSocket.
_REQUEST_NEVER_SENT_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
)


def is_request_never_sent_error(exc: BaseException) -> bool:
    """True when ``exc`` proves the HA request never left this process (HA unreachable, nothing executed)."""
    return isinstance(exc, _REQUEST_NEVER_SENT_ERRORS)


_direct_ha_write_warning_count = 0
# WebSocket commands that run services or scripts: only ``call_service``
# may send them, so the approval backstop always applies.
_SERVICE_WS_COMMANDS: frozenset[str] = frozenset({"call_service", "execute_script"})

# One render for every media_player: Cast membership (``integration_entities``
# is the authoritative platform check), the device's identifier domains and
# its manufacturer / model / integration-reported name. ``device_attr``
# raises on a None id, so it only runs behind ``if did``.
MEDIA_PLAYER_IDENTITY_TEMPLATE = (
    "{% set ns = namespace(items=[]) %}"
    "{% set cast = integration_entities('cast') %}"
    "{% for s in states.media_player %}"
    "{% set did = device_id(s.entity_id) %}"
    "{% if did %}"
    "{% set ns.items = ns.items + [{'id': s.entity_id, 'cast': s.entity_id in cast, "
    "'integrations': (device_attr(did, 'identifiers') or []) | map('first') | unique | list, "
    "'manufacturer': device_attr(did, 'manufacturer'), 'model': device_attr(did, 'model'), "
    "'name': device_attr(did, 'name')}] %}"
    "{% else %}"
    "{% set ns.items = ns.items + [{'id': s.entity_id, 'cast': s.entity_id in cast}] %}"
    "{% endif %}{% endfor %}"
    "{{ ns.items | tojson }}"
)


def _optional_text(value: Any) -> str | None:
    text = str(value).strip() if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""
    return text or None


def parse_media_player_identities(rows: list[Any]) -> dict[str, Any]:
    """Parse the rows of :data:`MEDIA_PLAYER_IDENTITY_TEMPLATE`.

    Rows that are not objects or lack a ``media_player.*`` id are skipped.
    """
    result: dict[str, Any] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        eid = row.get("id")
        if not isinstance(eid, str) or not eid.startswith("media_player."):
            continue
        raw_integrations = row.get("integrations")
        integrations = sorted(
            {str(item) for item in raw_integrations if isinstance(item, str) and item}
            if isinstance(raw_integrations, list)
            else set()
        )
        if row.get("cast") is True:
            platform: str | None = "cast"
        elif len(integrations) == 1:
            platform = integrations[0]
        else:
            platform = None
        result[eid] = {
            "platform": platform,
            "integrations": integrations,
            "manufacturer": _optional_text(row.get("manufacturer")),
            "model": _optional_text(row.get("model")),
            "name": _optional_text(row.get("name")),
        }
    return result


@contextmanager
def allow_internal_ha_service_calls(source: str) -> Iterator[None]:
    token = _ha_service_call_context.set(f"internal:{source}")
    try:
        yield
    finally:
        _ha_service_call_context.reset(token)


@contextmanager
def mark_verified_ha_service_call(source: str) -> Iterator[None]:
    token = _ha_service_call_context.set(f"verified:{source}")
    try:
        yield
    finally:
        _ha_service_call_context.reset(token)


def get_direct_ha_write_warning_count() -> int:
    return _direct_ha_write_warning_count


def reset_direct_ha_write_warning_count() -> None:
    global _direct_ha_write_warning_count
    _direct_ha_write_warning_count = 0


def _record_direct_ha_write_warning() -> int:
    global _direct_ha_write_warning_count
    _direct_ha_write_warning_count += 1
    return _direct_ha_write_warning_count


@dataclass
class _RegistryRead:
    task: asyncio.Task[Any]
    waiters: int = 0
    published: bool = False


class HARestClient:
    """Async REST client for the Home Assistant API."""

    def __init__(self) -> None:
        self._base_url: str | None = None
        self._client: httpx.AsyncClient | None = None
        # FLOW-VERIFY-1: optional WebSocket observer for post-action state
        # verification. Wired from main.py once both clients exist.
        self._state_observer: HAWebSocketClient | None = None
        # 0.23.0: lightweight TTL caches for registry-derived enrichment
        # data used by the entity index ingest. Avoids hitting
        # /api/template on every single sync.
        self._registry_cache: dict[str, tuple[float, Any]] = {}
        self._registry_cache_ttl_sec: float = 300.0
        # Last successfully fetched registry lookup per key. A failed
        # template render / parse is never cached; callers get this
        # last-good value instead of an empty lookup that would wipe area,
        # alias and device enrichment for every entity.
        self._registry_last_good: dict[str, Any] = {}
        self._registry_reads: dict[str, _RegistryRead] = {}

    async def initialize(self) -> None:
        """Load HA URL from settings and create httpx client."""
        self._base_url = await SettingsRepository.get_value("ha_url")
        if self._base_url:
            self._base_url = self._base_url.rstrip("/")
        headers = await get_auth_headers()
        self._client = httpx.AsyncClient(
            base_url=self._base_url or "",
            headers=headers or {},
            timeout=httpx.Timeout(30.0),
        )
        logger.info("HARestClient initialized with base_url=%s", self._base_url)

    async def close(self) -> None:
        """Close the underlying httpx client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def reload(self) -> None:
        """Re-read ha_url and auth from settings; rebuild the httpx
        client if the base_url changed.

        FLOW-HIGH-9: ``httpx.AsyncClient.base_url`` is immutable after
        construction, so when the setup wizard (or admin settings UI)
        updates ``ha_url``, simply refreshing headers on the existing
        client leaves it pointing at the old host until container
        restart. Rebuild the client when the URL actually changes;
        otherwise fall back to cheap header-only refresh.
        """
        new_url = await SettingsRepository.get_value("ha_url")
        if new_url:
            new_url = new_url.rstrip("/")
        headers = await get_auth_headers()

        if self._client is None:
            self._base_url = new_url
            self._client = httpx.AsyncClient(
                base_url=new_url or "",
                headers=headers or {},
                timeout=httpx.Timeout(30.0),
            )
            logger.info("HARestClient initialized via reload() with base_url=%s", self._base_url)
            return

        if new_url and new_url != self._base_url:
            logger.info(
                "HARestClient base_url changed (%s -> %s); rebuilding client",
                self._base_url,
                new_url,
            )
            old = self._client
            self._base_url = new_url
            self._client = httpx.AsyncClient(
                base_url=new_url,
                headers=headers or {},
                timeout=httpx.Timeout(30.0),
            )
            try:
                await old.aclose()
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError):
                logger.debug("Failed to close old HA REST client", exc_info=True)
            return

        if headers:
            self._client.headers.update(headers)

    async def _refresh_headers(self) -> None:
        """Refresh auth headers and (if the configured ``ha_url``
        changed) rebuild the underlying httpx client so the new
        base_url takes effect.

        Post-:meth:`close` this is a safe no-op: if ``_client`` is
        ``None`` we do not resurrect it here -- callers that want to
        recreate the client after a clean shutdown must call
        :meth:`initialize` or :meth:`reload` explicitly. This matches
        the contract asserted by COR-5 in ``test_ha_client.py``.
        """
        if self._client is None:
            return
        await self.reload()

    async def test_connection(self) -> bool:
        """Test connectivity to HA by hitting GET /api/.

        Returns True if HA responds with 200 and body is {"message": "API running."},
        False otherwise.
        """
        assert self._client is not None
        try:
            resp = await self._client.get("/api/")
            if resp.status_code != 200:
                return False
            data = resp.json()
            return isinstance(data, dict) and data.get("message") == "API running."
        except (httpx.HTTPError, ValueError, TypeError):
            logger.warning("HA connection test failed", exc_info=True)
            return False

    async def is_reachable(self) -> bool:
        """Return False only when a request to HA cannot be sent at all.

        Unreachable means: no HTTP client, or ``GET /api/`` fails before the
        request left this process (connection refused, DNS failure, connect
        or pool timeout) while the WebSocket is not connected either. Any
        HTTP response, whatever its status, and any later error count as
        reachable.
        """
        ws = self._state_observer
        if ws is not None and ws.is_connected():
            return True
        if self._client is None:
            return False
        try:
            await self._client.get("/api/")
        except asyncio.CancelledError:
            raise
        except _REQUEST_NEVER_SENT_ERRORS:
            return False
        except httpx.HTTPError:
            return True
        return True

    async def get_states(self) -> list[dict[str, Any]]:
        """GET /api/states -- returns all entity states."""
        assert self._client is not None
        resp = await self._client.get("/api/states")
        resp.raise_for_status()
        return resp.json()

    async def get_services(self) -> dict[str, Any]:
        """GET /api/services -- returns a dict of domain -> service dict."""
        assert self._client is not None
        resp = await self._client.get("/api/services")
        resp.raise_for_status()
        data = resp.json()
        result: dict[str, Any] = {}
        for entry in data or []:
            result[entry.get("domain", "")] = entry.get("services", {})
        return result

    async def get_state(self, entity_id: str) -> dict[str, Any] | None:
        """GET /api/states/<entity_id> -- returns a single entity state."""
        assert self._client is not None
        resp = await self._client.get(f"/api/states/{entity_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    async def get_calendar_events(
        self,
        entity_id: str,
        start: str,
        end: str,
    ) -> list[dict[str, Any]]:
        """Return Home Assistant calendar events for one calendar entity.

        ``calendar.get_events`` is a read-only HA service (it requires
        ``return_response=True`` and never mutates state). Mark the
        underlying ``call_service`` as an internal call so the global
        "direct HA service write" warning is not raised for every
        calendar entity on every wake briefing run.
        """
        with allow_internal_ha_service_calls("ha_client.get_calendar_events"):
            resp = await self.call_service(
                "calendar",
                "get_events",
                entity_id,
                {"start_date_time": start, "end_date_time": end},
                return_response=True,
            )
        if not isinstance(resp, dict):
            return []
        entry = resp.get(entity_id) or {}
        if not isinstance(entry, dict):
            return []
        events = entry.get("events")
        return events if isinstance(events, list) else []

    async def get_calendar_event_details(self, entity_id: str, start: str, end: str) -> list[dict[str, Any]]:
        """GET /api/calendars/<entity_id> -- events including ``uid`` and ``recurrence_id``.

        ``calendar.get_events`` omits the identifiers that the
        ``calendar/event/update`` and ``calendar/event/delete`` WebSocket
        commands need. ``start``/``end`` must be timezone-aware ISO strings;
        event ``start``/``end`` come back as ``{"dateTime": ...}`` or
        ``{"date": ...}``.
        """
        assert self._client is not None
        resp = await self._client.get(f"/api/calendars/{entity_id}", params={"start": start, "end": end})
        resp.raise_for_status()
        data = resp.json()
        return [event for event in data if isinstance(event, dict)] if isinstance(data, list) else []

    async def send_ws_command(self, msg_type: str, **kwargs: Any) -> dict | None:
        """Send a request-response command over the shared WebSocket connection.

        Raises ``RuntimeError`` when no WebSocket connection is available.
        Returns the command's ``result`` payload; ``None`` means either an
        empty success result or an error, so callers verify the effect.
        """
        if msg_type in _SERVICE_WS_COMMANDS:
            # Service calls must go through call_service (approval backstop).
            raise ValueError(f"WebSocket command '{msg_type}' is not allowed here; use call_service")
        ws = self._state_observer
        if ws is None or not ws.is_connected():
            raise RuntimeError("Home Assistant WebSocket connection is not available")
        # Double-execution guard (app.ha_client.action_marker): a write
        # command may run in HA even when the dispatch later times out.
        note_ha_action_started(msg_type)
        return await ws.send_command(msg_type, **kwargs)

    async def call_service(
        self,
        domain: str,
        service: str,
        entity_id: str | None = None,
        service_data: dict[str, Any] | None = None,
        *,
        return_response: bool = False,
    ) -> dict[str, Any] | None:
        """POST /api/services/<domain>/<service>.

        Approval backstop: a sensitive call (unlock, alarm arm/disarm,
        opening a garage door/gate/door cover) without an approval token
        raises :class:`app.security.sensitive_actions.SensitiveActionBlocked`
        before anything is sent, whatever path it came from (cache replay,
        delayed actions, plugins, AI tasks).
        """
        await enforce_sensitive_call_policy(domain, service, entity_id, service_data, state_fetcher=self.get_state)
        context = _ha_service_call_context.get()
        if context is None:
            warning_count = _record_direct_ha_write_warning()
            logger.warning(
                "Direct HA service write without verified/internal context: %s/%s entity_id=%s warning_count=%d",
                domain,
                service,
                entity_id,
                warning_count,
            )
        payload: dict[str, Any] = {}
        if entity_id:
            payload["entity_id"] = entity_id
        if service_data:
            payload.update(service_data)
        url = f"/api/services/{domain}/{service}"
        if return_response:
            url += "?return_response"

        assert self._client is not None
        # Double-execution guard (app.ha_client.action_marker): flag the
        # dispatch before the request leaves, so a timeout never re-dispatches
        # a task whose HA write may already have run. Read-only services skip.
        note_ha_action_started(service)
        original_exc: Exception | None = None
        try:
            resp = await self._client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            # With ?return_response HA wraps the payload in
            # {"changed_states": [...], "service_response": {...}};
            # callers want the inner response, matching the WS path.
            if return_response and isinstance(data, dict) and "service_response" in data:
                return data["service_response"]
            return data
        except asyncio.CancelledError:
            raise
        except _REQUEST_NEVER_SENT_ERRORS as exc:
            # The request provably never reached HA (no connection was
            # established), so re-sending it over the WebSocket cannot
            # execute the service twice.
            original_exc = exc
        # Any HTTP status (including 5xx), read timeout, or body decode
        # error means HA may already have executed the service: a WS
        # resend could toggle a light, run a script, or pulse a relay twice.
        # Those errors propagate unchanged.

        ws = self._state_observer
        if ws is not None and ws.is_connected():
            logger.info("Falling back to WebSocket for service call %s/%s ...", domain, service)
            # Same call the backstop above already checked.
            with policy_already_enforced():
                ws_result = await ws.call_service(
                    domain,
                    service,
                    entity_id=entity_id,
                    service_data=service_data,
                    return_response=return_response,
                )
            if ws_result is not None:
                logger.debug("WebSocket fallback succeeded for %s/%s", domain, service)
                return ws_result
            logger.warning("WebSocket fallback returned None for %s/%s", domain, service)
        else:
            logger.debug("WebSocket fallback unavailable for %s/%s", domain, service)

        raise original_exc

    async def get_config(self) -> dict[str, Any]:
        """GET /api/config -- returns HA core configuration."""
        assert self._client is not None
        try:
            resp = await self._client.get("/api/config")
            resp.raise_for_status()
            return resp.json()
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, ValueError):
            logger.warning("Failed to fetch HA config", exc_info=True)
            return {}

    async def render_template(self, template: str, variables: dict[str, Any] | None = None) -> str | None:
        """POST /api/template -- render a Jinja2 template server-side.

        Returns the rendered text on success or ``None`` on any error.
        Used by callers that need to resolve registry-only data such as
        ``device_id('<entity_id>')`` without requiring full HA
        WebSocket / registry access.
        """
        if self._client is None:
            return None
        try:
            resp = await self._client.post(
                "/api/template",
                json={"template": template, "variables": variables or {}},
            )
            resp.raise_for_status()
            rendered = (resp.text or "").strip()
            return rendered or None
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, ValueError):
            logger.debug("Template render failed for %r", template, exc_info=True)
            return None

    async def fire_event(
        self,
        event_type: str,
        event_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /api/events/<event_type>."""
        assert self._client is not None
        note_ha_action_started()
        resp = await self._client.post(f"/api/events/{event_type}", json=event_data or {})
        resp.raise_for_status()
        return resp.json()

    async def get_automation_config(self, automation_id: str) -> dict[str, Any] | None:
        """GET /api/config/automation/config/<automation_id>."""
        assert self._client is not None
        resp = await self._client.get(f"/api/config/automation/config/{automation_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    async def save_automation_config(self, automation_id: str, config: dict[str, Any]) -> dict[str, Any]:
        """POST /api/config/automation/config/<automation_id>."""
        assert self._client is not None
        note_ha_action_started()
        resp = await self._client.post(f"/api/config/automation/config/{automation_id}", json=config)
        resp.raise_for_status()
        return resp.json()

    async def delete_automation_config(self, automation_id: str) -> dict[str, Any]:
        """DELETE /api/config/automation/config/<automation_id>."""
        assert self._client is not None
        note_ha_action_started()
        resp = await self._client.delete(f"/api/config/automation/config/{automation_id}")
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # 0.23.0: registry-derived enrichment helpers used by entity ingest.
    # All share a small TTL cache; most wrap /api/template, the entity
    # registry and its aliases are WebSocket-only. Each method returns
    # an empty / None default on any failure so ingest never blocks.
    # ------------------------------------------------------------------
    def _registry_cache_get(self, key: str) -> Any | None:
        entry = self._registry_cache.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if expires_at <= time.monotonic():
            self._registry_cache.pop(key, None)
            return None
        return value

    def _registry_cache_put(self, key: str, value: Any) -> None:
        self._registry_cache[key] = (time.monotonic() + self._registry_cache_ttl_sec, value)

    def clear_area_registry_cache(self) -> None:
        """Drop cached area / alias / device registry data.

        The last-good lookups are kept: they are only a fallback for a
        failed refetch, never served while a fetch succeeds.
        """
        self._registry_cache.clear()
        # A new map detaches older reads. Their waiters will join the new generation.
        self._registry_reads = {}

    async def _read_registry(self, key: str, fetch: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
        """Share one cold read per key. Only the current generation can publish results."""
        while True:
            cached = self._registry_cache_get(key)
            if cached is not None:
                return cached
            reads = self._registry_reads
            read = reads.get(key)
            if read is None:
                read = reads[key] = _RegistryRead(asyncio.create_task(fetch()))
            read.waiters += 1
            try:
                result = await asyncio.shield(read.task)
            finally:
                read.waiters -= 1
                if not read.waiters:
                    reads.pop(key, None)
                    if not read.task.done():
                        read.task.cancel()
                        await asyncio.gather(read.task, return_exceptions=True)

            if reads is not self._registry_reads:
                continue
            if result is not None and not read.published:
                self._registry_last_good[key] = result
                self._registry_cache_put(key, result)
                read.published = True
            return result

    def has_registry_data(self, key: str) -> bool:
        """Return True once the registry lookup ``key`` has been fetched successfully."""
        return key in self._registry_last_good

    async def _fetch_registry_lookup(
        self,
        key: str,
        template: str,
        parse_rows: Callable[[list[Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Render a registry template and parse its JSON list output.

        Success is cached for the registry TTL and remembered as last-good.
        A failed render (``None``), unparsable JSON, or a non-list payload
        is NOT cached: the call returns a copy of the last-good lookup (or
        an empty dict when none exists yet) and the next call retries.
        """

        async def fetch() -> dict[str, Any] | None:
            rendered = await self.render_template(template)
            if rendered:
                try:
                    data = json.loads(rendered)
                    if isinstance(data, list):
                        return parse_rows(data)
                except (ValueError, TypeError, AttributeError):
                    logger.debug("Failed to parse %s template output", key, exc_info=True)
            return None

        result = await self._read_registry(key, fetch)
        if result is None:
            last_good = self._registry_last_good.get(key)
            logger.warning(
                "HA registry lookup %s failed; %s",
                key,
                "keeping last good lookup" if last_good is not None else "no previous lookup available",
            )
            return dict(last_good) if last_good is not None else {}
        return result

    async def get_area_registry(self) -> dict[str, str]:
        """Return ``{area_id: area_name}`` from the HA area registry."""
        # ``tojson`` escapes quotes / backslashes in area names; string
        # interpolation produced invalid JSON for a name containing '"'.
        template = (
            "{% set ns = namespace(items=[]) %}"
            "{% for a in areas() %}"
            "{% set name = area_name(a) %}"
            "{% set floor = floor_name(name) if name and floor_name is defined else none %}"
            "{% set tags = labels(a) | map('label_name') | list if labels is defined and 'label_name' is filter else [] %}"
            "{% set ns.items = ns.items + [{'id': a, 'name': name, 'floor': floor, 'labels': tags}] %}"
            "{% endfor %}"
            "{{ ns.items | tojson }}"
        )

        def _parse(rows: list[Any]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for row in rows:
                aid = row.get("id")
                name = row.get("name")
                if aid and name:
                    floor = row.get("floor")
                    labels = row.get("labels")
                    tags = (
                        tuple(tag for tag in labels if isinstance(tag, str) and tag) if isinstance(labels, list) else ()
                    )
                    result[str(aid)] = (str(name), floor if isinstance(floor, str) else "", tags)
            return result

        areas = await self._fetch_registry_lookup("area_registry", template, _parse)
        return {aid: name for aid, (name, _, _) in areas.items()}

    def cached_music_areas(self) -> dict[str, tuple[str, tuple[str, ...]]] | None:
        """Return current floor and label names by area ID, never the last-good fallback."""
        areas = self._registry_cache_get("area_registry")
        if areas is None:
            return None
        return {aid: (floor, labels) for aid, (_, floor, labels) in areas.items()}

    async def get_entity_aliases(self) -> dict[str, list[str]]:
        """Return ``{entity_id: [alias, ...]}`` from HA's entity registry.

        HA keeps per-entity aliases in the entity registry only (never in
        state attributes), and ``config/entity_registry/list`` omits them:
        the WebSocket client reads them per entity with
        ``config/entity_registry/get_entries`` for every registry entity
        that is neither hidden nor disabled. Cached for the registry TTL
        like the other lookups (dropped by :meth:`clear_area_registry_cache`
        on registry events); a failed read is not cached and returns the
        last-good lookup, or an empty one before the first success.
        """
        key = "entity_aliases"
        result = await self._read_registry(key, self._load_entity_aliases)
        if result is not None:
            return result
        last_good = self._registry_last_good.get(key)
        logger.warning(
            "HA entity alias lookup failed; %s",
            "keeping last good lookup" if last_good is not None else "continuing without aliases",
        )
        return dict(last_good) if last_good is not None else {}

    async def _load_entity_aliases(self) -> dict[str, list[str]] | None:
        registry = await self.get_entity_registry()
        ws = self._state_observer
        reader = getattr(ws, "get_entity_aliases", None) if ws is not None else None
        if registry.entity_ids and callable(reader) and ws.is_connected():
            try:
                fetched = await reader(registry.entity_ids)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("WebSocket get_entity_aliases failed", exc_info=True)
                fetched = None
            if isinstance(fetched, dict):
                return fetched
        return None

    async def get_device_names(self) -> dict[str, str]:
        """Return ``{entity_id: device_name}`` for entities with a parent device."""
        template = (
            "{% set ns = namespace(items=[]) %}"
            "{% for s in states %}"
            "{% set did = device_id(s.entity_id) %}"
            "{% if did %}"
            "{% set dname = device_attr(did, 'name_by_user') or device_attr(did, 'name') %}"
            "{% if dname %}"
            "{% set ns.items = ns.items + [{'id': s.entity_id, 'name': dname}] %}"
            "{% endif %}{% endif %}{% endfor %}"
            "{{ ns.items | tojson }}"
        )

        def _parse(rows: list[Any]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for row in rows:
                eid = row.get("id")
                name = row.get("name")
                if eid and name:
                    result[eid] = str(name)
            return result

        return await self._fetch_registry_lookup("device_names", template, _parse)

    async def get_entity_areas(self) -> dict[str, str]:
        """Return ``{entity_id: area_id}`` from the HA entity / device area registry."""
        template = (
            "{% set ns = namespace(items=[]) %}"
            "{% for s in states %}"
            "{% set aid = area_id(s.entity_id) %}"
            "{% if aid %}"
            "{% set ns.items = ns.items + [{'id': s.entity_id, 'area': aid}] %}"
            "{% endif %}{% endfor %}"
            "{{ ns.items | tojson }}"
        )

        def _parse(rows: list[Any]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for row in rows:
                eid = row.get("id")
                aid = row.get("area")
                if eid and aid:
                    result[eid] = str(aid)
            return result

        return await self._fetch_registry_lookup("entity_areas", template, _parse)

    async def get_device_registry(self) -> dict[str, dict[str, str | None]]:
        """Return ``{device_id: {"name": ..., "area_id": ...}}`` for devices with entities.

        Feeds the satellite origin lookup (device_id -> area). Only devices
        that own at least one entity are listed; a voice satellite always
        owns its ``assist_satellite`` entity.
        """
        template = (
            "{% set ns = namespace(ids=[], items=[]) %}"
            "{% for s in states %}"
            "{% set did = device_id(s.entity_id) %}"
            "{% if did and did not in ns.ids %}"
            "{% set ns.ids = ns.ids + [did] %}"
            "{% set ns.items = ns.items + [{'id': did, "
            "'name': device_attr(did, 'name_by_user') or device_attr(did, 'name'), "
            "'area': device_attr(did, 'area_id')}] %}"
            "{% endif %}{% endfor %}"
            "{{ ns.items | tojson }}"
        )

        def _parse(rows: list[Any]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for row in rows:
                did = row.get("id")
                if not did:
                    continue
                name = row.get("name")
                area = row.get("area")
                result[str(did)] = {
                    "name": str(name) if name else None,
                    "area_id": str(area) if area else None,
                }
            return result

        return await self._fetch_registry_lookup("device_registry", template, _parse)

    async def get_media_player_identities(self) -> dict[str, dict[str, Any]]:
        """Return ``{entity_id: identity}`` for every ``media_player`` entity.

        ``identity`` holds ``platform`` (``"cast"`` for entities of the Google
        Cast integration, else the device's identifier domain when it has
        exactly one, else None), ``integrations`` (the device's identifier
        domains) and the device's ``manufacturer``, ``model`` and ``name``
        (the integration-reported name, not ``name_by_user``). Entities
        without a device carry None identity fields. One template render,
        cached and failing soft like the other registry lookups (see
        :func:`parse_media_player_identities`).
        """
        return await self._fetch_registry_lookup(
            "media_player_identities", MEDIA_PLAYER_IDENTITY_TEMPLATE, parse_media_player_identities
        )

    @property
    def hidden_entity_ids_loaded(self) -> bool:
        """True once the hidden/disabled entity list was fetched from HA successfully.

        Before that, :meth:`get_hidden_entity_ids` returns an empty set that
        does NOT mean "no hidden entities" (the registry is WebSocket-only).
        """
        return self.has_registry_data("entity_registry")

    def cached_entity_platform(self, entity_id: str) -> str | None:
        """Read a playback entity's integration from the current registry snapshot."""
        registry: EntityRegistryInfo | None = self._registry_cache_get("entity_registry")
        if registry is None or entity_id in registry.hidden_ids:
            return None
        return registry.platforms.get(entity_id)

    def cached_media_player_sources(self, entity_id: str) -> tuple[str, ...]:
        """Read a Music Assistant player's HA sources, pending agent visibility checks."""
        registry: EntityRegistryInfo | None = self._registry_cache_get("entity_registry")
        if registry is None or entity_id in registry.hidden_ids:
            return ()
        return tuple(eid for eid in registry.media_player_sources.get(entity_id, ()) if eid not in registry.hidden_ids)

    def cached_is_assistant_volume(self, entity_id: str) -> bool:
        """Check the ESPHome Assistant Volume identity independently of HA renames."""
        registry: EntityRegistryInfo | None = self._registry_cache_get("entity_registry")
        if registry is None or entity_id in registry.hidden_ids:
            return False
        return entity_id in registry.assistant_volume_ids

    def timer_ringing_device_hint(self, entity_id: str) -> str | None:
        """Filter sensor events locally. Always revalidate ownership and access before announcing."""
        registry = self._registry_last_good.get("entity_registry")
        if not isinstance(registry, EntityRegistryInfo) or entity_id not in registry.timer_ringing_ids:
            return None
        if entity_id in registry.hidden_ids:
            return None
        return registry.device_ids.get(entity_id)

    def cached_device_id_for_entity(self, entity_id: str) -> str | None:
        """Read a playback entity's device from the unexpired registry snapshot.

        Callers must still check agent visibility for the current turn.
        """
        registry: EntityRegistryInfo | None = self._registry_cache_get("entity_registry")
        if registry is None or entity_id in registry.hidden_ids:
            return None
        return registry.device_ids.get(entity_id)

    def cached_entities_for_device(self, device_id: str) -> tuple[str, ...] | None:
        """Return satellite, player and assistant volume IDs pending agent visibility checks.

        None means no current device links are cached. An empty tuple means
        the snapshot has device links but none for this device.
        """
        registry: EntityRegistryInfo | None = self._registry_cache_get("entity_registry")
        if registry is None or not registry.device_ids:
            return None
        return registry.entities_by_device.get(device_id, ())

    async def get_entity_registry(self) -> EntityRegistryInfo:
        """Return visibility, names, categories and device links from HA's entity registry.

        HA only exposes the entity registry via WebSocket
        (``config/entity_registry/list``), so one WS round trip serves all views.
        A success is cached for the registry TTL (dropped by
        :meth:`clear_area_registry_cache` on registry events) and kept as
        last-good. A failed or unavailable fetch is not cached and returns
        the last-good registry, or an empty one before the first success
        (see :attr:`hidden_entity_ids_loaded`).
        """
        result = await self._read_registry("entity_registry", self._load_entity_registry)
        if result is None:
            # Never publish a failed read as an empty list of hidden entities.
            return self._registry_last_good.get("entity_registry") or EntityRegistryInfo()
        return result

    async def _load_entity_registry(self) -> EntityRegistryInfo | None:
        result: EntityRegistryInfo | None = None
        # PREFER-WS: entity registry is a WebSocket-only API in HA.
        ws = self._state_observer
        if ws is not None and ws.is_connected():
            try:
                result = await ws.get_entity_registry()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("WebSocket get_entity_registry failed", exc_info=True)
                result = None
        else:
            logger.debug(
                "WebSocket not available for entity_registry query "
                "(ws=%s connected=%s); keeping last known registry data for this sync.",
                ws is not None,
                ws.is_connected() if ws else False,
            )
        if not isinstance(result, EntityRegistryInfo):
            return None
        logger.info(
            "Fetched %d hidden/disabled entities and %d own entity names from HA registry",
            len(result.hidden_ids),
            len(result.user_names),
        )
        return result

    async def get_hidden_entity_ids(self) -> set[str]:
        """Return entity IDs that are hidden or disabled in HA's entity registry.

        Thin view of :meth:`get_entity_registry` (same cache and last-good
        fallback); an empty set before the first successful fetch.
        """
        return set((await self.get_entity_registry()).hidden_ids)

    async def get_user_language(self) -> str | None:
        """Return the HA-configured UI language code (e.g. ``de``, ``en``)."""
        cached = self._registry_cache_get("user_language")
        if cached is not None:
            return cached or None
        try:
            cfg = await self.get_config()
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, ValueError):
            cfg = {}
        lang = cfg.get("language") if isinstance(cfg, dict) else None
        result = str(lang) if isinstance(lang, str) and lang else ""
        self._registry_cache_put("user_language", result)
        return result or None

    async def get_history_period(
        self,
        start_time_utc: datetime,
        *,
        entity_id: str | None = None,
        end_time_utc: datetime | None = None,
        significant_changes_only: bool = True,
        minimal_response: bool = True,
        no_attributes: bool = True,
    ) -> list[list[dict[str, Any]]]:
        """GET /api/history/period/<start> -- Recorder state changes.

        Returns HA's nested list format (one inner list per entity when
        ``filter_entity_id`` is set). Requires the Recorder integration.
        """
        if self._client is None:
            return []
        if start_time_utc.tzinfo is None:
            start_time_utc = start_time_utc.replace(tzinfo=UTC)
        start_iso = start_time_utc.astimezone(UTC).isoformat()
        path = f"/api/history/period/{quote(start_iso, safe='')}"
        params: dict[str, str] = {}
        if entity_id:
            params["filter_entity_id"] = entity_id
        if end_time_utc is not None:
            if end_time_utc.tzinfo is None:
                end_time_utc = end_time_utc.replace(tzinfo=UTC)
            params["end_time"] = end_time_utc.astimezone(UTC).isoformat()
        if significant_changes_only:
            params["significant_changes_only"] = "true"
        if minimal_response:
            params["minimal_response"] = "true"
        if no_attributes:
            params["no_attributes"] = "true"
        resp = await self._client.get(path, params=params)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else []

    # ------------------------------------------------------------------
    # FLOW-VERIFY-1: post-action state verification helpers.
    # ------------------------------------------------------------------
    def set_state_observer(self, ws_client: HAWebSocketClient | None) -> None:
        """Attach the running WebSocket client so ``expect_state`` can use it."""
        self._state_observer = ws_client

    @asynccontextmanager
    async def expect_state(
        self,
        entity_id: str,
        *,
        expected: str | frozenset[str] | None,
        timeout: float = 1.5,
        poll_interval: float = 0.25,
        poll_max: float = 1.0,
    ):
        """Register a state-change waiter BEFORE the trigger, resolve it after.

        Priority order:
          1. If a connected WS observer is available, register a waiter for the
             next ``state_changed`` event on ``entity_id`` (matching
             ``expected`` if given; a frozenset is a set of accepted states).
             After the ``with`` body exits, wait up to
             ``timeout`` seconds for it to resolve.
          2. If no WS observer is connected or the waiter times out, fall back
             to polling :meth:`get_state` every ``poll_interval`` seconds for
             up to ``poll_max`` seconds (or until the state matches
             ``expected``; the last observed state wins on timeout).

        Yields a mutable ``dict`` with a single ``"new_state"`` entry that is
        populated on exit. Callers read the observed state from that dict.
        """
        result: dict[str, Any] = {"new_state": None}
        observer = self._state_observer
        future: asyncio.Future[str] | None = None
        if observer is not None and observer.is_connected():
            try:
                future = observer.register_state_waiter(entity_id, expected=expected)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug(
                    "Failed to register WS state waiter for %s",
                    entity_id,
                    exc_info=True,
                )
                future = None
        try:
            yield result
        except asyncio.CancelledError:
            if future is not None and observer is not None:
                observer.cancel_state_waiter(entity_id, future)
            raise
        except Exception:
            if future is not None and observer is not None:
                observer.cancel_state_waiter(entity_id, future)
            raise

        if future is not None and observer is not None:
            try:
                state = await asyncio.wait_for(future, timeout=timeout)
                result["new_state"] = state
                return
            except TimeoutError:
                observer.cancel_state_waiter(entity_id, future)
            except asyncio.CancelledError:
                observer.cancel_state_waiter(entity_id, future)
                raise
            except WebSocketResetError:
                logger.debug(
                    "WS state waiter for %s raised, falling back to polling",
                    entity_id,
                    exc_info=True,
                )
                observer.cancel_state_waiter(entity_id, future)

        result["new_state"] = await self._poll_state_until(
            entity_id,
            expected,
            interval=poll_interval,
            max_seconds=poll_max,
        )

    async def _poll_state_until(
        self,
        entity_id: str,
        expected: str | frozenset[str] | None,
        *,
        interval: float,
        max_seconds: float,
    ) -> str | None:
        """Poll get_state until state matches expected or budget elapsed.

        Returns the last observed state (even if it never matched), so the
        caller can still include something meaningful in speech/logs.
        """
        deadline = time.monotonic() + max(0.0, max_seconds)
        last_state: str | None = None
        while True:
            try:
                state_resp = await self.get_state(entity_id)
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, ValueError):
                logger.debug(
                    "get_state polling failed for %s",
                    entity_id,
                    exc_info=True,
                )
                state_resp = None
            if state_resp:
                last_state = state_resp.get("state")
                if state_matches_expected(last_state, expected):
                    return last_state
            if time.monotonic() >= deadline:
                return last_state
            await asyncio.sleep(interval)


async def test_ha_connection(url: str, token: str) -> bool:
    """Test an HA connection with ad-hoc URL and token (for setup wizard)."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
            resp = await client.get(f"{url.rstrip('/')}/api/", headers=headers)
            return resp.status_code == 200
    except httpx.HTTPError:
        return False
