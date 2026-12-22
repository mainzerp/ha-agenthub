"""Tests for HA-AgentHub integration: config flow, options flow, WebSocket reconnect, and URL normalization.

These tests mock homeassistant dependencies so the integration can be exercised
without installing the full HA core package.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class _FakeChatLog:
    """Stand-in for HA's ChatLog: records streamed deltas and added content.

    ``async_add_delta_content_stream`` mirrors the real API shape (an async
    generator consuming the delta stream) so the production ``async for``
    loop drives the receive loop exactly as HA core would.
    """

    def __init__(self):
        self.deltas: list[dict] = []
        self.added_content: list = []
        self.stream_agent_ids: list = []

    def async_add_delta_content_stream(self, agent_id, stream):
        self.stream_agent_ids.append(agent_id)

        async def _consume():
            async for delta in stream:
                self.deltas.append(delta)
                yield delta

        return _consume()

    def async_add_assistant_content_without_tools(self, content):
        # Sync @callback in HA core (2025.4+) -- must NOT be a coroutine,
        # otherwise it masks the await-of-sync bug in the production code.
        self.added_content.append(content)


# ---------------------------------------------------------------------------
# 5.3.1  _normalize_url  --  config_flow.py
# ---------------------------------------------------------------------------


class TestNormalizeUrlConfigFlow:
    """Test _normalize_url from config_flow.py."""

    def _get_fn(self):
        from custom_components.ha_agenthub.config_flow import _normalize_url

        return _normalize_url

    def test_valid_url_http(self):
        fn = self._get_fn()
        assert fn("http://example.com") == "http://example.com"

    def test_valid_url_https(self):
        fn = self._get_fn()
        assert fn("https://example.com") == "https://example.com"

    def test_strips_trailing_slash(self):
        fn = self._get_fn()
        assert fn("http://example.com/") == "http://example.com"

    def test_strips_trailing_slashes(self):
        fn = self._get_fn()
        assert fn("https://example.com///") == "https://example.com"

    def test_trims_whitespace(self):
        fn = self._get_fn()
        assert fn("  http://example.com  ") == "http://example.com"

    def test_empty_url_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("")

    def test_none_url_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn(None)

    def test_whitespace_only_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("   ")

    def test_embedded_whitespace_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("http://exa mple.com")

    def test_missing_scheme_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("example.com")

    def test_ftp_scheme_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("ftp://example.com")

    def test_tab_whitespace_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("http://exa\tmple.com")

    def test_newline_whitespace_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("http://exa\nmple.com")

    def test_no_host_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("http://")


# ---------------------------------------------------------------------------
# 5.3.2  _normalize_url  --  __init__.py
# ---------------------------------------------------------------------------


class TestNormalizeUrlInit:
    """Test _normalize_url from __init__.py."""

    def _get_fn(self):
        from custom_components.ha_agenthub.__init__ import _normalize_url

        return _normalize_url

    def test_valid_url_http(self):
        fn = self._get_fn()
        assert fn("http://example.com") == "http://example.com"

    def test_valid_url_https(self):
        fn = self._get_fn()
        assert fn("https://example.com") == "https://example.com"

    def test_strips_trailing_slash(self):
        fn = self._get_fn()
        assert fn("http://example.com/") == "http://example.com"

    def test_empty_url_returns_empty(self):
        fn = self._get_fn()
        assert fn("") == ""

    def test_missing_scheme_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("example.com")

    def test_nonempty_without_scheme_raises(self):
        fn = self._get_fn()
        with pytest.raises(ValueError):
            fn("host:8080")

    def test_none_url_returns_empty(self):
        fn = self._get_fn()
        assert fn(None) == ""


# ---------------------------------------------------------------------------
# 5.3.3  Cross-validation: both _normalize_url implementations agree
# ---------------------------------------------------------------------------


class TestNormalizeUrlConsistency:
    """Ensure both _normalize_url implementations produce the same result
    for all valid inputs."""

    def _get_fns(self):
        from custom_components.ha_agenthub.__init__ import _normalize_url as ini_norm
        from custom_components.ha_agenthub.config_flow import _normalize_url as cfg_norm

        return cfg_norm, ini_norm

    @pytest.mark.parametrize(
        "url",
        [
            "http://example.com",
            "https://example.com",
            "http://example.com/",
            "  http://example.com  ",
            "https://server:8080",
            "http://192.168.1.1:8123",
            "https://sub.domain.example.com",
            "http://localhost:8080/path",
            "https://example.com/path/to/resource",
        ],
    )
    def test_both_agree_on_valid(self, url):
        cfg_norm, ini_norm = self._get_fns()
        assert cfg_norm(url) == ini_norm(url), f"Mismatch for URL: {url!r}"


# ---------------------------------------------------------------------------
# 5.3.4  Config flow URL validation  (mocked HTTP)
# ---------------------------------------------------------------------------


class TestValidateConnection:
    """Test _validate_connection with a mocked shared client session."""

    def _get_fn(self):
        from custom_components.ha_agenthub.config_flow import _validate_connection

        return _validate_connection

    def _patch_session(self, mock_resp):
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_resp)
        return patch(
            "custom_components.ha_agenthub.config_flow.async_get_clientsession",
            return_value=mock_session,
        )

    def _make_response(self, status, json_payload=None, json_error=None):
        mock_resp = MagicMock()
        mock_resp.status = status
        if json_error is not None:
            mock_resp.json = AsyncMock(side_effect=json_error)
        else:
            mock_resp.json = AsyncMock(return_value=json_payload)
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=None)
        return mock_resp

    @pytest.mark.asyncio
    async def test_invalid_url_returns_error(self):
        fn = self._get_fn()
        result = await fn(MagicMock(), "not-a-valid-url", "key123")
        assert result == "invalid_url"

    @pytest.mark.asyncio
    async def test_empty_api_key_returns_invalid_auth(self):
        fn = self._get_fn()
        result = await fn(MagicMock(), "http://example.com", "")
        assert result == "invalid_auth"

    @pytest.mark.asyncio
    async def test_successful_connection(self):
        mock_resp = self._make_response(200, json_payload={"status": "ok"})

        with self._patch_session(mock_resp):
            fn = self._get_fn()
            result = await fn(MagicMock(), "http://example.com", "key123")
            assert result is None

    @pytest.mark.asyncio
    async def test_401_returns_invalid_auth(self):
        mock_resp = self._make_response(401)

        with self._patch_session(mock_resp):
            fn = self._get_fn()
            result = await fn(MagicMock(), "http://example.com", "key123")
            assert result == "invalid_auth"

    @pytest.mark.asyncio
    async def test_403_returns_invalid_auth(self):
        mock_resp = self._make_response(403)

        with self._patch_session(mock_resp):
            fn = self._get_fn()
            result = await fn(MagicMock(), "http://example.com", "key123")
            assert result == "invalid_auth"

    @pytest.mark.asyncio
    async def test_500_returns_cannot_connect(self):
        mock_resp = self._make_response(500)

        with self._patch_session(mock_resp):
            fn = self._get_fn()
            result = await fn(MagicMock(), "http://example.com", "key123")
            assert result == "cannot_connect"

    @pytest.mark.asyncio
    async def test_malformed_json_returns_cannot_connect(self):
        mock_resp = self._make_response(200, json_error=ValueError("no json"))

        with self._patch_session(mock_resp):
            fn = self._get_fn()
            result = await fn(MagicMock(), "http://example.com", "key123")
            assert result == "cannot_connect"

    @pytest.mark.asyncio
    async def test_non_dict_json_returns_cannot_connect(self):
        mock_resp = self._make_response(200, json_payload=["not", "a", "dict"])

        with self._patch_session(mock_resp):
            fn = self._get_fn()
            result = await fn(MagicMock(), "http://example.com", "key123")
            assert result == "cannot_connect"

    @pytest.mark.asyncio
    async def test_unhealthy_payload_returns_cannot_connect(self):
        mock_resp = self._make_response(200, json_payload={"status": "degraded"})

        with self._patch_session(mock_resp):
            fn = self._get_fn()
            result = await fn(MagicMock(), "http://example.com", "key123")
            assert result == "cannot_connect"


# ---------------------------------------------------------------------------
# 5.3.5  WebSocket reconnect logic
# ---------------------------------------------------------------------------


class TestWebSocketReconnect:
    """Test WebSocket reconnect loop behaviour."""

    def _get_reconnect_constants(self):
        from custom_components.ha_agenthub import const

        return const

    def test_reconnect_base_delay_is_positive(self):
        const = self._get_reconnect_constants()
        assert const.RECONNECT_BASE_DELAY > 0

    def test_reconnect_max_delay_gt_base(self):
        const = self._get_reconnect_constants()
        assert const.RECONNECT_MAX_DELAY > const.RECONNECT_BASE_DELAY

    def test_exponential_backoff_formula(self):
        const = self._get_reconnect_constants()
        delay = const.RECONNECT_BASE_DELAY
        iterations = []
        for _ in range(10):
            iterations.append(delay)
            delay = min(delay * 2, const.RECONNECT_MAX_DELAY)
        assert iterations[0] == const.RECONNECT_BASE_DELAY
        for i in range(1, len(iterations)):
            assert iterations[i] >= iterations[i - 1]
        all_clamped = [d for d in iterations if d == const.RECONNECT_MAX_DELAY]
        assert len(all_clamped) > 0

    def test_ws_path_is_defined(self):
        const = self._get_reconnect_constants()
        assert const.WS_PATH == "/ws/conversation"

    def test_heartbeat_interval_reasonable(self):
        const = self._get_reconnect_constants()
        assert const.WS_HEARTBEAT_INTERVAL > 0
        assert const.WS_HEARTBEAT_INTERVAL < 300

    def test_idle_threshold_gt_heartbeat(self):
        const = self._get_reconnect_constants()
        assert const.WS_IDLE_THRESHOLD > const.WS_HEARTBEAT_INTERVAL

    def test_idle_threshold_below_container_idle_kill(self):
        # uvicorn closes idle /ws/conversation sockets after
        # ws-ping-interval (30s) + ws-ping-timeout (10s) = 40s. The probe
        # threshold must stay below that or every request after >40s of
        # silence sends on a dead socket and falls back to REST.
        const = self._get_reconnect_constants()
        assert const.WS_IDLE_THRESHOLD < 40


# ---------------------------------------------------------------------------
# 5.3.6 WebSocket receive timeout is configurable via options
# ---------------------------------------------------------------------------


class TestWsReceiveTimeout:
    def _make_entity(self, options: dict | None = None):
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "test-entry"
        entry.options = options or {}
        entry.async_create_background_task = MagicMock(return_value=MagicMock())
        entry.async_on_unload = MagicMock()
        return HaAgentHubConversationEntity(entry, "http://example.com", "key")

    @pytest.mark.asyncio
    async def test_default_timeout_used_when_no_option_set(self):
        from custom_components.ha_agenthub.const import DEFAULT_WS_RECEIVE_TIMEOUT

        entity = self._make_entity()
        entity._ws = MagicMock()
        entity._ws.send_json = AsyncMock()
        entity._ws.receive = AsyncMock(
            return_value=MagicMock(type=1, data='{"done": true, "token": "hi"}')
        )

        user_input = MagicMock()
        user_input.conversation_id = "c1"
        user_input.text = "hello"
        user_input.language = "en"
        user_input.device_id = None

        with (
            patch(
                "custom_components.ha_agenthub.conversation.aiohttp.WSMsgType",
                type("WSMsgType", (), {"TEXT": 1}),
            ),
            patch(
                "custom_components.ha_agenthub.conversation.asyncio.wait_for",
                wraps=asyncio.wait_for,
            ) as mock_wait,
        ):
            chat_log = _FakeChatLog()
            turn_ws = await entity._ws_send_locked(user_input)
            await entity._process_via_ws_read(user_input, chat_log, turn_ws)

        timeout = mock_wait.call_args.kwargs["timeout"]
        assert timeout == DEFAULT_WS_RECEIVE_TIMEOUT

    @pytest.mark.asyncio
    async def test_timeout_read_from_entry_options(self):
        from custom_components.ha_agenthub.const import CONF_WS_RECEIVE_TIMEOUT

        entity = self._make_entity({CONF_WS_RECEIVE_TIMEOUT: 200})
        entity._ws = MagicMock()
        entity._ws.send_json = AsyncMock()
        entity._ws.receive = AsyncMock(
            return_value=MagicMock(type=1, data='{"done": true, "token": "hi"}')
        )

        user_input = MagicMock()
        user_input.conversation_id = "c1"
        user_input.text = "hello"
        user_input.language = "en"
        user_input.device_id = None

        with (
            patch(
                "custom_components.ha_agenthub.conversation.aiohttp.WSMsgType",
                type("WSMsgType", (), {"TEXT": 1}),
            ),
            patch(
                "custom_components.ha_agenthub.conversation.asyncio.wait_for",
                wraps=asyncio.wait_for,
            ) as mock_wait,
        ):
            chat_log = _FakeChatLog()
            turn_ws = await entity._ws_send_locked(user_input)
            await entity._process_via_ws_read(user_input, chat_log, turn_ws)

        timeout = mock_wait.call_args.kwargs["timeout"]
        assert timeout == 200.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "invalid_timeout", ["not-a-number", 0, -1, True, float("nan"), float("inf")]
    )
    async def test_invalid_timeout_option_falls_back_to_default(self, invalid_timeout):
        from custom_components.ha_agenthub.const import (
            CONF_WS_RECEIVE_TIMEOUT,
            DEFAULT_WS_RECEIVE_TIMEOUT,
        )

        entity = self._make_entity({CONF_WS_RECEIVE_TIMEOUT: invalid_timeout})
        entity._ws = MagicMock()
        entity._ws.send_json = AsyncMock()
        entity._ws.receive = AsyncMock(
            return_value=MagicMock(type=1, data='{"done": true, "token": "hi"}')
        )

        user_input = MagicMock()
        user_input.conversation_id = "c1"
        user_input.text = "hello"
        user_input.language = "en"
        user_input.device_id = None

        with (
            patch(
                "custom_components.ha_agenthub.conversation.aiohttp.WSMsgType",
                type("WSMsgType", (), {"TEXT": 1}),
            ),
            patch(
                "custom_components.ha_agenthub.conversation.asyncio.wait_for",
                wraps=asyncio.wait_for,
            ) as mock_wait,
        ):
            chat_log = _FakeChatLog()
            turn_ws = await entity._ws_send_locked(user_input)
            await entity._process_via_ws_read(user_input, chat_log, turn_ws)

        timeout = mock_wait.call_args.kwargs["timeout"]
        assert timeout == DEFAULT_WS_RECEIVE_TIMEOUT


# ---------------------------------------------------------------------------
# P1: narrowed WS-lock critical section (connect+send locked, read unlocked)
# ---------------------------------------------------------------------------


class TestWsLockNarrowing:
    """P1: the streaming read runs outside ``_ws_lock`` on a turn-owned
    socket; a concurrent turn must not queue behind a slow read."""

    def _make_entity(self, options: dict | None = None):
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "test-entry"
        entry.options = options or {}
        entry.async_create_background_task = MagicMock(return_value=MagicMock())
        entry.async_on_unload = MagicMock()
        return HaAgentHubConversationEntity(entry, "http://example.com", "key")

    def _make_user_input(self, cid: str, text: str):
        user_input = MagicMock()
        user_input.conversation_id = cid
        user_input.text = text
        user_input.language = "en"
        user_input.device_id = None
        return user_input

    def _make_ws(self, receive):
        ws = MagicMock()
        ws.closed = False
        ws.send_json = AsyncMock()
        ws.close = AsyncMock()
        ws.receive = receive
        return ws

    @pytest.mark.asyncio
    async def test_concurrent_turn_not_blocked_behind_slow_read(self):
        import json
        import time

        import aiohttp

        entity = self._make_entity()
        release_turn1 = asyncio.Event()

        async def _slow_receive():
            await release_turn1.wait()
            return MagicMock(
                type=aiohttp.WSMsgType.TEXT,
                data=json.dumps({"done": True, "token": "turn one"}),
            )

        ws1 = self._make_ws(AsyncMock(side_effect=_slow_receive))
        ws2 = self._make_ws(
            AsyncMock(
                return_value=MagicMock(
                    type=aiohttp.WSMsgType.TEXT,
                    data=json.dumps({"done": True, "token": "turn two"}),
                )
            )
        )

        entity._ws = ws1
        entity._ws_last_active = time.monotonic()

        async def _connect_second():
            # Turn 2 finds no shared socket (turn 1 owns it) and connects anew.
            entity._ws = ws2
            return True

        with patch.object(entity, "_connect_ws_locked", side_effect=_connect_second):
            turn1 = asyncio.create_task(
                entity._async_bridge_to_container(
                    self._make_user_input("c1", "one"), _FakeChatLog()
                )
            )
            await asyncio.sleep(0.05)  # turn 1 is now blocked in its read
            turn2 = asyncio.create_task(
                entity._async_bridge_to_container(
                    self._make_user_input("c2", "two"), _FakeChatLog()
                )
            )
            # Turn 2 completes while turn 1 is still blocked in its read --
            # with the pre-P1 whole-cycle lock this would time out.
            result2 = await asyncio.wait_for(turn2, timeout=1.0)
            assert not turn1.done()
            release_turn1.set()
            result1 = await asyncio.wait_for(turn1, timeout=1.0)

        assert result1 is not None and result2 is not None
        ws1.send_json.assert_awaited_once()
        ws2.send_json.assert_awaited_once()
        # Turn 2 finished first and republished its socket; turn 1's
        # finished socket was closed instead of replacing it.
        assert entity._ws is ws2
        ws1.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_midstream_failure_closes_turn_socket_and_skips_rest(self):
        import time

        import aiohttp

        entity = self._make_entity()
        # Transport error mid-stream (the conftest aiohttp mock only defines
        # WSMsgType.TEXT, so fail via ClientError instead of a CLOSED frame).
        ws = self._make_ws(
            AsyncMock(side_effect=aiohttp.ClientError("closed mid-stream"))
        )
        entity._ws = ws
        entity._ws_last_active = time.monotonic()

        with patch.object(
            entity, "_process_via_rest", new_callable=AsyncMock
        ) as mock_rest:
            result = await entity._async_bridge_to_container(
                self._make_user_input("c1", "hello"), _FakeChatLog()
            )

        # _WsDroppedAfterSendError semantics preserved: the request may have
        # run on the container, so no duplicate REST dispatch.
        mock_rest.assert_not_awaited()
        # The failing turn closed its own socket (not a shared one).
        ws.close.assert_awaited_once()
        assert entity._ws is None
        assert result is not None

    @pytest.mark.asyncio
    async def test_send_failure_disconnects_and_falls_back_to_rest(self):
        import time

        import aiohttp

        entity = self._make_entity()
        ws = self._make_ws(
            AsyncMock(
                return_value=MagicMock(
                    type=aiohttp.WSMsgType.TEXT, data='{"done": true}'
                )
            )
        )
        ws.send_json = AsyncMock(side_effect=aiohttp.ClientError("boom"))
        entity._ws = ws
        entity._ws_last_active = time.monotonic()

        with (
            patch.object(
                entity,
                "_process_via_rest",
                new_callable=AsyncMock,
                return_value=MagicMock(),
            ) as mock_rest,
            patch.object(
                entity, "_disconnect_ws_locked", new_callable=AsyncMock
            ) as mock_disconnect,
        ):
            await entity._async_bridge_to_container(
                self._make_user_input("c1", "hello"), _FakeChatLog()
            )

        mock_disconnect.assert_awaited_once()
        mock_rest.assert_awaited_once()


# ---------------------------------------------------------------------------
# 5.3.7 Reconnect scheduling is debounced
# ---------------------------------------------------------------------------


class TestReconnectDebounce:
    def _make_entity(self):
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "test-entry"
        entry.async_create_background_task = MagicMock(return_value=MagicMock())
        entry.async_on_unload = MagicMock()
        return HaAgentHubConversationEntity(entry, "http://example.com", "key")

    @pytest.mark.asyncio
    async def test_schedule_reconnect_sets_event_and_does_not_spawn_task(self):
        entity = self._make_entity()
        entity._reconnect_requested.clear()
        entity._schedule_reconnect()
        assert entity._reconnect_requested.is_set()
        entry = entity._entry
        entry.async_create_background_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_reconnect_loop_handles_multiple_requests_without_overlapping(self):
        entity = self._make_entity()
        entity._ws = None
        connect_calls = []

        async def fake_connect():
            connect_calls.append(1)
            entity._ws = MagicMock()
            entity._ws.closed = False
            return True

        entity._connect_ws = AsyncMock(side_effect=fake_connect)
        entity._reconnect_requested.clear()

        # async_create_background_task is mocked; run the coroutine manually.
        task = asyncio.create_task(entity._reconnect_loop())
        await asyncio.sleep(0.05)
        entity._schedule_reconnect()
        entity._schedule_reconnect()
        entity._schedule_reconnect()
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        assert len(connect_calls) == 1


# ---------------------------------------------------------------------------
# 5.3.8 Config entry source of truth for URL and API key
# ---------------------------------------------------------------------------


class TestConfigEntrySourceOfTruth:
    @pytest.fixture
    def hass(self):
        hass = MagicMock()
        hass.data = {}
        return hass

    @pytest.mark.asyncio
    async def test_setup_entry_prefers_data_over_options(self, hass):
        from homeassistant.const import CONF_API_KEY, CONF_URL

        from custom_components.ha_agenthub import async_setup_entry
        from custom_components.ha_agenthub.const import DOMAIN

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.data = {CONF_URL: "http://data.local", CONF_API_KEY: "data-key"}
        entry.options = {CONF_URL: "http://options.local", CONF_API_KEY: "options-key"}
        entry.async_on_unload = MagicMock()
        hass.config_entries.async_forward_entry_setups = AsyncMock(return_value=True)

        with patch(
            "custom_components.ha_agenthub._async_probe_container", new=AsyncMock()
        ) as probe:
            result = await async_setup_entry(hass, entry)
        assert result is True
        probe.assert_awaited_once_with(hass, "http://data.local", "data-key")
        assert entry.runtime_data.url == "http://data.local"
        assert entry.runtime_data.api_key == "data-key"
        assert DOMAIN not in hass.data

    @pytest.mark.asyncio
    async def test_migrate_entry_moves_url_and_api_key_from_options_to_data(self, hass):
        from homeassistant.const import CONF_API_KEY, CONF_URL

        from custom_components.ha_agenthub import async_migrate_entry
        from custom_components.ha_agenthub.const import CONF_NAME

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.version = 2
        entry.data = {CONF_NAME: "HA-AgentHub"}
        entry.options = {CONF_URL: "http://options.local", CONF_API_KEY: "options-key"}
        entry.unique_id = "http://options.local"

        def update_entry(entry, **kwargs):
            for key, value in kwargs.items():
                setattr(entry, key, value)

        hass.config_entries.async_update_entry = MagicMock(side_effect=update_entry)

        result = await async_migrate_entry(hass, entry)
        assert result is True
        assert entry.version == 3
        assert entry.data[CONF_URL] == "http://options.local"
        assert entry.data[CONF_API_KEY] == "options-key"
        assert entry.options == {}

    @pytest.mark.asyncio
    async def test_migrate_entry_options_override_data_and_update_identity(self, hass):
        from homeassistant.const import CONF_API_KEY, CONF_URL

        from custom_components.ha_agenthub import async_migrate_entry, async_setup_entry
        from custom_components.ha_agenthub.const import CONF_NAME

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.version = 2
        entry.title = "Old name"
        entry.unique_id = "http://old.local"
        entry.data = {
            CONF_NAME: "Old name",
            CONF_URL: "http://old.local",
            CONF_API_KEY: "old-key",
        }
        entry.options = {
            CONF_NAME: "New name",
            CONF_URL: " https://new.local/// ",
            CONF_API_KEY: "new-key",
            "ship_logs": False,
        }
        entry.async_on_unload = MagicMock()
        hass.config_entries.async_forward_entry_setups = AsyncMock(return_value=True)

        def update_entry(entry, **kwargs):
            for key, value in kwargs.items():
                setattr(entry, key, value)

        hass.config_entries.async_update_entry = MagicMock(side_effect=update_entry)

        assert await async_migrate_entry(hass, entry) is True
        assert entry.version == 3
        assert entry.data == {
            CONF_NAME: "New name",
            CONF_URL: "https://new.local",
            CONF_API_KEY: "new-key",
        }
        assert entry.options == {"ship_logs": False}
        assert entry.unique_id == "https://new.local"
        assert entry.title == "New name"

        with patch(
            "custom_components.ha_agenthub._async_probe_container", new=AsyncMock()
        ):
            assert await async_setup_entry(hass, entry) is True
        assert entry.runtime_data.url == "https://new.local"
        assert entry.runtime_data.api_key == "new-key"

    @pytest.mark.asyncio
    async def test_migrate_entry_rejects_url_identity_conflict(self, hass):
        from homeassistant.const import CONF_API_KEY, CONF_URL

        from custom_components.ha_agenthub import async_migrate_entry

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.version = 2
        entry.title = "HA-AgentHub"
        entry.unique_id = "http://old.local"
        entry.data = {CONF_URL: "http://old.local", CONF_API_KEY: "old-key"}
        entry.options = {CONF_URL: "http://taken.local/", CONF_API_KEY: "new-key"}
        other = MagicMock(entry_id="e2", unique_id="http://taken.local")
        hass.config_entries.async_entries.return_value = [other]
        hass.config_entries.async_update_entry = MagicMock()

        assert await async_migrate_entry(hass, entry) is False
        hass.config_entries.async_update_entry.assert_not_called()
        assert entry.data[CONF_URL] == "http://old.local"
        assert entry.options[CONF_URL] == "http://taken.local/"

    @pytest.mark.asyncio
    async def test_migrate_entry_v1_options_reaches_v3_and_legacy_title(self, hass):
        from homeassistant.const import CONF_API_KEY, CONF_URL

        from custom_components.ha_agenthub import async_migrate_entry
        from custom_components.ha_agenthub.const import CONF_NAME

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.version = 1
        entry.title = "Agent Assist"
        entry.unique_id = "legacy-id"
        entry.data = {CONF_URL: "http://old.local", CONF_API_KEY: "old-key"}
        entry.options = {
            CONF_URL: "http://new.local/",
            CONF_API_KEY: "new-key",
            CONF_NAME: "Migrated",
        }

        def update_entry(entry, **kwargs):
            for key, value in kwargs.items():
                setattr(entry, key, value)

        hass.config_entries.async_update_entry = MagicMock(side_effect=update_entry)

        assert await async_migrate_entry(hass, entry) is True
        assert entry.version == 3
        assert entry.data == {
            CONF_URL: "http://new.local",
            CONF_API_KEY: "new-key",
            CONF_NAME: "Migrated",
        }
        assert entry.options == {}
        assert entry.unique_id == "http://new.local"
        assert entry.title == "Migrated"

    @pytest.mark.asyncio
    async def test_migrate_entry_v3_without_legacy_values_is_unchanged(self, hass):
        from homeassistant.const import CONF_API_KEY, CONF_URL

        from custom_components.ha_agenthub import async_migrate_entry

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.version = 3
        entry.title = "HA-AgentHub"
        entry.unique_id = "http://current.local"
        entry.data = {CONF_URL: "http://current.local", CONF_API_KEY: "current-key"}
        entry.options = {"ship_logs": True}
        hass.config_entries.async_update_entry = MagicMock()

        assert await async_migrate_entry(hass, entry) is True
        hass.config_entries.async_update_entry.assert_not_called()


# ---------------------------------------------------------------------------
# 5.3.9 Options flow: ws_receive_timeout persistence and validation
# ---------------------------------------------------------------------------


class TestOptionsFlow:
    def _make_flow(self, unique_id="http://old.local"):
        from custom_components.ha_agenthub.config_flow import HaAgentHubOptionsFlow

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.data = {
            "name": "HA-AgentHub",
            "url": "http://old.local",
            "api_key": "stored-token",
        }
        entry.options = {}
        entry.unique_id = unique_id

        flow = HaAgentHubOptionsFlow(entry)
        flow.hass = MagicMock()
        flow.hass.config_entries.async_entries = MagicMock(return_value=[])
        return flow, entry

    def test_timeout_default_formatted_as_string(self):
        """The TextSelector default must be a string: stored options hold the
        timeout as float, and a numeric default makes the HA frontend submit a
        number for the untouched field, which its selector validation rejects
        with "expected str"."""
        from custom_components.ha_agenthub.config_flow import _timeout_default_str

        assert _timeout_default_str(120.0) == "120"
        assert _timeout_default_str(120) == "120"
        assert _timeout_default_str(2.5) == "2.5"
        assert _timeout_default_str("45") == "45"

    @pytest.mark.asyncio
    async def test_timeout_persisted_via_create_entry_single_write(self):
        flow, entry = self._make_flow()

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=None),
        ) as mock_validate:
            result = await flow.async_step_init(
                {"name": "", "ws_receive_timeout": "45"}
            )

        # The flow manager applies result["data"] to entry.options.
        assert result["type"] == "create_entry"
        assert result["data"] == {
            "ws_receive_timeout": 45.0,
            "ship_logs": False,
            "ship_logs_level": "DEBUG",
        }
        entry.options = result["data"]
        assert entry.options["ws_receive_timeout"] == 45.0

        # Connection settings moved to the reconfigure flow: the options flow
        # neither probes the container nor rewrites entry data when the name
        # is unchanged.
        mock_validate.assert_not_called()
        flow.hass.config_entries.async_update_entry.assert_not_called()

    @pytest.mark.asyncio
    async def test_ship_logs_options_persisted(self):
        flow, _entry = self._make_flow()

        result = await flow.async_step_init(
            {
                "name": "",
                "ws_receive_timeout": "45",
                "ship_logs": True,
                "ship_logs_level": "INFO",
            }
        )

        assert result["type"] == "create_entry"
        assert result["data"] == {
            "ws_receive_timeout": 45.0,
            "ship_logs": True,
            "ship_logs_level": "INFO",
        }

    @pytest.mark.asyncio
    async def test_ship_logs_level_out_of_list_falls_back_to_default(self):
        flow, _entry = self._make_flow()

        result = await flow.async_step_init(
            {
                "name": "",
                "ws_receive_timeout": "45",
                "ship_logs": True,
                "ship_logs_level": "TRACE",
            }
        )

        assert result["type"] == "create_entry"
        assert result["data"]["ship_logs"] is True
        assert result["data"]["ship_logs_level"] == "DEBUG"

    @pytest.mark.asyncio
    async def test_invalid_timeout_shows_form_error(self):
        flow, _entry = self._make_flow()

        result = await flow.async_step_init({"name": "", "ws_receive_timeout": "abc"})

        assert result["type"] == "form"
        assert result["errors"] == {"ws_receive_timeout": "invalid_timeout"}
        flow.hass.config_entries.async_update_entry.assert_not_called()

    @pytest.mark.asyncio
    async def test_name_change_updates_title_and_data_only(self):
        flow, _entry = self._make_flow()

        result = await flow.async_step_init(
            {
                "name": "Kitchen hub",
                "ws_receive_timeout": "30",
                # Stale clients may still post connection fields; they are
                # ignored by the options flow.
                "url": "http://elsewhere.local",
                "api_key": "other-key",
            }
        )

        assert result["type"] == "create_entry"
        flow.hass.config_entries.async_update_entry.assert_called_once()
        update_kwargs = flow.hass.config_entries.async_update_entry.call_args.kwargs
        assert update_kwargs["title"] == "Kitchen hub"
        assert update_kwargs["data"] == {
            "name": "Kitchen hub",
            "url": "http://old.local",
            "api_key": "stored-token",
        }
        assert "unique_id" not in update_kwargs


# ---------------------------------------------------------------------------
# 5.3.10 Reauth flow: reauth -> reauth_confirm with API key validation
# ---------------------------------------------------------------------------


class TestReauthFlow:
    def _make_flow(self):
        from custom_components.ha_agenthub.config_flow import HaAgentHubConfigFlow

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.data = {
            "name": "HA-AgentHub",
            "url": "http://old.local",
            "api_key": "stored-token",
        }
        entry.unique_id = "http://old.local"

        flow = HaAgentHubConfigFlow()
        flow.source = "reauth"
        flow.hass = MagicMock()
        flow._get_reauth_entry = lambda: entry
        return flow, entry

    @pytest.mark.asyncio
    async def test_reauth_shows_confirm_form(self):
        flow, _entry = self._make_flow()

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=None),
        ) as mock_validate:
            result = await flow.async_step_reauth(
                {"url": "http://old.local", "api_key": "stored-token"}
            )

        assert result["type"] == "form"
        assert result["step_id"] == "reauth_confirm"
        assert result["errors"] == {}
        mock_validate.assert_not_called()
        flow.hass.config_entries.async_update_entry.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", ["invalid_auth", "cannot_connect"])
    async def test_reauth_confirm_invalid_key_shows_error(self, error):
        flow, _entry = self._make_flow()

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=error),
        ) as mock_validate:
            result = await flow.async_step_reauth_confirm({"api_key": "wrong"})

        assert result["type"] == "form"
        assert result["step_id"] == "reauth_confirm"
        assert result["errors"] == {"base": error}
        mock_validate.assert_awaited_once_with(flow.hass, "http://old.local", "wrong")
        flow.hass.config_entries.async_update_entry.assert_not_called()
        flow.hass.config_entries.async_schedule_reload.assert_not_called()

    @pytest.mark.asyncio
    async def test_reauth_confirm_success_updates_key_and_aborts(self):
        flow, _entry = self._make_flow()

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=None),
        ) as mock_validate:
            result = await flow.async_step_reauth_confirm({"api_key": " new-key "})

        assert result == {"type": "abort", "reason": "reauth_successful"}
        mock_validate.assert_awaited_once_with(flow.hass, "http://old.local", "new-key")
        flow.hass.config_entries.async_update_entry.assert_called_once()
        update_kwargs = flow.hass.config_entries.async_update_entry.call_args.kwargs
        # Only the API key changes; URL, name and unique_id stay untouched.
        assert update_kwargs == {
            "data": {
                "name": "HA-AgentHub",
                "url": "http://old.local",
                "api_key": "new-key",
            }
        }
        flow.hass.config_entries.async_schedule_reload.assert_called_once_with("e1")


# ---------------------------------------------------------------------------
# 5.3.10b Reconfigure flow: change URL and API key
# ---------------------------------------------------------------------------


class TestReconfigureFlow:
    def _make_flow(self, other_entries=()):
        from custom_components.ha_agenthub.config_flow import HaAgentHubConfigFlow

        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.data = {
            "name": "HA-AgentHub",
            "url": "http://old.local",
            "api_key": "stored-token",
        }
        entry.unique_id = "http://old.local"

        flow = HaAgentHubConfigFlow()
        flow.source = "reconfigure"
        flow.hass = MagicMock()
        flow._get_reconfigure_entry = lambda: entry
        flow.hass.config_entries.async_entries = MagicMock(
            return_value=[entry, *other_entries]
        )
        return flow, entry

    @pytest.mark.asyncio
    async def test_reconfigure_shows_form(self):
        flow, _entry = self._make_flow()

        result = await flow.async_step_reconfigure()

        assert result["type"] == "form"
        assert result["step_id"] == "reconfigure"
        assert result["errors"] == {}

    @pytest.mark.asyncio
    async def test_reconfigure_url_change_updates_entry_and_unique_id(self):
        flow, _entry = self._make_flow()

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=None),
        ) as mock_validate:
            result = await flow.async_step_reconfigure(
                {"url": " https://new.local/ ", "api_key": ""}
            )

        assert result == {"type": "abort", "reason": "reconfigure_successful"}
        # A blank API key keeps the saved one.
        mock_validate.assert_awaited_once_with(
            flow.hass, "https://new.local", "stored-token"
        )
        update_kwargs = flow.hass.config_entries.async_update_entry.call_args.kwargs
        assert update_kwargs["unique_id"] == "https://new.local"
        assert update_kwargs["data"] == {
            "name": "HA-AgentHub",
            "url": "https://new.local",
            "api_key": "stored-token",
        }
        flow.hass.config_entries.async_schedule_reload.assert_called_once_with("e1")

    @pytest.mark.asyncio
    async def test_reconfigure_new_api_key_is_validated_and_saved(self):
        flow, _entry = self._make_flow()

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=None),
        ) as mock_validate:
            result = await flow.async_step_reconfigure(
                {"url": "http://old.local", "api_key": "rotated"}
            )

        assert result["reason"] == "reconfigure_successful"
        mock_validate.assert_awaited_once_with(flow.hass, "http://old.local", "rotated")
        update_kwargs = flow.hass.config_entries.async_update_entry.call_args.kwargs
        assert update_kwargs["data"]["api_key"] == "rotated"
        assert update_kwargs["unique_id"] == "http://old.local"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("validation", "url", "expected"),
        [
            (None, "ftp://bad", "invalid_url"),
            ("cannot_connect", "http://new.local", "cannot_connect"),
            ("invalid_auth", "http://new.local", "invalid_auth"),
        ],
    )
    async def test_reconfigure_errors_keep_entry_untouched(
        self, validation, url, expected
    ):
        flow, _entry = self._make_flow()

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=validation),
        ):
            result = await flow.async_step_reconfigure({"url": url, "api_key": "k"})

        assert result["type"] == "form"
        assert result["errors"] == {"base": expected}
        flow.hass.config_entries.async_update_entry.assert_not_called()
        flow.hass.config_entries.async_schedule_reload.assert_not_called()

    @pytest.mark.asyncio
    async def test_reconfigure_to_url_of_other_entry_shows_error(self):
        other = MagicMock()
        other.entry_id = "other-entry"
        other.unique_id = "http://taken.local"
        flow, _entry = self._make_flow(other_entries=[other])

        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=None),
        ) as mock_validate:
            result = await flow.async_step_reconfigure(
                {"url": "http://taken.local", "api_key": ""}
            )

        assert result["type"] == "form"
        assert result["errors"] == {"base": "already_configured"}
        mock_validate.assert_not_called()
        flow.hass.config_entries.async_update_entry.assert_not_called()


# ---------------------------------------------------------------------------
# 5.3.10c Update listener: no double reload after reauth/reconfigure
# ---------------------------------------------------------------------------


class TestUpdateListener:
    @pytest.mark.asyncio
    async def test_reload_skipped_while_reauth_or_reconfigure_flow_runs(self):
        from custom_components.ha_agenthub import _async_reload_entry_on_update

        hass = MagicMock()
        hass.config_entries.async_reload = AsyncMock()
        entry = MagicMock(entry_id="e1")
        entry.async_get_active_flows = MagicMock(
            return_value=iter([{"context": {"source": "reauth"}}])
        )

        await _async_reload_entry_on_update(hass, entry)

        entry.async_get_active_flows.assert_called_once_with(
            hass, {"reauth", "reconfigure"}
        )
        hass.config_entries.async_reload.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reload_runs_for_options_changes(self):
        from custom_components.ha_agenthub import _async_reload_entry_on_update

        hass = MagicMock()
        hass.config_entries.async_reload = AsyncMock()
        entry = MagicMock(entry_id="e1")
        entry.async_get_active_flows = MagicMock(return_value=iter([]))

        await _async_reload_entry_on_update(hass, entry)

        hass.config_entries.async_reload.assert_awaited_once_with("e1")


# ---------------------------------------------------------------------------
# 5.3.11 Automatic reauth trigger on 401/403 REST and WS responses
# ---------------------------------------------------------------------------


class TestReauthTriggerOnAuthFailure:
    def _make_entity(self):
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "test-entry"
        entry.options = {}
        entry.async_create_background_task = MagicMock(return_value=MagicMock())
        entry.async_on_unload = MagicMock()
        entry.async_start_reauth = MagicMock()
        from custom_components.ha_agenthub import AgentHubRuntimeData

        entry.runtime_data = AgentHubRuntimeData(
            url="http://example.com", api_key="key"
        )
        entity = HaAgentHubConversationEntity(entry, "http://example.com", "key")
        entity.hass = MagicMock()
        return entity

    class _FakeResponse:
        def __init__(self, status, payload=None, headers=None):
            self.status = status
            self._payload = payload or {}
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return self._payload

    class _FakeSession:
        closed = False

        def __init__(self, response):
            self._response = response

        def post(self, *args, **kwargs):
            return self._response

    def _make_user_input(self):
        user_input = MagicMock()
        user_input.text = "hello"
        user_input.conversation_id = "c1"
        user_input.language = "en"
        user_input.device_id = None
        return user_input

    @pytest.mark.asyncio
    async def test_reauth_started_once_per_failure_episode(self):
        entity = self._make_entity()
        user_input = self._make_user_input()

        entity._session = self._FakeSession(self._FakeResponse(401))
        await entity._process_via_rest(user_input, _FakeChatLog())
        await entity._process_via_rest(user_input, _FakeChatLog())
        entity._entry.async_start_reauth.assert_called_once_with(entity.hass)

        # A successful response resets the episode guard.
        entity._session = self._FakeSession(
            self._FakeResponse(200, {"speech": "ok", "conversation_id": "c1"})
        )
        await entity._process_via_rest(user_input, _FakeChatLog())

        entity._session = self._FakeSession(self._FakeResponse(403))
        await entity._process_via_rest(user_input, _FakeChatLog())
        assert entity._entry.async_start_reauth.call_count == 2

    @pytest.mark.asyncio
    async def test_no_reauth_on_server_error(self):
        entity = self._make_entity()
        user_input = self._make_user_input()

        entity._session = self._FakeSession(self._FakeResponse(503))
        await entity._process_via_rest(user_input, _FakeChatLog())
        entity._entry.async_start_reauth.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403])
    async def test_ws_handshake_auth_failure_starts_reauth_once(self, status):
        import aiohttp

        class _HandshakeError(aiohttp.ClientError):
            def __init__(self, status):
                super().__init__(f"HTTP {status}")
                self.status = status

        entity = self._make_entity()
        session = MagicMock()
        session.ws_connect = AsyncMock(side_effect=_HandshakeError(status))
        entity._session = session

        assert await entity._connect_ws() is False
        assert await entity._connect_ws() is False

        entity._entry.async_start_reauth.assert_called_once_with(entity.hass)
        assert entity._entry.runtime_data.connection_status == "auth_failed"

    @pytest.mark.asyncio
    async def test_ws_connection_error_does_not_start_reauth(self):
        import aiohttp

        entity = self._make_entity()
        session = MagicMock()
        session.ws_connect = AsyncMock(side_effect=aiohttp.ClientError("refused"))
        entity._session = session

        assert await entity._connect_ws() is False
        entity._entry.async_start_reauth.assert_not_called()

    @pytest.mark.asyncio
    async def test_ws_connect_success_ends_the_episode(self):
        entity = self._make_entity()
        entity._entry.runtime_data.reauth_requested = True
        entity._entry.runtime_data.connection_status = "auth_failed"
        ws = MagicMock()
        ws.closed = False
        session = MagicMock()
        session.ws_connect = AsyncMock(return_value=ws)
        entity._session = session

        assert await entity._connect_ws() is True
        assert entity._entry.runtime_data.reauth_requested is False
        assert entity._entry.runtime_data.connection_status == "ok"


# ---------------------------------------------------------------------------
# 5.3.12 Setup entry errors: missing URL, container probe
# ---------------------------------------------------------------------------


class TestSetupEntryErrors:
    @pytest.mark.asyncio
    async def test_missing_url_raises_config_entry_error(self):
        from homeassistant.exceptions import ConfigEntryError

        from custom_components.ha_agenthub import async_setup_entry

        hass = MagicMock()
        hass.data = {}
        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.data = {}
        entry.options = {}
        entry.async_on_unload = MagicMock()
        entry.add_update_listener = MagicMock()

        with pytest.raises(ConfigEntryError):
            await async_setup_entry(hass, entry)


class TestSetupProbe:
    """async_setup_entry probes GET /api/health once before loading platforms."""

    def _make(self):
        hass = MagicMock()
        hass.data = {}
        hass.config_entries.async_forward_entry_setups = AsyncMock(return_value=True)
        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.data = {"url": "http://container.local", "api_key": "key"}
        entry.options = {}
        entry.async_on_unload = MagicMock()
        entry.add_update_listener = MagicMock()
        del entry.runtime_data
        return hass, entry

    @pytest.mark.asyncio
    async def test_success_sets_runtime_data_and_forwards_platforms(self):
        from custom_components.ha_agenthub import (
            PLATFORMS,
            AgentHubRuntimeData,
            async_setup_entry,
        )

        hass, entry = self._make()
        with patch(
            "custom_components.ha_agenthub.async_get_json",
            new=AsyncMock(return_value={"status": "ok"}),
        ) as get_json:
            assert await async_setup_entry(hass, entry) is True

        get_json.assert_awaited_once_with(
            hass, "http://container.local", "key", "/api/health", timeout=10.0
        )
        assert isinstance(entry.runtime_data, AgentHubRuntimeData)
        assert entry.runtime_data.url == "http://container.local"
        assert entry.runtime_data.api_key == "key"
        assert entry.runtime_data.connection_status == "ok"
        entry.add_update_listener.assert_called_once()
        hass.config_entries.async_forward_entry_setups.assert_awaited_once_with(
            entry, PLATFORMS
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403])
    async def test_rejected_key_raises_config_entry_auth_failed(self, status):
        from homeassistant.exceptions import ConfigEntryAuthFailed

        from custom_components.ha_agenthub import async_setup_entry
        from custom_components.ha_agenthub.client import AgentHubAuthError

        hass, entry = self._make()
        with (
            patch(
                "custom_components.ha_agenthub.async_get_json",
                new=AsyncMock(side_effect=AgentHubAuthError(status)),
            ),
            pytest.raises(ConfigEntryAuthFailed),
        ):
            await async_setup_entry(hass, entry)

        assert not hasattr(entry, "runtime_data")
        entry.add_update_listener.assert_not_called()
        hass.config_entries.async_forward_entry_setups.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            "connection",
            "server_error",
            "unhealthy",
        ],
    )
    async def test_unreachable_or_unhealthy_raises_config_entry_not_ready(self, error):
        from homeassistant.exceptions import ConfigEntryNotReady

        from custom_components.ha_agenthub import async_setup_entry
        from custom_components.ha_agenthub.client import (
            AgentHubConnectionError,
            AgentHubResponseError,
        )

        side_effects = {
            "connection": AsyncMock(
                side_effect=AgentHubConnectionError("timed out after 10s")
            ),
            "server_error": AsyncMock(
                side_effect=AgentHubResponseError(503, "starting")
            ),
            "unhealthy": AsyncMock(return_value={"status": "degraded"}),
        }
        hass, entry = self._make()
        with (
            patch(
                "custom_components.ha_agenthub.async_get_json",
                new=side_effects[error],
            ),
            pytest.raises(ConfigEntryNotReady),
        ):
            await async_setup_entry(hass, entry)

        assert not hasattr(entry, "runtime_data")
        hass.config_entries.async_forward_entry_setups.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_probe_maps_transport_errors_via_shared_session(self):
        """End-to-end through client.py: a transport error becomes NotReady."""
        import aiohttp
        from homeassistant.exceptions import ConfigEntryNotReady

        from custom_components.ha_agenthub import async_setup_entry, client

        class _FailingGet:
            async def __aenter__(self):
                raise aiohttp.ClientError("refused")

            async def __aexit__(self, *exc_info):
                return False

        session = MagicMock()
        session.get = MagicMock(return_value=_FailingGet())
        hass, entry = self._make()
        with (
            patch.object(client, "async_get_clientsession", return_value=session),
            pytest.raises(ConfigEntryNotReady),
        ):
            await async_setup_entry(hass, entry)

        session.get.assert_called_once()
        assert session.get.call_args.args[0] == "http://container.local/api/health"
        assert session.get.call_args.kwargs["headers"] == {
            "Authorization": "Bearer key"
        }


# ---------------------------------------------------------------------------
# 5.3.12b Diagnostics
# ---------------------------------------------------------------------------


class TestDiagnostics:
    @pytest.mark.asyncio
    async def test_diagnostics_redact_api_key_and_url_credentials(self):
        from custom_components.ha_agenthub import AgentHubRuntimeData, diagnostics

        hass = MagicMock()
        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.version = 3
        entry.state = MagicMock(value="loaded")
        entry.data = {
            "name": "HA-AgentHub",
            "url": "https://user:pass@container.local:8443",
            "api_key": "super-secret",
        }
        entry.options = {"ship_logs": False, "ws_receive_timeout": 120.0}
        entry.runtime_data = AgentHubRuntimeData(
            url="https://user:pass@container.local:8443", api_key="super-secret"
        )
        integration = MagicMock(version="3.7.0")
        registry_entry = MagicMock(
            entity_id="conversation.ha_agenthub",
            domain="conversation",
            disabled_by=None,
        )

        with (
            patch.object(
                diagnostics,
                "async_get_integration",
                new=AsyncMock(return_value=integration),
            ),
            patch.object(
                diagnostics.er,
                "async_entries_for_config_entry",
                return_value=[registry_entry],
            ),
        ):
            result = await diagnostics.async_get_config_entry_diagnostics(hass, entry)

        dumped = repr(result)
        assert "super-secret" not in dumped
        assert "user:pass" not in dumped
        assert result["entry"]["data"]["api_key"] == "**REDACTED**"
        assert result["entry"]["data"]["url"] == "**REDACTED**"
        assert result["entry"]["data"]["name"] == "HA-AgentHub"
        assert result["entry"]["options"] == {
            "ship_logs": False,
            "ws_receive_timeout": 120.0,
        }
        assert result["entry"]["state"] == "loaded"
        assert result["integration_version"] == "3.7.0"
        assert result["container"] == {
            "scheme": "https",
            "host": "container.local",
            "port": 8443,
        }
        assert result["runtime"]["loaded"] is True
        assert result["runtime"]["connection_status"] == "ok"
        assert result["runtime"]["log_shipping"] == {"enabled": False}
        assert result["platforms"] == ["ai_task", "conversation", "stt"]
        assert result["entities"] == [
            {
                "entity_id": "conversation.ha_agenthub",
                "platform_domain": "conversation",
                "disabled": False,
            }
        ]

    @pytest.mark.asyncio
    async def test_diagnostics_for_entry_that_failed_setup(self):
        from custom_components.ha_agenthub import diagnostics

        hass = MagicMock()
        entry = MagicMock()
        entry.entry_id = "e1"
        entry.title = "HA-AgentHub"
        entry.version = 3
        entry.state = MagicMock(value="setup_error")
        entry.data = {"url": "http://container.local", "api_key": "super-secret"}
        entry.options = {}
        del entry.runtime_data

        with patch.object(
            diagnostics,
            "async_get_integration",
            new=AsyncMock(return_value=MagicMock(version=None)),
        ):
            result = await diagnostics.async_get_config_entry_diagnostics(hass, entry)

        assert "super-secret" not in repr(result)
        assert result["runtime"] == {"loaded": False}
        assert result["container"]["host"] == "container.local"
        assert result["integration_version"] is None


# ---------------------------------------------------------------------------
# 5.3.13 user_id forwarding to the container (M-5)
# ---------------------------------------------------------------------------


class TestUserIdForwarding:
    """_resolve_origin_context forwards user_id; WS and REST payloads carry it."""

    def _make_entity(self):
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "test-entry"
        entry.options = {}
        entry.async_create_background_task = MagicMock(return_value=MagicMock())
        entry.async_on_unload = MagicMock()
        return HaAgentHubConversationEntity(entry, "http://example.com", "key")

    def _make_user_input(self, context=None):
        user_input = MagicMock()
        user_input.text = "hello"
        user_input.conversation_id = "c1"
        user_input.language = "en"
        user_input.device_id = None
        user_input.context = context
        return user_input

    class _FakeResponse:
        def __init__(self, status, payload=None, headers=None):
            self.status = status
            self._payload = payload or {}
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return self._payload

    class _FakeSession:
        closed = False

        def __init__(self, response):
            self._response = response
            self.posted_payload = None

        def post(self, *args, **kwargs):
            self.posted_payload = kwargs.get("json")
            return self._response

    async def _run_ws(self, entity, user_input):
        # The send phase detaches the socket from ``entity._ws`` (the turn
        # owns it exclusively during the unlocked read), so keep a local
        # reference to inspect the payload afterwards.
        ws = MagicMock()
        ws.send_json = AsyncMock()
        ws.receive = AsyncMock(
            return_value=MagicMock(type=1, data='{"done": true, "token": "hi"}')
        )
        entity._ws = ws
        with patch(
            "custom_components.ha_agenthub.conversation.aiohttp.WSMsgType",
            type("WSMsgType", (), {"TEXT": 1}),
        ):
            chat_log = _FakeChatLog()
            turn_ws = await entity._ws_send_locked(user_input)
            await entity._process_via_ws_read(user_input, chat_log, turn_ws)
        return ws.send_json.call_args.args[0]

    def test_origin_context_includes_user_id(self):
        entity = self._make_entity()
        context = MagicMock()
        context.user_id = "user-123"
        extra = entity._resolve_origin_context(self._make_user_input(context))
        assert extra["user_id"] == "user-123"

    def test_origin_context_omits_user_id_without_context(self):
        entity = self._make_entity()
        extra = entity._resolve_origin_context(self._make_user_input(None))
        assert "user_id" not in extra

    def test_origin_context_omits_falsy_user_id(self):
        entity = self._make_entity()
        context = MagicMock()
        context.user_id = None
        extra = entity._resolve_origin_context(self._make_user_input(context))
        assert "user_id" not in extra

    @pytest.mark.asyncio
    async def test_ws_payload_includes_user_id(self):
        entity = self._make_entity()
        context = MagicMock()
        context.user_id = "user-123"
        payload = await self._run_ws(entity, self._make_user_input(context))
        assert payload["user_id"] == "user-123"

    @pytest.mark.asyncio
    async def test_ws_payload_omits_user_id_without_context(self):
        entity = self._make_entity()
        payload = await self._run_ws(entity, self._make_user_input(None))
        assert "user_id" not in payload

    @pytest.mark.asyncio
    async def test_rest_payload_includes_user_id(self):
        entity = self._make_entity()
        session = self._FakeSession(
            self._FakeResponse(200, {"speech": "ok", "conversation_id": "c1"})
        )
        entity._session = session
        context = MagicMock()
        context.user_id = "user-123"
        await entity._process_via_rest(self._make_user_input(context), _FakeChatLog())
        assert session.posted_payload["user_id"] == "user-123"

    @pytest.mark.asyncio
    async def test_rest_payload_omits_user_id_without_context(self):
        entity = self._make_entity()
        session = self._FakeSession(
            self._FakeResponse(200, {"speech": "ok", "conversation_id": "c1"})
        )
        entity._session = session
        await entity._process_via_rest(self._make_user_input(None), _FakeChatLog())
        assert "user_id" not in session.posted_payload


# ---------------------------------------------------------------------------
# P3: shared aiohttp session reuse across WS reconnects
# ---------------------------------------------------------------------------


class TestWsSessionReuse:
    """The entity uses HA's shared ``aiohttp.ClientSession`` and never closes
    it; only the WebSocket is closed on disconnect."""

    def _make_entity(self):
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "test-entry"
        entry.options = {}
        entry.async_create_background_task = MagicMock(return_value=MagicMock())
        entry.async_on_unload = MagicMock()
        return HaAgentHubConversationEntity(entry, "http://example.com", "key")

    @pytest.mark.asyncio
    async def test_disconnect_closes_ws_but_keeps_session(self):
        entity = self._make_entity()
        session = MagicMock()
        session.closed = False
        session.close = AsyncMock()
        entity._session = session
        ws = MagicMock()
        ws.closed = False
        ws.close = AsyncMock()
        entity._ws = ws

        await entity._disconnect_ws()

        ws.close.assert_awaited_once()
        session.close.assert_not_awaited()
        assert entity._ws is None
        assert entity._session is session

    @pytest.mark.asyncio
    async def test_connect_reuses_existing_session(self):
        entity = self._make_entity()
        session = MagicMock()
        session.closed = False
        ws = MagicMock()
        ws.closed = False
        session.ws_connect = AsyncMock(return_value=ws)
        entity._session = session

        with patch(
            "custom_components.ha_agenthub.conversation.aiohttp.ClientSession"
        ) as session_cls:
            connected = await entity._connect_ws()

        assert connected is True
        session_cls.assert_not_called()
        session.ws_connect.assert_awaited_once()
        assert entity._ws is ws

    @pytest.mark.asyncio
    async def test_failed_connect_keeps_session_for_retry(self):
        import aiohttp

        entity = self._make_entity()
        session = MagicMock()
        session.closed = False
        session.close = AsyncMock()
        session.ws_connect = AsyncMock(side_effect=aiohttp.ClientError("boom"))
        entity._session = session

        connected = await entity._connect_ws()

        assert connected is False
        assert entity._ws is None
        session.close.assert_not_awaited()
        assert entity._session is session

    @pytest.mark.asyncio
    async def test_entity_removal_does_not_close_shared_session(self, monkeypatch):
        import custom_components.ha_agenthub.conversation as conv_mod

        entity = self._make_entity()
        monkeypatch.setattr(
            conv_mod.conversation.ConversationEntity,
            "async_will_remove_from_hass",
            AsyncMock(),
            raising=False,
        )
        session = MagicMock()
        session.closed = False
        session.close = AsyncMock()
        entity._session = session

        await entity.async_will_remove_from_hass()

        session.close.assert_not_awaited()
        assert entity._session is None

    @pytest.mark.asyncio
    async def test_ws_and_rest_use_ha_shared_session(self):
        """No private ClientSession is ever constructed (WS connect + REST)."""
        import custom_components.ha_agenthub.conversation as conv_mod

        entity = self._make_entity()
        entity.hass = MagicMock()
        ws = MagicMock()
        ws.closed = False
        shared = MagicMock()
        shared.closed = False
        shared.ws_connect = AsyncMock(return_value=ws)
        response = MagicMock()
        response.status = 200
        response.headers = {}
        response.json = AsyncMock(return_value={"speech": "ok"})
        post_ctx = MagicMock()
        post_ctx.__aenter__ = AsyncMock(return_value=response)
        post_ctx.__aexit__ = AsyncMock(return_value=False)
        shared.post = MagicMock(return_value=post_ctx)
        user_input = MagicMock()
        user_input.text = "hello"
        user_input.conversation_id = "c1"
        user_input.language = "en"
        user_input.device_id = None
        user_input.context = None

        with (
            patch.object(
                conv_mod.aiohttp,
                "ClientSession",
                side_effect=AssertionError("private ClientSession constructed"),
            ) as session_cls,
            patch.object(
                conv_mod, "async_get_clientsession", return_value=shared
            ) as get_shared,
        ):
            assert await entity._connect_ws() is True
            await entity._process_via_rest(user_input, _FakeChatLog())

        session_cls.assert_not_called()
        get_shared.assert_called_once_with(entity.hass)
        shared.ws_connect.assert_awaited_once()
        shared.post.assert_called_once()
        assert entity._session is shared


# ---------------------------------------------------------------------------
# Streaming-path shared helpers
# ---------------------------------------------------------------------------


class _WsStreamTestBase:
    """Shared helpers for the WS streaming / REST fallback tests."""

    class _FakeResponse:
        def __init__(self, status, payload=None, headers=None):
            self.status = status
            self._payload = payload or {}
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return self._payload

    class _FakeSession:
        closed = False

        def __init__(self, response):
            self._response = response
            self.posted_payload = None

        def post(self, *args, **kwargs):
            self.posted_payload = kwargs.get("json")
            return self._response

    def _make_entity(self):
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "test-entry"
        entry.options = {}
        entry.async_create_background_task = MagicMock(return_value=MagicMock())
        entry.async_on_unload = MagicMock()
        entity = HaAgentHubConversationEntity(entry, "http://example.com", "key")
        entity.hass = MagicMock()
        entity.hass.services.async_call = AsyncMock()
        return entity

    def _make_ws(self, receive):
        ws = MagicMock()
        ws.closed = False
        ws.send_json = AsyncMock()
        ws.close = AsyncMock()
        ws.receive = receive
        return ws

    def _make_user_input(self, cid: str = "c1", device_id: str | None = "dev-1"):
        user_input = MagicMock()
        user_input.conversation_id = cid
        user_input.text = "hello"
        user_input.language = "en"
        user_input.device_id = device_id
        return user_input

    def _text_frame(self, payload: dict):
        import json

        import aiohttp

        return MagicMock(type=aiohttp.WSMsgType.TEXT, data=json.dumps(payload))


# ---------------------------------------------------------------------------
# FOLLOW_UP_QUESTION: in-turn continue_conversation on every response path
# ---------------------------------------------------------------------------


class TestSameTurnContinueConversation(_WsStreamTestBase):
    """A done frame carrying the speech returns continue_conversation in the
    same turn, so HA keeps the chat session and the satellite re-listens
    natively -- on the WS token path, the WS mediated path, and REST."""

    @pytest.mark.asyncio
    async def test_single_burst_done_returns_continue_conversation(self):
        entity = self._make_entity()
        done = self._text_frame(
            {
                "done": True,
                "token": "Welches Licht meintest du?",
                "voice_followup": True,
                "sanitized": True,
            }
        )
        ws = self._make_ws(AsyncMock(return_value=done))
        chat_log = _FakeChatLog()

        result = await entity._process_via_ws_read(
            self._make_user_input(), chat_log, ws
        )

        assert result is not None
        assert result.continue_conversation is True

    @pytest.mark.asyncio
    async def test_direct_done_mediated_returns_continue_conversation(self):
        entity = self._make_entity()
        done = self._text_frame(
            {
                "done": True,
                "mediated_speech": "Welches Licht meintest du?",
                "voice_followup": True,
                "sanitized": True,
            }
        )
        ws = self._make_ws(AsyncMock(return_value=done))
        chat_log = _FakeChatLog()

        result = await entity._process_via_ws_read(
            self._make_user_input(), chat_log, ws
        )

        assert result is not None
        assert result.continue_conversation is True

    @pytest.mark.asyncio
    async def test_rest_response_returns_continue_conversation(self):
        entity = self._make_entity()
        session = self._FakeSession(
            self._FakeResponse(
                200,
                {
                    "speech": "Welches Licht meintest du?",
                    "conversation_id": "c1",
                    "voice_followup": True,
                },
            )
        )
        entity._session = session

        result = await entity._process_via_rest(self._make_user_input(), _FakeChatLog())

        assert result.continue_conversation is True

    @pytest.mark.asyncio
    async def test_ws_done_frame_container_conversation_id_not_forwarded(self):
        """A divergent container conversation_id on the done frame must not
        leak into the result -- HA owns chat sessions and silently regenerates
        unknown-but-valid ULIDs, which breaks session continuity."""
        entity = self._make_entity()
        done = self._text_frame(
            {
                "done": True,
                "mediated_speech": "Das Licht ist an.",
                "conversation_id": "container-ulid-x",
                "sanitized": True,
            }
        )
        ws = self._make_ws(AsyncMock(return_value=done))

        result = await entity._process_via_ws_read(
            self._make_user_input(), _FakeChatLog(), ws
        )

        assert result.conversation_id == "c1"

    @pytest.mark.asyncio
    async def test_ws_done_frame_container_conversation_id_ignored_when_input_none(
        self,
    ):
        """With no HA-side id the result must carry None (HA assigns one
        itself) -- never the container's correlation id."""
        entity = self._make_entity()
        done = self._text_frame(
            {
                "done": True,
                "mediated_speech": "Das Licht ist an.",
                "conversation_id": "container-ulid-x",
                "sanitized": True,
            }
        )
        ws = self._make_ws(AsyncMock(return_value=done))

        result = await entity._process_via_ws_read(
            self._make_user_input(cid=None), _FakeChatLog(), ws
        )

        assert result.conversation_id is None


# ---------------------------------------------------------------------------
# Chat-log delta streaming (filler preamble + token stream + in-turn result)
# ---------------------------------------------------------------------------


class TestDeltaStreaming(_WsStreamTestBase):
    """The WS read streams frames into the chat log as content deltas:
    filler frames become the in-stream preamble, tokens concatenate, the
    done frame terminates the stream, and every path returns in-turn."""

    @pytest.mark.asyncio
    async def test_same_request_on_two_satellites_keeps_streams_independent(self):
        entity = self._make_entity()
        entity.hass.async_create_task = asyncio.create_task
        entity._process_via_rest = AsyncMock()
        kitchen = self._make_user_input(device_id="kitchen")
        office = self._make_user_input(device_id="office")
        kitchen.text = office.text = "Turn on the light."
        kitchen_log = _SessionChatLog("c1")
        office_log = _SessionChatLog("c1")
        waiting = asyncio.Event()
        release = asyncio.Event()

        async def receive_kitchen_frame():
            if slow_ws.receive.await_count == 1:
                return self._text_frame({"token": "Which "})
            waiting.set()
            await release.wait()
            return self._text_frame(
                {"token": "kitchen light?", "voice_followup": True, "done": True}
            )

        slow_ws = self._make_ws(AsyncMock(side_effect=receive_kitchen_frame))
        done = self._text_frame({"token": "Office on.", "done": True})
        fast_ws = self._make_ws(AsyncMock(return_value=done))
        entity._session = MagicMock(closed=False)
        entity._session.ws_connect = AsyncMock(side_effect=[slow_ws, fast_ws])

        slow = asyncio.create_task(entity._async_handle_message(kitchen, kitchen_log))
        try:
            await asyncio.wait_for(waiting.wait(), 2)
            fast_result = await asyncio.wait_for(
                entity._async_handle_message(office, office_log), 2
            )
            assert not slow.done()
            assert kitchen_log.deltas == [{"role": "assistant"}, {"content": "Which "}]
        finally:
            release.set()
            slow_result = await asyncio.wait_for(slow, 2)

        for ws, device, log, result, text in (
            (slow_ws, "kitchen", kitchen_log, slow_result, "Which kitchen light?"),
            (fast_ws, "office", office_log, fast_result, "Office on."),
        ):
            ws.send_json.assert_awaited_once()
            payload = ws.send_json.call_args.args[0]
            assert payload["device_id"] == device
            assert payload["conversation_id"] == result.conversation_id == "c1"
            assert "".join(delta.get("content", "") for delta in log.deltas) == text
            assert not log.added_content
            result.response.async_set_speech.assert_called_once_with(text)
        assert slow_result.continue_conversation is True
        assert fast_result.continue_conversation is False
        entity._process_via_rest.assert_not_awaited()
        assert not entity._inflight_bridge
        assert not entity._bridge_tasks

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "busy_lock", [True, False], ids=["send-lock", "spare-close"]
    )
    async def test_done_returns_before_socket_cleanup(self, busy_lock):
        import asyncio

        entity = self._make_entity()
        shared = self._make_ws(AsyncMock())
        done = self._text_frame({"done": True, "token": "Ready."})
        ws = self._make_ws(AsyncMock(return_value=done))
        closing = asyncio.Event()
        release = asyncio.Event()
        closed = asyncio.Event()

        async def close():
            closing.set()
            await release.wait()
            closed.set()

        ws.close.side_effect = close
        if busy_lock:
            await entity._ws_lock.acquire()
        else:
            entity._ws = shared
        reply = asyncio.create_task(
            entity._process_via_ws_read(self._make_user_input(), _FakeChatLog(), ws)
        )
        try:
            result = await asyncio.wait_for(asyncio.shield(reply), 1)
            assert result.response.async_set_speech.call_args.args[0] == "Ready."
            if busy_lock:
                assert entity._ws is None
            else:
                await asyncio.wait_for(closing.wait(), 1)
            assert not closed.is_set()
        finally:
            if busy_lock:
                entity._ws = shared
                entity._ws_lock.release()
            release.set()
            await reply
        await asyncio.wait_for(closed.wait(), 1)
        ws.close.assert_awaited_once()
        ws.receive.assert_awaited_once()
        assert entity._ws is shared
        shared.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unload_drains_spare_socket_and_observes_close_error(self, caplog):
        import asyncio

        entity = self._make_entity()
        shared = self._make_ws(AsyncMock())
        entity._ws = shared
        ws = self._make_ws(AsyncMock())
        release = asyncio.Event()

        async def close():
            await release.wait()
            raise RuntimeError("Unexpected close failure")

        ws.close.side_effect = close
        entity._reuse_shared_ws(ws)
        # The HA stub has no base entity removal hook.
        with patch(
            "custom_components.ha_agenthub.conversation.super",
            create=True,
            return_value=AsyncMock(),
        ):
            removal = asyncio.create_task(entity.async_will_remove_from_hass())
            try:
                await asyncio.sleep(0)
                assert entity._bridge_shutdown
                assert not removal.done()
            finally:
                release.set()
                await asyncio.wait_for(removal, 1)
        ws.close.assert_awaited_once()
        shared.close.assert_awaited_once()
        assert not entity._ws_close_tasks
        assert "Failed to close spare turn socket" in caplog.text

    @pytest.mark.asyncio
    async def test_filler_frame_becomes_in_stream_preamble(self):
        entity = self._make_entity()
        frames = [
            self._text_frame({"filler_push": "**Einen Moment.**", "done": False}),
            self._text_frame(
                {
                    "done": True,
                    "mediated_speech": "Welches Licht meintest du?",
                    "voice_followup": True,
                    "sanitized": True,
                }
            ),
        ]
        ws = self._make_ws(AsyncMock(side_effect=frames))
        chat_log = _FakeChatLog()

        result = await entity._process_via_ws_read(
            self._make_user_input(), chat_log, ws
        )

        # The filler (markdown-stripped) opens the assistant message, padded
        # past HA's 60-char streaming threshold so TTS speaks it right away.
        filler_delta = chat_log.deltas[0]
        assert filler_delta["role"] == "assistant"
        assert filler_delta["content"].rstrip() == "Einen Moment."
        assert len(filler_delta["content"]) > 60
        assert chat_log.deltas[1] == {"content": "Welches Licht meintest du?"}
        # Result speech = filler preamble + answer, matching the chat log.
        speech = result.response.async_set_speech.call_args.args[0]
        assert speech == "Einen Moment. Welches Licht meintest du?"
        assert result.continue_conversation is True
        # Clean done: the socket is offered back as the shared connection.
        assert entity._ws is ws
        ws.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_multi_token_stream_forwards_deltas_verbatim(self):
        entity = self._make_entity()
        frames = [
            self._text_frame({"token": "Das "}),
            self._text_frame({"token": "Wohnzimmerlicht "}),
            self._text_frame({"token": "ist an."}),
            self._text_frame({"done": True, "voice_followup": True, "sanitized": True}),
        ]
        ws = self._make_ws(AsyncMock(side_effect=frames))
        chat_log = _FakeChatLog()

        result = await entity._process_via_ws_read(
            self._make_user_input(), chat_log, ws
        )

        assert chat_log.deltas == [
            {"role": "assistant"},
            {"content": "Das "},
            {"content": "Wohnzimmerlicht "},
            {"content": "ist an."},
        ]
        speech = result.response.async_set_speech.call_args.args[0]
        assert speech == "Das Wohnzimmerlicht ist an."
        assert result.continue_conversation is True
        assert result.conversation_id == "c1"
        assert entity._ws is ws

    @pytest.mark.asyncio
    async def test_single_burst_done_with_token_streams_content(self):
        """Regression for the single-burst shape: a done frame carrying the
        whole speech as one token burst streams the content and returns the
        in-turn continue_conversation flag."""
        entity = self._make_entity()
        done = self._text_frame(
            {
                "done": True,
                "token": "Welches Licht meintest du?",
                "voice_followup": True,
                "sanitized": True,
            }
        )
        ws = self._make_ws(AsyncMock(return_value=done))
        chat_log = _FakeChatLog()

        result = await entity._process_via_ws_read(
            self._make_user_input(), chat_log, ws
        )

        assert chat_log.deltas == [
            {"role": "assistant"},
            {"content": "Welches Licht meintest du?"},
        ]
        assert result.continue_conversation is True

    @pytest.mark.asyncio
    async def test_done_mediated_without_tokens_is_final_delta(self):
        entity = self._make_entity()
        done = self._text_frame(
            {"done": True, "mediated_speech": "Alles erledigt.", "sanitized": True}
        )
        ws = self._make_ws(AsyncMock(return_value=done))
        chat_log = _FakeChatLog()

        result = await entity._process_via_ws_read(
            self._make_user_input(), chat_log, ws
        )

        assert chat_log.deltas == [
            {"role": "assistant"},
            {"content": "Alles erledigt."},
        ]
        speech = result.response.async_set_speech.call_args.args[0]
        assert speech == "Alles erledigt."
        assert result.continue_conversation is False

    @pytest.mark.asyncio
    async def test_error_done_with_empty_speech_yields_canned_error(self):
        entity = self._make_entity()
        done = self._text_frame({"done": True, "error": "boom", "sanitized": True})
        ws = self._make_ws(AsyncMock(return_value=done))
        chat_log = _FakeChatLog()

        result = await entity._process_via_ws_read(
            self._make_user_input(), chat_log, ws
        )

        # The raw container error is logged, never spoken.
        canned = "The assistant could not complete that request."
        assert chat_log.deltas == [
            {"role": "assistant"},
            {"content": canned},
        ]
        speech = result.response.async_set_speech.call_args.args[0]
        assert speech == canned
        assert "boom" not in speech

    @pytest.mark.asyncio
    async def test_ws_closed_mid_stream_returns_canned_drop_message(self):
        import time

        entity = self._make_entity()
        # A status frame proves the container received the turn; the close
        # that follows is a mid-stream drop (no REST retry).
        status = MagicMock(
            type=1, data='{"token": "", "done": false, "status": "routing"}'
        )
        ws = self._make_ws(AsyncMock(side_effect=[status, MagicMock(type=2)]))  # CLOSED
        entity._ws = ws
        entity._ws_last_active = time.monotonic()
        chat_log = _FakeChatLog()
        ws_msg_types = type("WSMsgType", (), {"TEXT": 1, "CLOSED": 2, "ERROR": 3})

        with (
            patch(
                "custom_components.ha_agenthub.conversation.aiohttp.WSMsgType",
                ws_msg_types,
            ),
            patch.object(entity, "_process_via_rest", new_callable=AsyncMock) as rest,
        ):
            result = await entity._async_bridge_to_container(
                self._make_user_input(), chat_log
            )

        rest.assert_not_awaited()

        speech = result.response.async_set_speech.call_args.args[0]
        assert "connection dropped" in speech
        # The aborted delta stream added nothing; the canned message was
        # added explicitly so display and speech stay consistent.
        assert chat_log.deltas == []
        assert [c.content for c in chat_log.added_content] == [
            (
                "The connection dropped before the reply finished. "
                "If the action may have run, check your devices."
            )
        ]
        # The failed turn closed its own socket instead of reusing it.
        ws.close.assert_awaited_once()
        assert entity._ws is None

    @pytest.mark.asyncio
    async def test_rest_turn_adds_speech_to_chat_log(self):
        entity = self._make_entity()
        session = self._FakeSession(
            self._FakeResponse(
                200,
                {
                    "speech": "Das Licht ist an.",
                    "conversation_id": "c1",
                    "sanitized": True,
                },
            )
        )
        entity._session = session
        chat_log = _FakeChatLog()

        result = await entity._process_via_rest(self._make_user_input(), chat_log)

        assert [c.content for c in chat_log.added_content] == ["Das Licht ist an."]
        speech = result.response.async_set_speech.call_args.args[0]
        assert speech == "Das Licht ist an."

    @pytest.mark.asyncio
    async def test_rest_container_conversation_id_not_forwarded(self):
        """A divergent container conversation_id in the REST response must not
        override the HA-side id -- HA owns chat sessions and silently
        regenerates unknown-but-valid ULIDs."""
        entity = self._make_entity()
        session = self._FakeSession(
            self._FakeResponse(
                200,
                {
                    "speech": "Das Licht ist an.",
                    "conversation_id": "container-ulid-x",
                    "sanitized": True,
                },
            )
        )
        entity._session = session

        result = await entity._process_via_rest(self._make_user_input(), _FakeChatLog())

        assert result.conversation_id == "c1"


# ---------------------------------------------------------------------------
# Bridge waiter ownership and timeout contract
# ---------------------------------------------------------------------------


class TestBridgeWaiterOwnership:
    """Coalesced callers observe one request without owning its cancellation."""

    @staticmethod
    def _make_entity():
        from custom_components.ha_agenthub.conversation import (
            HaAgentHubConversationEntity,
        )

        entry = MagicMock()
        entry.entry_id = "bridge-entry"
        entry.title = "HA-AgentHub"
        entry.options = {}
        entity = HaAgentHubConversationEntity(entry, "http://example.com", "key")

        class _FakeHass:
            @staticmethod
            def async_create_task(coro):
                return asyncio.create_task(coro)

        entity.hass = _FakeHass()
        return entity

    @staticmethod
    def _user_input():
        user_input = MagicMock()
        user_input.conversation_id = "c1"
        user_input.text = "turn on the light"
        user_input.language = "en"
        user_input.device_id = None
        user_input.context.user_id = None
        return user_input

    @pytest.mark.asyncio
    @pytest.mark.parametrize("second_user", ["alice", "bob", None])
    async def test_coalescing_respects_ha_user(self, second_user):
        entity = self._make_entity()
        first, second = self._user_input(), self._user_input()
        first.device_id = second.device_id = "kitchen"
        first.context.user_id = "alice"
        second.context.user_id = second_user

        async def _bridge(user_input, _chat_log):
            await asyncio.sleep(0)
            return user_input.context.user_id

        entity._async_bridge_to_container = AsyncMock(side_effect=_bridge)
        results = await asyncio.gather(
            entity._async_handle_message(first, _FakeChatLog()),
            entity._async_handle_message(second, _FakeChatLog()),
        )
        assert results == ["alice", second_user]
        assert entity._async_bridge_to_container.await_count == (
            1 if second_user == "alice" else 2
        )
        assert not entity._inflight_bridge

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("first_device", "second_device", "requests"),
        [
            ("kitchen", "office", 2),
            (None, "office", 2),
            ("kitchen", "kitchen", 1),
            (None, None, 1),
        ],
    )
    async def test_coalescing_respects_device_id(
        self, first_device, second_device, requests
    ):
        entity = self._make_entity()
        first = self._user_input()
        second = self._user_input()
        first.conversation_id = second.conversation_id = None
        first.device_id = first_device
        second.device_id = second_device

        async def _bridge(user_input, _chat_log):
            await asyncio.sleep(0)
            return user_input.device_id

        entity._async_bridge_to_container = AsyncMock(side_effect=_bridge)
        results = await asyncio.gather(
            entity._async_handle_message(first, _FakeChatLog()),
            entity._async_handle_message(second, _FakeChatLog()),
        )

        assert results == [first_device, second_device]
        assert entity._async_bridge_to_container.await_count == requests
        assert not entity._inflight_bridge
        assert not entity._bridge_tasks

    @pytest.mark.asyncio
    async def test_cancelled_waiter_does_not_cancel_shared_request(self):
        entity = self._make_entity()
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def _bridge(_user_input, _chat_log):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return "shared-result"

        entity._async_bridge_to_container = _bridge
        user_input = self._user_input()
        first = asyncio.create_task(
            entity._async_handle_message(user_input, MagicMock())
        )
        await started.wait()
        second = asyncio.create_task(
            entity._async_handle_message(user_input, MagicMock())
        )
        await asyncio.sleep(0)

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert await second == "shared-result"
        assert calls == 1

    @pytest.mark.asyncio
    async def test_last_cancelled_waiter_cancels_backend_and_cleans_ownership(self):
        entity = self._make_entity()
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def _bridge(_user_input, _chat_log):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        entity._async_bridge_to_container = _bridge
        waiter = asyncio.create_task(
            entity._async_handle_message(self._user_input(), MagicMock())
        )
        await started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        await asyncio.wait_for(cancelled.wait(), timeout=0.5)
        assert not entity._bridge_tasks
        assert not entity._inflight_bridge

    @pytest.mark.asyncio
    async def test_shared_backend_exception_reaches_all_waiters(self):
        entity = self._make_entity()
        started = asyncio.Event()
        release = asyncio.Event()
        error = RuntimeError("backend failed")
        calls = 0

        async def _bridge(_user_input, _chat_log):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            raise error

        entity._async_bridge_to_container = _bridge
        user_input = self._user_input()
        first = asyncio.create_task(
            entity._async_handle_message(user_input, MagicMock())
        )
        await started.wait()
        second = asyncio.create_task(
            entity._async_handle_message(user_input, MagicMock())
        )
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)

        assert results == [error, error]
        assert calls == 1
        assert not entity._bridge_tasks
        assert not entity._inflight_bridge

    @pytest.mark.asyncio
    async def test_old_task_is_drained_when_same_key_gets_new_task(self):
        entity = self._make_entity()
        entity._coalesce_window_sec = 0.01
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def _bridge(_user_input, _chat_log):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return calls

        entity._async_bridge_to_container = _bridge
        user_input = self._user_input()
        first = asyncio.create_task(
            entity._async_handle_message(user_input, MagicMock())
        )
        await started.wait()
        await asyncio.sleep(entity._coalesce_window_sec + 0.01)
        second = asyncio.create_task(
            entity._async_handle_message(user_input, MagicMock())
        )
        for _ in range(10):
            await asyncio.sleep(0)
            if calls == 2:
                break
        assert calls == 2
        assert len(entity._bridge_tasks) == 2
        release.set()
        assert await first == 2
        assert await second == 2
        assert not entity._bridge_tasks
        assert not entity._inflight_bridge

    @pytest.mark.asyncio
    async def test_unload_cancels_and_drains_all_bridge_tasks(self, monkeypatch):
        import custom_components.ha_agenthub.conversation as conversation_module

        entity = self._make_entity()
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def _bridge(_user_input, _chat_log):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        entity._async_bridge_to_container = _bridge
        monkeypatch.setattr(
            conversation_module.conversation.ConversationEntity,
            "async_will_remove_from_hass",
            AsyncMock(),
            raising=False,
        )
        entity._disconnect_ws = AsyncMock()
        entity._close_session = AsyncMock()
        waiter = asyncio.create_task(
            entity._async_handle_message(self._user_input(), MagicMock())
        )
        await started.wait()

        await entity.async_will_remove_from_hass()
        await asyncio.wait_for(cancelled.wait(), timeout=0.5)
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert entity._bridge_shutdown is True
        assert not entity._bridge_tasks
        assert not entity._inflight_bridge

        with pytest.raises(asyncio.CancelledError):
            await entity._async_handle_message(self._user_input(), MagicMock())


class TestBridgeTimeoutContract:
    @pytest.mark.parametrize(
        "value",
        [
            None,
            True,
            False,
            0,
            -1,
            "",
            "abc",
            float("nan"),
            float("inf"),
            -float("inf"),
        ],
    )
    def test_invalid_timeout_values_are_rejected(self, value):
        from custom_components.ha_agenthub.const import parse_positive_timeout

        assert parse_positive_timeout(value) is None

    @pytest.mark.parametrize(
        "value, expected", [(0.001, 0.001), (2.5, 2.5), ("45", 45.0)]
    )
    def test_positive_finite_timeout_values_are_preserved(self, value, expected):
        from custom_components.ha_agenthub.const import parse_positive_timeout

        assert parse_positive_timeout(value) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "value", [None, True, "0", "-1", "nan", "inf", "-inf", "abc"]
    )
    async def test_options_form_rejects_invalid_timeout(self, value):
        flow, _entry = TestOptionsFlow()._make_flow()
        with patch(
            "custom_components.ha_agenthub.config_flow._validate_connection",
            new=AsyncMock(return_value=None),
        ) as mock_validate:
            result = await flow.async_step_init(
                {
                    "url": "http://old.local",
                    "api_key": "",
                    "name": "",
                    "ws_receive_timeout": value,
                }
            )

        assert result["type"] == "form"
        assert result["errors"] == {"ws_receive_timeout": "invalid_timeout"}
        mock_validate.assert_not_awaited()


# ---------------------------------------------------------------------------
# Issue #132 (T1): transport robustness, session ids, user-facing errors
# ---------------------------------------------------------------------------

_WS_MSG_TYPES = type(
    "WSMsgType",
    (),
    {"TEXT": 1, "CLOSE": 8, "CLOSING": 256, "CLOSED": 257, "ERROR": 258},
)


class _SessionChatLog(_FakeChatLog):
    """Chat log carrying the HA session id (HA >= 2025.4)."""

    def __init__(self, conversation_id):
        super().__init__()
        self.conversation_id = conversation_id


class TestWsNotDeliveredFallback(_WsStreamTestBase):
    """A close before the turn's first frame means the container never
    answered (typically an idle socket it already closed): retry via REST."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("msg_type", [8, 257, 258])
    async def test_close_before_first_frame_falls_back_to_rest(self, msg_type):
        import time

        entity = self._make_entity()
        ws = self._make_ws(AsyncMock(return_value=MagicMock(type=msg_type)))
        entity._ws = ws
        entity._ws_last_active = time.monotonic()
        rest_result = MagicMock()

        with (
            patch(
                "custom_components.ha_agenthub.conversation.aiohttp.WSMsgType",
                _WS_MSG_TYPES,
            ),
            patch.object(
                entity,
                "_process_via_rest",
                new_callable=AsyncMock,
                return_value=rest_result,
            ) as rest,
        ):
            result = await entity._async_bridge_to_container(
                self._make_user_input(), _FakeChatLog()
            )

        rest.assert_awaited_once()
        assert result is rest_result
        ws.send_json.assert_awaited_once()
        ws.close.assert_awaited_once()
        assert entity._ws is None

    @pytest.mark.asyncio
    async def test_receive_timeout_does_not_retry_and_uses_timeout_wording(self):
        import time

        entity = self._make_entity()
        entity._entry.options = {"ws_receive_timeout": 0.01}

        async def _never():
            await asyncio.Event().wait()

        ws = self._make_ws(AsyncMock(side_effect=_never))
        entity._ws = ws
        entity._ws_last_active = time.monotonic()
        chat_log = _FakeChatLog()

        with patch.object(entity, "_process_via_rest", new_callable=AsyncMock) as rest:
            result = await entity._async_bridge_to_container(
                self._make_user_input(), chat_log
            )

        rest.assert_not_awaited()
        speech = result.response.async_set_speech.call_args.args[0]
        assert "did not answer in time" in speech
        assert "connection dropped" not in speech
        assert [c.content for c in chat_log.added_content] == [speech]


class TestWsSendOwnership(_WsStreamTestBase):
    """The socket leaves shared use before the write; a failed or cancelled
    send closes it so no later turn reads this turn's frames."""

    @pytest.mark.asyncio
    async def test_cancel_during_send_detaches_and_closes_socket(self):
        import time

        entity = self._make_entity()
        written = asyncio.Event()

        async def _send_then_block(payload):
            written.set()  # bytes are on the wire, drain still pending
            await asyncio.Event().wait()

        ws = self._make_ws(AsyncMock())
        ws.send_json = AsyncMock(side_effect=_send_then_block)
        entity._ws = ws
        entity._ws_last_active = time.monotonic()

        turn = asyncio.create_task(
            entity._async_bridge_to_container(self._make_user_input(), _FakeChatLog())
        )
        await asyncio.wait_for(written.wait(), timeout=1.0)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn

        assert entity._ws is None
        ws.close.assert_awaited_once()
        assert not entity._ws_lock.locked()


class TestWsIdleReader(_WsStreamTestBase):
    """The idle shared socket is read in the background so server pings are
    answered and a container-side close is noticed before the next turn."""

    def _enable_reader(self, entity):
        entity._ws_idle_reader_enabled = True
        entity._entry.async_create_background_task = MagicMock(
            side_effect=lambda hass, coro, name=None: asyncio.create_task(coro)
        )

    @pytest.mark.asyncio
    async def test_reader_detaches_socket_closed_by_container(self):
        entity = self._make_entity()
        self._enable_reader(entity)
        ws = self._make_ws(AsyncMock(return_value=MagicMock(type=257)))
        entity._reconnect_requested.clear()

        async with entity._ws_lock:
            entity._ws = ws
            entity._start_idle_reader_locked(ws)
        reader = entity._idle_reader_task
        with patch(
            "custom_components.ha_agenthub.conversation.aiohttp.WSMsgType",
            _WS_MSG_TYPES,
        ):
            await asyncio.wait_for(reader, timeout=1.0)

        assert entity._ws is None
        ws.close.assert_awaited_once()
        assert entity._reconnect_requested.is_set()
        assert entity._idle_reader_task is None

    @pytest.mark.asyncio
    async def test_turn_stops_reader_before_send_and_restarts_after(self):
        import json
        import time

        entity = self._make_entity()
        self._enable_reader(entity)
        calls = {"n": 0}
        done = MagicMock(type=1, data=json.dumps({"done": True, "token": "ok"}))

        async def _receive():
            calls["n"] += 1
            if calls["n"] == 2:  # the turn's own read
                return done
            await asyncio.Event().wait()  # idle reader: block until cancelled

        ws = self._make_ws(AsyncMock(side_effect=_receive))
        async with entity._ws_lock:
            entity._ws = ws
            entity._ws_last_active = time.monotonic()
            entity._start_idle_reader_locked(ws)
        first_reader = entity._idle_reader_task
        await asyncio.sleep(0)  # reader is now blocked in receive()

        result = await entity._async_bridge_to_container(
            self._make_user_input(), _FakeChatLog()
        )

        assert result.response.async_set_speech.call_args.args[0] == "ok"
        assert first_reader.cancelled()
        ws.send_json.assert_awaited_once()
        # Clean done: the socket is shared again with a fresh idle reader.
        assert entity._ws is ws
        second_reader = entity._idle_reader_task
        assert second_reader is not None and second_reader is not first_reader
        await entity._disconnect_ws()
        assert second_reader.done()
        assert entity._ws is None

    @pytest.mark.asyncio
    async def test_reader_not_started_before_entity_is_added(self):
        entity = self._make_entity()
        ws = self._make_ws(AsyncMock())
        async with entity._ws_lock:
            entity._ws = ws
            entity._start_idle_reader_locked(ws)
        assert entity._idle_reader_task is None
        entity._entry.async_create_background_task.assert_not_called()


class TestTurnConversationId(_WsStreamTestBase):
    """HA's chat-log session id is sent to the container and returned."""

    @pytest.mark.asyncio
    async def test_ws_uses_chat_log_id_when_input_id_missing(self):
        import time

        entity = self._make_entity()
        ws = self._make_ws(
            AsyncMock(return_value=self._text_frame({"done": True, "token": "ok"}))
        )
        entity._ws = ws
        entity._ws_last_active = time.monotonic()

        result = await entity._async_bridge_to_container(
            self._make_user_input(cid=None), _SessionChatLog("01JSESSIONULID")
        )

        assert ws.send_json.call_args.args[0]["conversation_id"] == "01JSESSIONULID"
        assert result.conversation_id == "01JSESSIONULID"

    @pytest.mark.asyncio
    async def test_rest_uses_chat_log_id_over_stale_input_id(self):
        entity = self._make_entity()
        session = self._FakeSession(self._FakeResponse(200, {"speech": "ok"}))
        entity._session = session

        result = await entity._process_via_rest(
            self._make_user_input(cid="stale-id"), _SessionChatLog("01JFRESHULID")
        )

        assert session.posted_payload["conversation_id"] == "01JFRESHULID"
        assert result.conversation_id == "01JFRESHULID"


class TestRestFallbackContract(_WsStreamTestBase):
    """REST uses the configured response timeout and maps failures to
    specific user-facing texts."""

    @pytest.mark.asyncio
    async def test_rest_uses_configured_response_timeout(self):
        entity = self._make_entity()
        entity._entry.options = {"ws_receive_timeout": 77}
        entity._session = self._FakeSession(self._FakeResponse(200, {"speech": "ok"}))

        with patch(
            "custom_components.ha_agenthub.conversation.aiohttp.ClientTimeout"
        ) as client_timeout:
            await entity._process_via_rest(self._make_user_input(), _FakeChatLog())

        client_timeout.assert_called_once_with(total=77.0)

    @pytest.mark.asyncio
    async def test_rest_timeout_has_own_wording(self):
        entity = self._make_entity()

        class _TimeoutSession:
            closed = False

            def post(self, *args, **kwargs):
                raise TimeoutError

        entity._session = _TimeoutSession()

        result = await entity._process_via_rest(self._make_user_input(), _FakeChatLog())

        speech = result.response.async_set_speech.call_args.args[0]
        assert "did not answer in time" in speech
        assert "unavailable" not in speech

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status, expected",
        [(422, "could not accept that request"), (429, "too many requests")],
    )
    async def test_rest_422_and_429_have_specific_messages(self, status, expected):
        entity = self._make_entity()
        entity._session = self._FakeSession(self._FakeResponse(status, {}))

        result = await entity._process_via_rest(self._make_user_input(), _FakeChatLog())

        speech = result.response.async_set_speech.call_args.args[0]
        assert expected in speech
        assert "container URL" not in speech

    @pytest.mark.asyncio
    async def test_rest_non_object_json_gives_canned_message(self):
        entity = self._make_entity()
        entity._session = self._FakeSession(
            self._FakeResponse(200, ["not", "a", "dict"])
        )

        result = await entity._process_via_rest(self._make_user_input(), _FakeChatLog())

        speech = result.response.async_set_speech.call_args.args[0]
        assert "unexpected response" in speech

    @pytest.mark.asyncio
    async def test_too_long_text_is_answered_locally(self):
        entity = self._make_entity()
        ws = self._make_ws(AsyncMock())
        entity._ws = ws
        user_input = self._make_user_input()
        user_input.text = "x" * 501
        chat_log = _FakeChatLog()

        with patch.object(entity, "_process_via_rest", new_callable=AsyncMock) as rest:
            result = await entity._async_bridge_to_container(user_input, chat_log)

        rest.assert_not_awaited()
        ws.send_json.assert_not_awaited()
        speech = result.response.async_set_speech.call_args.args[0]
        assert "too long" in speech
        assert [c.content for c in chat_log.added_content] == [speech]


class TestWsFrameHandling(_WsStreamTestBase):
    @pytest.mark.asyncio
    async def test_non_object_frame_is_ignored(self):
        entity = self._make_entity()
        frames = [
            MagicMock(type=1, data="[1, 2]"),
            self._text_frame({"done": True, "token": "ok"}),
        ]
        ws = self._make_ws(AsyncMock(side_effect=frames))

        result = await entity._process_via_ws_read(
            self._make_user_input(), _FakeChatLog(), ws
        )

        assert result.response.async_set_speech.call_args.args[0] == "ok"

    @pytest.mark.asyncio
    async def test_ingress_rate_limit_error_maps_to_specific_message(self):
        entity = self._make_entity()
        ws = self._make_ws(
            AsyncMock(
                return_value=self._text_frame(
                    {"done": True, "token": "", "error": "Rate limit exceeded"}
                )
            )
        )

        result = await entity._process_via_ws_read(
            self._make_user_input(), _FakeChatLog(), ws
        )

        speech = result.response.async_set_speech.call_args.args[0]
        assert "too many requests" in speech
        assert "Rate limit exceeded" not in speech
