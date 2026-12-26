"""Integration tests for dashboard routes.

Tests login-required behavior, page accessibility with session, and basic
template rendering.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio

from app.defaults import DEFAULT_LOCAL_EMBEDDING_MODEL
from tests.conftest import build_integration_test_app

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _build_dashboard_app(*, override_session: bool = True):
    """Build a FastAPI app for dashboard integration tests."""
    registry = MagicMock()
    registry.list_agents = AsyncMock(return_value=[])
    return build_integration_test_app(
        setup_complete=True,
        override_api_key=override_session,
        override_admin_session=override_session,
        registry=registry,
    )


@pytest_asyncio.fixture()
async def dashboard_client(db_repository):
    """Client with admin session authentication overridden."""
    app = _build_dashboard_app(override_session=True)
    with patch(
        "app.db.repository.SetupStateRepository.is_complete",
        new_callable=AsyncMock,
        return_value=True,
    ):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            follow_redirects=False,
        ) as client:
            yield client


@pytest_asyncio.fixture()
async def no_session_client(db_repository):
    """Client WITHOUT session auth overrides (for login-required tests)."""
    app = _build_dashboard_app(override_session=False)
    with patch(
        "app.db.repository.SetupStateRepository.is_complete",
        new_callable=AsyncMock,
        return_value=True,
    ):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            follow_redirects=False,
        ) as client:
            yield client


# ===================================================================
# Login required (redirect)
# ===================================================================


@pytest.mark.integration
class TestDashboardLoginRequired:
    async def test_dashboard_index_requires_auth(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/")
        # The require_admin_session_redirect raises HTTPException with 303
        # which gets handled by the exception handler as a JSON response
        # with Location header
        assert resp.status_code == 303
        assert "/dashboard/login" in resp.headers.get("location", "")

    async def test_agents_page_requires_auth(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/agents")
        assert resp.status_code == 303

    async def test_logs_page_requires_auth(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/logs")
        assert resp.status_code == 303

    async def test_satellites_page_requires_auth(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/satellites")
        assert resp.status_code == 303
        assert "/dashboard/login" in resp.headers.get("location", "")

    async def test_memory_page_requires_auth(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/memory")
        assert resp.status_code == 303
        assert "/dashboard/login" in resp.headers.get("location", "")

    async def test_login_page_accessible_without_session(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/login")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_admin_api_returns_session_expired_without_session(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/api/admin/health/extended")
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Session expired"


# ===================================================================
# Page accessibility with session
# ===================================================================


@pytest.mark.integration
class TestDashboardPageAccessibility:
    async def test_dashboard_index(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_agents_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/agents")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "<datalist" not in resp.text
        assert "selectModel(agent, $event.target.value)" in resp.text

    async def test_custom_agents_page_renders_model_dropdowns(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/custom-agents")
        assert resp.status_code == 200
        assert "model_override_picker" not in resp.text
        assert resp.text.count("selectPickerModel(newPicker") == 1
        assert resp.text.count("selectPickerModel(editPicker") == 1
        assert "<datalist" not in resp.text

    async def test_system_health_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/system-health")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_mcp_servers_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/mcp-servers")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_entity_visibility_redirects(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/entity-visibility", follow_redirects=False)
        assert resp.status_code == 301
        assert "/dashboard/entity-index" in resp.headers.get("location", "")

    async def test_entity_visibility_redirect_preserves_agent(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/entity-visibility?agent=light-agent", follow_redirects=False)
        assert resp.status_code == 301
        assert "agent=light-agent" in resp.headers.get("location", "")

    async def test_analytics_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/analytics")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_plugins_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/plugins")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_settings_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/settings")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert DEFAULT_LOCAL_EMBEDDING_MODEL in resp.text
        assert "<datalist" not in resp.text
        assert 'id="validator-model-select"' in resp.text

    async def test_timers_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/timers")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_satellites_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/satellites")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_logs_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/logs")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")


# ===================================================================
# Template rendering content checks
# ===================================================================


@pytest.mark.integration
class TestDashboardTemplateRendering:
    async def test_login_page_contains_form(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/login")
        html = resp.text
        assert "<form" in html.lower() or "form" in html.lower()

    async def test_logout_clears_session(self, dashboard_client: httpx.AsyncClient):
        page = await dashboard_client.get("/dashboard/agents")
        match = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
        assert match
        token = match.group(1)
        assert token == dashboard_client.cookies.get("agent_assist_csrf")

        resp = await dashboard_client.post("/dashboard/logout", data={"csrf_token": token})
        assert resp.status_code == 303
        assert "/dashboard/login" in resp.headers.get("location", "")

    async def test_logout_get_method_not_allowed(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/logout")
        assert resp.status_code == 405

    async def test_logout_post_without_csrf_rejected(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.post("/dashboard/logout")
        assert resp.status_code == 401

    async def test_dashboard_base_alpine_fallback_asset_exists(self, dashboard_client: httpx.AsyncClient):
        alpine_path = (
            Path(__file__).resolve().parents[1]
            / "app"
            / "dashboard"
            / "static"
            / "vendor"
            / "alpine"
            / "alpine-3.14.1.min.js"
        )
        content = alpine_path.read_text(encoding="utf-8")
        assert alpine_path.is_file()
        assert alpine_path.stat().st_size > 0
        assert re.search(r"Alpine\.js v3\.\d+\.\d+", content)

    async def test_dashboard_base_renders_alpine_missing_banner_handler(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/agents")
        html = resp.text
        assert "alpine-3.14.1.min.js" in html

    async def test_system_health_page_includes_dashboard_helper(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/system-health")
        html = resp.text
        assert "window.dashboardApi" in html
        assert "dashboardApi.safeJson('/api/admin/health/extended')" in html

    async def test_agents_page_includes_dashboard_helper(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/agents")
        html = resp.text
        assert "window.dashboardApi" in html
        assert "dashboardApi.json('/api/admin/agents')" in html
        assert "agent._actionError" in html
        assert "agent._promptSaved" in html

    async def test_dashboard_sidebar_toggle_has_accessibility_attributes(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/agents")
        html = resp.text
        assert 'aria-controls="dashboard-sidebar"' in html
        assert "x-bind:aria-expanded=\"sidebarOpen ? 'true' : 'false'\"" in html
        assert 'id="dashboard-sidebar"' in html

    async def test_sidebar_inert_binding(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/agents")
        html = resp.text
        assert ':inert="sidebarInert ? true : null"' in html
        assert html.count(':inert="isMobile && sidebarOpen"') == 2
        assert "@keydown.escape.window=" in html
        assert "$refs.sidebarToggle.focus()" in html
        assert ":aria-hidden=\"sidebarInert ? 'true' : 'false'\"" in html

    async def test_send_devices_page_has_labels_and_live_region(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/send-devices")
        html = resp.text
        assert 'for="send-device-display-name"' in html
        assert 'id="send-device-display-name"' in html
        assert 'for="send-device-type"' in html
        assert 'id="send-device-type"' in html
        assert 'for="send-device-target-select"' in html
        assert 'id="send-device-target-manual"' in html
        assert '@submit.prevent="createMapping()"' in html
        assert "window.toast" in html

    async def test_send_devices_page_uses_dashboard_api_helper(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/send-devices")
        html = resp.text
        assert "window.dashboardApi.safeJson('/api/admin/send-devices')" in html
        assert "await fetch('/api/admin/send-devices'" not in html

    async def test_mcp_servers_page_only_offers_supported_transports(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/mcp-servers")
        html = resp.text
        assert '<option value="stdio">stdio</option>' in html
        assert '<option value="sse">sse</option>' in html
        assert '<option value="http">' not in html

    @pytest.mark.integration
    async def test_dashboard_respects_root_path(self, db_repository):
        app = _build_dashboard_app(override_session=True)
        with patch(
            "app.db.repository.SetupStateRepository.is_complete",
            new_callable=AsyncMock,
            return_value=True,
        ):
            transport = httpx.ASGITransport(app=app, root_path="/proxy")
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                follow_redirects=False,
            ) as client:
                resp = await client.get("/dashboard/agents")
                assert resp.status_code == 200
                html = resp.text
                assert 'href="/proxy/dashboard/static/favicon.svg"' in html
                assert 'href="/proxy/dashboard/chat"' in html
                assert 'action="/proxy/dashboard/logout"' in html
                assert "rootPath: '/proxy'" in html
                assert "loginUrl: '/proxy/dashboard/login'" in html

                login_resp = await client.get("/dashboard/login")
                assert login_resp.status_code == 200
                assert 'action="/proxy/dashboard/login"' in login_resp.text

    @pytest.mark.integration
    async def test_login_redirect_respects_root_path(self, db_repository):
        app = _build_dashboard_app(override_session=False)
        with patch(
            "app.db.repository.SetupStateRepository.is_complete",
            new_callable=AsyncMock,
            return_value=True,
        ):
            transport = httpx.ASGITransport(app=app, root_path="/proxy")
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                follow_redirects=False,
            ) as client:
                resp = await client.get("/dashboard/agents")
                assert resp.status_code == 303
                assert resp.headers.get("location") == "/proxy/dashboard/login"

    async def test_entity_index_diagnostics_in_english(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/entity-index")
        html = resp.text
        assert "No matches." in html
        assert "Allowed domains: " in html
        assert "In index: " in html
        assert "Likely cause: no entities of the allowed domains exist in the index." in html
        assert (
            "Likely cause: entities exist but were filtered out by visibility, recall, or confidence threshold." in html
        )
        assert "Keine Treffer." not in html
        assert "Erlaubte Domains: " not in html

    def test_orphaned_templates_removed(self):
        template_dir = Path(__file__).resolve().parents[1] / "app" / "dashboard" / "templates"
        assert not (template_dir / "conversations.html").exists()
        assert not (template_dir / "rewrite_config.html").exists()

    def test_no_raw_fetch_in_dashboard_templates(self):
        template_dir = Path(__file__).resolve().parents[1] / "app" / "dashboard" / "templates"
        for template_path in sorted(template_dir.glob("*.html")):
            if template_path.name == "dashboard_base.html":
                continue
            html = template_path.read_text(encoding="utf-8")
            assert "fetch(" not in html, f"raw fetch found in {template_path.name}"

    async def test_settings_page_has_live_regions(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/settings")
        html = resp.text
        assert "window.toast" in html
        assert "dashToasts" in html

    async def test_timers_page_uses_scheduler_contract_copy(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/timers")
        html = resp.text
        assert "Scheduler Timers" in html
        assert "remaining_seconds" in html
        assert "logical_name" in html
        assert "Timer Pool" not in html
        assert "Pending Delayed Tasks" not in html

    async def test_satellites_page_renders_markers(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/satellites")
        html = resp.text
        assert 'x-data="satellitesPage()"' in html
        assert "window.dashboardApi.json('/api/admin/satellites')" in html
        assert "pages/satellites.css" in html
        assert "Music Assistant players without a device link" in html
        assert "Every Music Assistant player is linked." in html
        assert "No media player is linked to this device or room." in html
        assert "entity registry is not loaded yet" in html
        assert "Activity unavailable" in html
        assert 'x-if="sat.activity && sat.activity.agenthub"' in html
        assert 'x-text="agentHubTimingLine(sat.activity)"' in html
        assert "AgentHub processing time" in html
        assert "Assist pipeline timings" in html
        assert '@click="loadPipelines()"' in html and '@click="loadTimings()"' in html
        assert '@change="selectPipeline($event.target.value)"' in html
        assert "Speech-to-text (STT) includes listening" in html
        assert "HA intent includes agent processing and Home Assistant overhead" in html
        assert "text-to-speech (TTS) stage before streamed audio is ready" in html
        assert "do not measure time to audible playback" in html
        assert "<th>After speech end</th>" in html and 'data-label="After speech end"' in html
        assert 'x-for="line in afterSpeechEnd(run)"' in html
        assert "Home Assistant reports that speech ended" in html
        assert "stream may start with a filler phrase" in html
        for field in ("stt_ms", "intent_ms", "tts_ms"):
            assert f'x-text="duration(run.{field})"' in html
        assert 'x-show="timingsPartial"' in html
        assert "No Assist pipelines found" in html and "No recent runs available" in html
        assert "Excludes speech recognition, speech synthesis and playback." in html
        assert html.count("window.dashboardApi.json('/api/admin/satellites')") == 1
        assert "x-html" not in html
        assert "fetch(" not in html

    async def test_satellites_page_renders_settings_markers(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/satellites")
        html = resp.text
        assert "Preferred music player" in html
        assert "No preference" in html
        assert 'class="form-select sat-settings-select"' in html
        assert "saveProfile(sat)" in html
        assert "/profile'" in html
        assert "method: 'PUT'" in html
        assert "Linked player" in html
        assert "'sat-linked-player-' + sat.device_id" in html
        assert "setDraft(sat, 'linked_player'" in html
        assert "preferred_player: preferredPlayer || null," in html
        assert "linked_player: linkedPlayer || null" in html
        assert "this.putProfile(id, null, null)" in html
        assert "Linked in settings" in html
        assert "Profiles for removed devices" in html
        assert "removeOrphan(o)" in html
        assert "cannot see this player" in html
        assert "orphaned_profiles" in html
        assert "media_players" in html
        assert "x-html" not in html
        assert "fetch(" not in html

    async def test_satellites_page_hides_alpine_warning_once_alpine_starts(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/satellites")
        html = resp.text
        banner = html.find('id="satellites-alpine-warning"')
        script = html.find("getElementById('satellites-alpine-warning')")
        assert banner != -1
        assert script > banner
        assert "addEventListener('alpine:init'" in html[script:]
        assert "banner.style.display = 'none'" in html[script:]

    async def test_satellites_page_nav_entry_before_timers(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/satellites")
        html = resp.text
        sat_idx = html.find('href="/dashboard/satellites"')
        timers_idx = html.find('href="/dashboard/timers"')
        assert sat_idx != -1
        assert timers_idx != -1
        assert sat_idx < timers_idx
        assert 'aria-current="page"' in html[sat_idx : sat_idx + 200]

    def test_satellites_nav_item_in_domain_data_group(self):
        from app.dashboard.nav_config import NAV_GROUPS

        group = next(g for g in NAV_GROUPS if g["key"] == "domain_data")
        keys = [item["key"] for item in group["items"]]
        assert keys.index("satellites") + 1 == keys.index("timers")
        item = group["items"][keys.index("satellites")]
        assert item["href"] == "/dashboard/satellites"
        assert item["icon_id"] == "speaker"

    async def test_memory_page_has_active_domain_data_link(self, dashboard_client: httpx.AsyncClient):
        from app.dashboard.nav_config import NAV_GROUPS

        group = next(g for g in NAV_GROUPS if g["key"] == "domain_data")
        item = next(i for i in group["items"] if i["key"] == "memory")
        assert item["href"] == "/dashboard/memory"
        resp = await dashboard_client.get(item["href"])
        assert resp.status_code == 200
        assert re.search(r'href="/dashboard/memory"[^>]*aria-current="page"', resp.text)

    async def test_logs_page_contains_alpine_component(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/logs")
        html = resp.text
        assert "Remote Logs" in html
        assert 'x-data="logsPage()"' in html

    async def test_logs_page_uses_dashboard_api_helper(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/logs")
        html = resp.text
        assert "window.dashboardApi.safeJson('/api/admin/logs?'" in html
        assert "window.dashboardApi.request('/api/admin/logs/levels'" in html
        assert "await fetch('/api/admin/logs'" not in html

    async def test_logs_page_has_refresh_interval_cleanup(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/logs")
        html = resp.text
        assert "clearInterval(this.refreshInterval)" in html

    async def test_timers_page_origin_display_prefers_origin_label_then_fallbacks(
        self, dashboard_client: httpx.AsyncClient
    ):
        resp = await dashboard_client.get("/dashboard/timers")
        html = resp.text
        label_idx = html.find("if (timer.origin_label) return String(timer.origin_label);")
        device_idx = html.find("if (timer.origin_device_id) return `device:${timer.origin_device_id}`;")
        area_idx = html.find("if (timer.origin_area) return `area:${timer.origin_area}`;")
        assert label_idx != -1
        assert device_idx != -1
        assert area_idx != -1
        assert label_idx < device_idx
        assert device_idx < area_idx

    async def test_timers_modal_has_dialog_semantics(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/timers")
        html = resp.text
        assert 'role="dialog"' in html
        assert 'aria-modal="true"' in html
        assert 'aria-labelledby="timer-edit-modal-title"' in html
        assert '@keydown.escape.window="showEditModal=false"' in html

    def test_dashboard_x_cloak_global_rule(self):
        layout_css_path = Path(__file__).resolve().parents[1] / "app" / "dashboard" / "static" / "css" / "layout.css"
        css = layout_css_path.read_text(encoding="utf-8")
        assert "[x-cloak]" in css

    def test_dashboard_polling_templates_clear_refresh_interval(self):
        template_dir = Path(__file__).resolve().parents[1] / "app" / "dashboard" / "templates"
        for template_name in ("overview.html", "system_health.html", "timers.html", "satellites.html"):
            html = (template_dir / template_name).read_text(encoding="utf-8")
            assert "clearInterval(this.refreshInterval)" in html

    def test_no_btn_xs_class_in_templates(self):
        template_dir = Path(__file__).resolve().parents[1] / "app" / "dashboard" / "templates"
        for template_path in sorted(template_dir.glob("*.html")):
            html = template_path.read_text(encoding="utf-8")
            assert "btn-xs" not in html, f"btn-xs found in {template_path.name}"


@pytest.mark.integration
class TestTimerDashboardApiContract:
    async def test_admin_timers_returns_scheduler_fields(self, dashboard_client: httpx.AsyncClient):
        app = dashboard_client._transport.app
        app.state.timer_scheduler = MagicMock()
        app.state.timer_scheduler.list = AsyncMock(
            return_value=[
                {
                    "id": "timer-1",
                    "logical_name": "kitchen timer",
                    "kind": "plain",
                    "fires_at": 9999999999,
                    "duration_seconds": 300,
                    "origin_area": "kitchen",
                    "origin_device_id": "device-1",
                    "state": "pending",
                }
            ]
        )
        app.state.ha_client.get_states = AsyncMock(return_value=[])

        resp = await dashboard_client.get("/api/admin/timers")
        assert resp.status_code == 200
        data = resp.json()
        assert "timers" in data
        assert "alarms" in data
        assert len(data["timers"]) == 1
        row = data["timers"][0]
        assert row["id"] == "timer-1"
        assert row["logical_name"] == "kitchen timer"
        assert row["kind"] == "plain"
        assert "remaining_seconds" in row
        assert row["duration_seconds"] == 300
        assert row["state"] == "pending"
        assert row["origin_area"] == "kitchen"
        assert row["origin_device_id"] == "device-1"
        assert row["origin_label"] == "device-1"
        assert "entity_id" not in row
        assert "name" not in row

    async def test_admin_timers_origin_label_uses_device_name_when_resolved(self, dashboard_client: httpx.AsyncClient):
        app = dashboard_client._transport.app
        app.state.timer_scheduler = MagicMock()
        app.state.timer_scheduler.list = AsyncMock(
            return_value=[
                {
                    "id": "timer-1",
                    "logical_name": "tea timer",
                    "kind": "plain",
                    "fires_at": 9999999999,
                    "duration_seconds": 120,
                    "origin_area": "kitchen",
                    "origin_device_id": "device-1",
                    "state": "pending",
                }
            ]
        )
        app.state.ha_client.get_states = AsyncMock(return_value=[])
        app.state.ha_client.get_area_registry = AsyncMock(return_value={"kitchen": "Kitchen"})
        app.state.ha_client.render_template = AsyncMock(return_value="Kitchen Satellite")

        resp = await dashboard_client.get("/api/admin/timers")
        assert resp.status_code == 200
        row = resp.json()["timers"][0]
        assert row["origin_label"] == "Kitchen Satellite"

    async def test_admin_timers_origin_label_falls_back_to_area_name_then_raw_id(
        self, dashboard_client: httpx.AsyncClient
    ):
        app = dashboard_client._transport.app
        app.state.timer_scheduler = MagicMock()
        app.state.timer_scheduler.list = AsyncMock(
            return_value=[
                {
                    "id": "timer-1",
                    "logical_name": "tea timer",
                    "kind": "plain",
                    "fires_at": 9999999999,
                    "duration_seconds": 120,
                    "origin_area": "kitchen",
                    "origin_device_id": None,
                    "state": "pending",
                },
                {
                    "id": "timer-2",
                    "logical_name": "pasta timer",
                    "kind": "plain",
                    "fires_at": 9999999999,
                    "duration_seconds": 240,
                    "origin_area": "attic",
                    "origin_device_id": None,
                    "state": "pending",
                },
            ]
        )
        app.state.ha_client.get_states = AsyncMock(return_value=[])
        app.state.ha_client.get_area_registry = AsyncMock(return_value={"kitchen": "Kitchen"})

        resp = await dashboard_client.get("/api/admin/timers")
        assert resp.status_code == 200
        rows = resp.json()["timers"]
        assert rows[0]["origin_label"] == "Kitchen"
        assert rows[1]["origin_label"] == "attic"

    async def test_admin_timers_alarm_sources_include_internal_and_ha_legacy(self, dashboard_client: httpx.AsyncClient):
        app = dashboard_client._transport.app
        app.state.timer_scheduler = MagicMock()
        app.state.timer_scheduler.list = AsyncMock(
            return_value=[
                {
                    "id": "alarm-1",
                    "logical_name": "Morning Alarm",
                    "kind": "alarm",
                    "fires_at": 9999999999,
                    "duration_seconds": 300,
                    "origin_area": "bedroom",
                    "origin_device_id": "device-1",
                    "state": "pending",
                }
            ]
        )
        app.state.ha_client.get_states = AsyncMock(
            return_value=[
                {
                    "entity_id": "input_datetime.legacy_alarm",
                    "state": "07:00:00",
                    "attributes": {"friendly_name": "Legacy Alarm", "has_date": False, "has_time": True},
                }
            ]
        )

        resp = await dashboard_client.get("/api/admin/timers")
        assert resp.status_code == 200
        alarms = resp.json()["alarms"]
        assert any(a.get("source") == "internal" and a.get("name") == "Morning Alarm" for a in alarms)
        assert any(
            a.get("source") == "ha_legacy" and a.get("entity_id") == "input_datetime.legacy_alarm" for a in alarms
        )


# ===================================================================
# Personality page
# ===================================================================


@pytest.mark.integration
class TestPersonalityPage:
    async def test_personality_page_accessible(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/personality")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    async def test_personality_page_requires_auth(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/personality")
        assert resp.status_code == 303

    async def test_get_personality_config(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/api/admin/personality/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "prompt" in data

    async def test_put_personality_config(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.put(
            "/api/admin/personality/config",
            json={"prompt": "You are Lucia, a friendly assistant."},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        # Verify it persisted
        resp2 = await dashboard_client.get("/api/admin/personality/config")
        assert resp2.json()["prompt"] == "You are Lucia, a friendly assistant."

    async def test_put_personality_config_empty(self, dashboard_client: httpx.AsyncClient):
        # Set then clear
        await dashboard_client.put(
            "/api/admin/personality/config",
            json={"prompt": "Something"},
        )
        resp = await dashboard_client.put(
            "/api/admin/personality/config",
            json={"prompt": ""},
        )
        assert resp.status_code == 200
        resp2 = await dashboard_client.get("/api/admin/personality/config")
        assert resp2.json()["prompt"] == ""

    async def test_put_personality_config_filler_speculative_start(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/api/admin/personality/config")
        assert resp.json()["filler_speculative_start"] is True
        resp = await dashboard_client.put(
            "/api/admin/personality/config",
            json={"filler_speculative_start": False},
        )
        assert resp.status_code == 200
        resp2 = await dashboard_client.get("/api/admin/personality/config")
        assert resp2.json()["filler_speculative_start"] is False


@pytest.mark.integration
class TestAgentEditorFailures:
    async def test_update_agent_config_returns_json_error_on_repository_failure(
        self, dashboard_client: httpx.AsyncClient
    ):
        with patch(
            "app.api.routes.dashboard_api.AgentConfigRepository.upsert",
            new_callable=AsyncMock,
        ) as mock_upsert:
            mock_upsert.side_effect = RuntimeError("save failed")
            resp = await dashboard_client.put(
                "/api/admin/agents/light-agent",
                json={"description": "Updated description"},
            )

        assert resp.status_code == 500
        assert resp.json()["detail"] == "Failed to update agent"

    async def test_update_agent_prompt_rejects_invalid_agent_id(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.put(
            "/api/admin/agents/bad$id/prompt",
            json={"content": "Prompt text"},
        )

        assert resp.status_code == 400
        assert resp.json()["detail"] == "Invalid agent ID"

    async def test_update_agent_config_accepts_reasoning_effort_none(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.put("/api/admin/agents/light-agent", json={"reasoning_effort": "none"})
        assert resp.status_code == 200

        resp2 = await dashboard_client.get("/api/admin/agents/light-agent")
        assert resp2.json()["reasoning_effort"] == "none"

    async def test_update_agent_config_empty_reasoning_effort_restores_default(
        self, dashboard_client: httpx.AsyncClient
    ):
        await dashboard_client.put("/api/admin/agents/light-agent", json={"reasoning_effort": "none"})
        resp = await dashboard_client.put("/api/admin/agents/light-agent", json={"reasoning_effort": ""})
        assert resp.status_code == 200

        resp2 = await dashboard_client.get("/api/admin/agents/light-agent")
        assert resp2.json()["reasoning_effort"] is None


# ===================================================================
# Overview extended endpoint
# ===================================================================


@pytest.mark.integration
class TestOverviewExtended:
    async def test_overview_extended_returns_all_fields(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/api/admin/overview/extended")
        assert resp.status_code == 200
        data = resp.json()

        expected_keys = {
            "recent_requests",
            "cache_hit_rate",
            "agent_count",
            "entity_count",
            "mcp_server_count",
            "avg_latency_ms",
            "total_conversations",
            "agent_distribution",
            "cache_tier",
            "request_trend",
            "recent_traces",
            "warnings",
        }
        assert expected_keys.issubset(data.keys())

        assert isinstance(data["agent_distribution"], list)
        assert isinstance(data["cache_tier"], dict)
        assert "routing_hits" in data["cache_tier"]
        assert "action_hits" in data["cache_tier"]
        assert "misses" in data["cache_tier"]
        assert isinstance(data["request_trend"], dict)
        assert "labels" in data["request_trend"]
        assert "data" in data["request_trend"]
        assert isinstance(data["recent_traces"], list)
        assert isinstance(data["warnings"], dict)
        assert "agent_timeouts" in data["warnings"]
        assert "rewrite_failures" in data["warnings"]

    async def test_overview_extended_numeric_types(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/api/admin/overview/extended")
        assert resp.status_code == 200
        data = resp.json()

        assert isinstance(data["recent_requests"], int)
        assert isinstance(data["cache_hit_rate"], (int, float))
        assert isinstance(data["agent_count"], int)
        assert isinstance(data["entity_count"], int)
        assert isinstance(data["avg_latency_ms"], (int, float))
        assert isinstance(data["total_conversations"], int)

    async def test_overview_extended_attempts_runtime_bootstrap(self, dashboard_client: httpx.AsyncClient):
        with patch(
            "app.api.routes.dashboard_api.ensure_setup_runtime_initialized",
            new_callable=AsyncMock,
            return_value=True,
        ) as mock_init:
            resp = await dashboard_client.get("/api/admin/overview/extended")
            assert resp.status_code == 200
            mock_init.assert_awaited_once()

    async def test_extended_health_reports_entity_index_building_as_warning(self, dashboard_client: httpx.AsyncClient):
        app = dashboard_client._transport.app
        app.state.ha_client.get_states = AsyncMock(return_value=[])
        entity_index = MagicMock()
        entity_index.get_stats.return_value = {
            "count": 0,
            "embedding_status": {
                "state": "building",
                "progress": 25,
                "processed": 500,
                "total": 2000,
                "error": None,
            },
        }
        app.state.entity_index = entity_index
        app.state.cache_manager = MagicMock()
        app.state.cache_manager.get_stats_async = AsyncMock(return_value={"routing": {}, "action": {}})

        resp = await dashboard_client.get("/api/admin/health/extended")
        assert resp.status_code == 200
        data = resp.json()
        assert data["entity_index"]["status"] == "warning"
        assert data["entity_index"]["progress"] == 25
        # #132: cache stats read SQLite and are fetched off the event loop.
        assert data["cache"] == {"status": "healthy", "stats": {"routing": {}, "action": {}}}
        app.state.cache_manager.get_stats_async.assert_awaited_once()
        app.state.cache_manager.get_stats.assert_not_called()


# ===================================================================
# Send devices API
# ===================================================================


@pytest.mark.integration
class TestSendDevicesAPI:
    async def test_list_empty(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/api/admin/send-devices")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_create_and_list(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.post(
            "/api/admin/send-devices",
            json={
                "display_name": "Laura Handy",
                "device_type": "notify",
                "ha_service_target": "mobile_app_lauras_iphone",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "id" in data

        resp = await dashboard_client.get("/api/admin/send-devices")
        assert resp.status_code == 200
        mappings = resp.json()
        assert len(mappings) == 1
        assert mappings[0]["display_name"] == "Laura Handy"

    async def test_create_duplicate_rejected(self, dashboard_client: httpx.AsyncClient):
        await dashboard_client.post(
            "/api/admin/send-devices",
            json={
                "display_name": "Laura Handy",
                "device_type": "notify",
                "ha_service_target": "svc_a",
            },
        )
        resp = await dashboard_client.post(
            "/api/admin/send-devices",
            json={
                "display_name": "Laura Handy",
                "device_type": "notify",
                "ha_service_target": "svc_b",
            },
        )
        assert resp.status_code == 409

    async def test_create_invalid_type(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.post(
            "/api/admin/send-devices",
            json={
                "display_name": "Test",
                "device_type": "invalid",
                "ha_service_target": "svc",
            },
        )
        assert resp.status_code == 400

    async def test_delete(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.post(
            "/api/admin/send-devices",
            json={
                "display_name": "To Delete",
                "device_type": "notify",
                "ha_service_target": "svc_del",
            },
        )
        mapping_id = resp.json()["id"]
        resp = await dashboard_client.delete(f"/api/admin/send-devices/{mapping_id}")
        assert resp.status_code == 200

        resp = await dashboard_client.get("/api/admin/send-devices")
        assert resp.status_code == 200
        assert len(resp.json()) == 0

    async def test_send_devices_page(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/send-devices")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")


# Minimal browser globals that let components.js register its helpers under node.
_COMPONENTS_PRELUDE = r"""
global.window = { dashboardApi: { json: async () => { throw { detail: 'no API in tests' }; } } };
global.document = { getElementById: () => null, addEventListener: () => {} };
"""


def _run_dashboard_script(template: str, assertions: str, *, with_components: bool = False) -> None:
    """Execute page state transitions without an API or a browser dependency.

    ``with_components`` loads the real ``components.js`` first so page code can use
    the ``window.dashModelCatalog`` helpers; tests then stub only ``fetchModels``.
    """
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for dashboard JavaScript behavior checks")
    path = Path(__file__).parents[1] / "app/dashboard/templates" / template
    script = re.search(r"<script>(.*?)</script>", path.read_text(encoding="utf-8"), re.S)
    assert script is not None
    prelude = ""
    if with_components:
        components = Path(__file__).parents[1] / "app/dashboard/static/components.js"
        prelude = _COMPONENTS_PRELUDE + components.read_text(encoding="utf-8") + "\n"
    # Feed the script through stdin: with components.js prepended it exceeds the
    # Windows command-line length limit for ``node -e``.
    result = subprocess.run(
        [node, "-"],
        input=prelude + script.group(1) + "\n" + assertions,
        capture_output=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _run_dashboard_asset(asset: str, setup: str, assertions: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for dashboard JavaScript behavior checks")
    path = Path(__file__).parents[1] / "app/dashboard/static" / asset
    script = setup + "\n" + path.read_text(encoding="utf-8") + "\n" + assertions
    result = subprocess.run(
        [node, "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_settings_search_restores_only_the_current_category():
    _run_dashboard_script(
        "settings.html",
        """
        const assert = require('node:assert/strict');
        const page = settingsPage();
        const rows = new Map(page.categories.map(cat => [cat.key, {
            textContent: cat.key === 'cache' ? 'Match threshold' : 'Other setting',
            parentElement: {closest: () => null},
        }]));
        page.$root = {querySelector: selector => ({
            querySelectorAll: groups => groups === 'h3, h4' ? [] : [rows.get(selector.split('"')[1])],
        })};
        page.$nextTick = () => {};
        global.window = {location: {hash: '#agents'}};
        const visible = () => page.categories.map(cat => cat.key).filter(key => page.categoryVisible(key));
        page.syncCategory();
        assert.deepEqual(visible(), ['agents']);
        page.search = ' THRESHOLD ';
        page.applySearch();
        assert.deepEqual(visible(), ['cache']);
        assert.equal(rows.get('agents').hidden, true);
        page.search = 'missing';
        page.applySearch();
        assert.deepEqual(visible(), []);
        page.search = '';
        page.applySearch();
        assert.deepEqual(visible(), ['agents']);
        assert.equal(rows.get('agents').hidden, false);
        window.location.hash = "#'cache'";
        page.syncCategory();
        assert.deepEqual(visible(), ['cache']);
        window.location.hash = '';
        page.syncCategory();
        assert.deepEqual(visible(), ['llm']);
        """,
    )


def test_assist_pipeline_timings_are_opt_in_and_keep_zero_values():
    _run_dashboard_script(
        "satellites.html",
        r"""
        const assert = require('node:assert/strict');
        const overview = '/api/admin/satellites';
        const requests = [];
        let poll;
        global.setInterval = fn => { poll = fn; return 1; };
        global.document = { hidden: false, addEventListener() {}, removeEventListener() {} };
        global.window = { dashboardApi: { json: async url => {
            requests.push(url);
            if (url === overview) return { satellites: [{ device_id: 'a', name: 'Den speaker' }] };
            if (url.endsWith('/pipelines')) {
                return { pipelines: [{ id: 'one' }, { id: 'two & more' }], preferred_pipeline: 'two & more' };
            }
            return { runs: [{ device_id: 'a', stt_ms: 0, intent_ms: 1280, tts_ms: null }], partial: true };
        } } };
        (async () => {
            const page = satellitesPage();
            await page.init();
            poll();
            await page.loadTimings();
            assert.deepEqual(requests, [overview, overview]);
            await page.loadPipelines();
            assert.equal(page.pipelineId, 'two & more');
            assert.equal(page.timingRuns, null);
            assert.deepEqual(requests.slice(2), [overview + '/pipelines']);
            await page.loadTimings();
            assert.equal(requests[3], overview + '/pipeline-timings?pipeline_id=two%20%26%20more');
            assert.equal(page.timingsPartial, true);
            const run = page.timingRuns[0];
            assert.equal(page.runDevice(run.device_id), 'Den speaker');
            assert.equal(page.runDevice('other'), 'other');
            assert.equal(page.runDevice(null), 'Unknown device');
            const ts = '2026-01-02T03:04:05Z';
            assert.equal(page.runTime(ts), new Date(ts).toLocaleString());
            assert.equal(page.runTime(null), '—');
            assert.equal(page.duration(run.stt_ms), '0 ms');
            assert.equal(page.duration(run.intent_ms), '1.28 s');
            assert.equal(page.duration(run.tts_ms), '—');
            assert.deepEqual(page.afterSpeechEnd(run), ['—']);
            assert.deepEqual(page.afterSpeechEnd({ vad_to_stt_ms: null, vad_to_stream_ms: null, vad_to_tts_end_ms: null }), ['—']);
            assert.deepEqual(page.afterSpeechEnd({ vad_to_stt_ms: 0, vad_to_stream_ms: null, vad_to_tts_end_ms: 1500 }),
                             ['Transcript 0 ms', 'Stream release —', 'TTS end 1.50 s']);
            assert.deepEqual(page.afterSpeechEnd({ vad_to_stt_ms: 125, vad_to_stream_ms: 360, vad_to_tts_end_ms: 805 }),
                             ['Transcript 125 ms', 'Stream release 360 ms', 'TTS end 805 ms']);
            poll();
            assert.deepEqual(requests.slice(4), [overview]);
            page.selectPipeline('one');
            assert.equal(page.timingRuns, null);
            assert.equal(page.timingsPartial, false);
            assert.equal(requests.length, 5);
            page.destroy();
        })().catch(error => { console.error(error); process.exitCode = 1; });
        """,
    )


def test_assist_pipeline_timings_clear_stale_runs_and_recover_from_errors():
    _run_dashboard_script(
        "satellites.html",
        r"""
        const assert = require('node:assert/strict');
        const api = {};
        global.window = { dashboardApi: api };
        (async () => {
            const page = satellitesPage();
            const detail = 'Check Home Assistant administrator access.';
            api.json = async () => { throw { status: 503, detail }; };
            await page.loadPipelines();
            assert.equal(page.pipelineError, detail);
            assert.equal(page.loadingPipelines, false);
            api.json = async () => ({ pipelines: [] });
            await page.loadPipelines();
            assert.deepEqual(page.pipelines, []);
            assert.equal(page.pipelineId, '');
            assert.equal(page.pipelineError, '');
            api.json = async () => ({ pipelines: [{ id: 'a' }, { id: 'b' }], preferred_pipeline: null });
            await page.loadPipelines();
            assert.equal(page.pipelineId, 'a');
            let resolveOld;
            api.json = () => new Promise(resolve => { resolveOld = resolve; });
            const oldRequest = page.loadTimings();
            page.selectPipeline('b');
            page.selectPipeline('a');
            api.json = async () => ({ runs: [], partial: false });
            await page.loadTimings();
            resolveOld({ runs: [{ device_id: 'stale' }], partial: true });
            await oldRequest;
            assert.deepEqual(page.timingRuns, []);
            assert.equal(page.timingsPartial, false);
            api.json = async () => { throw new Error('offline'); };
            await page.loadTimings();
            assert.equal(page.timingRuns, null);
            assert.equal(page.loadingTimings, false);
            assert.match(page.pipelineError, /Home Assistant connection and administrator access/);
            page.selectPipeline('b');
            assert.equal(page.pipelineError, '');
        })().catch(error => { console.error(error); process.exitCode = 1; });
        """,
    )


def test_satellite_processing_time_handles_missing_partial_and_zero_samples():
    _run_dashboard_script(
        "satellites.html",
        r"""
        const assert = require('node:assert/strict');
        const page = satellitesPage();
        const timing = agenthub => page.agentHubTimingLine({ agenthub, turns: 100 });
        assert.equal(page.agentHubTimingLine(null), '');
        assert.equal(page.agentHubTimingLine({ turns: 10 }), '');
        assert.equal(timing(null), '');
        assert.equal(timing({ samples: 0, p50_ms: null, p95_ms: null }), '0 timing samples');
        assert.equal(timing({ samples: 1, p50_ms: 0, p95_ms: null }), 'Typical (P50) 0 ms · P95 — · 1 sample');
        assert.equal(timing({ samples: 7, p95_ms: 0 }), 'Typical (P50) — · P95 0 ms · 7 samples');
        assert.equal(timing({ samples: 9, p50_ms: 487.6, p95_ms: 1329 }),
                     'Typical (P50) 488 ms · P95 1.33 s · 9 samples');
        """,
    )


def test_dashboard_toast_dispatches_event_and_chart_color_token():
    _run_dashboard_asset(
        "utils.js",
        r"""
        const events = [];
        global.window = { dispatchEvent: event => events.push(event) };
        global.document = { documentElement: {} };
        global.getComputedStyle = () => ({ getPropertyValue: name => ({ '--teal': '#e2a84b' }[name] || '') });
        global.CustomEvent = class { constructor(type, options) { this.type = type; this.detail = options.detail; } };
        """,
        r"""
        const assert = require('node:assert/strict');
        window.toast('Saved', 'success');
        assert.equal(events.length, 1);
        assert.equal(events[0].type, 'dashboard-toast');
        assert.deepEqual(events[0].detail, { message: 'Saved', kind: 'success' });
        assert.equal(window.chartRgba('teal', 0.5), 'rgba(226, 168, 75, 0.5)');
        """,
    )


def test_command_palette_keyboard_navigation_and_search_reset():
    _run_dashboard_asset(
        "components.js",
        r"""
        const navigations = [];
        global.window = { location: { assign: url => navigations.push(url) } };
        global.document = { getElementById: () => null, addEventListener: () => {} };
        """,
        r"""
        const assert = require('node:assert/strict');
        const page = window.dashCommandPalette();
        let queryWatcher;
        page.$watch = (name, callback) => { assert.equal(name, 'query'); queryWatcher = callback; };
        page.init();
        page.allCommands = [
            { label: 'First', keywords: '', group: 'Page', action: 'navigate', href: '/first' },
            { label: 'Second', keywords: '', group: 'Page', action: 'navigate', href: '/second' }
        ];
        page.selectedIndex = 1;
        queryWatcher();
        assert.equal(page.selectedIndex, 0);
        page.open = true;
        page.onKeydown({ key: 'ArrowDown', preventDefault() {} });
        assert.equal(page.selectedIndex, 1);
        page.onKeydown({ key: 'Enter', preventDefault() {} });
        assert.deepEqual(navigations, ['/second']);
        assert.equal(page.open, false);
        """,
    )


def test_dashboard_alpine_initializers_run_once():
    templates = Path(__file__).parents[1] / "app/dashboard/templates"
    for template in templates.glob("*.html"):
        html = template.read_text(encoding="utf-8")
        # Alpine already calls the component's init() on mount.
        assert 'x-init="init()"' not in html, template.name
    assert 'x-data="calendarPage()" x-init="loadAll()"' not in (templates / "calendar.html").read_text(encoding="utf-8")


def test_cache_page_only_reports_success_and_refreshes_after_a_successful_flush():
    _run_dashboard_script(
        "cache.html",
        """
        const assert = require('node:assert/strict');
        const messages = [];
        global.dashParseJsonSafe = JSON.parse;
        global.confirm = () => true;
        global.toast = (...args) => messages.push(args);
        global.window = {dashboardApi: {json: async () => ({status: 'error', detail: 'Cache operation failed'})}};
        (async () => {
            const page = cachePage();
            let refreshes = 0;
            page.loadStats = page.loadEntries = () => refreshes++;
            await page.flushCache('routing');
            assert.deepEqual(messages, [['Cache operation failed', 'error']]);
            assert.equal(refreshes, 0);
            window.dashboardApi.json = async () => ({status: 'ok', flushed: 'all'});
            await page.flushCache(null);
            assert.deepEqual(messages[1], ['Flushed: all', 'success']);
            assert.equal(refreshes, 2);
        })().catch(err => { console.error(err); process.exitCode = 1; });
        """,
    )


def test_palette_cache_commands_use_confirmed_tier_requests():
    _run_dashboard_asset(
        "components.js",
        r"""
        const calls = [];
        global.document = {getElementById: () => null};
        global.window = {
            confirm: () => false,
            dashboardApi: {json: async (url, opts) => {
                calls.push([url, opts.method, JSON.parse(opts.body).tier]);
                return {status: 'error', detail: 'Rejected'};
            }},
            toast: (text, kind) => {if (text !== 'Rejected' || kind !== 'error') process.exitCode = 1;}
        };
        """,
        r"""
        const assert = require('node:assert/strict');
        const page = window.dashCommandPalette();
        page.buildCommands();
        const flush = page.allCommands.filter(c => c.action === 'flush');
        page.execute(flush[0]);
        assert.deepEqual(calls, []);
        window.confirm = () => true;
        flush.forEach(c => page.execute(c));
        assert.deepEqual(calls, [null, 'routing', 'action'].map(t => ['/api/admin/cache/flush', 'POST', t]));
        """,
    )


def test_dashboard_base_wires_toast_and_palette_events():
    template = (Path(__file__).parents[1] / "app/dashboard/templates/dashboard_base.html").read_text(encoding="utf-8")
    assert '@dashboard-toast.window="push($event.detail.message, $event.detail.kind)"' in template
    assert 'x-for="item in toasts"' in template
    assert 'x-text="item.message"' in template
    assert '@keydown="onKeydown($event)"' in template


def test_custom_provider_header_replacement_markup():
    template = (Path(__file__).parents[1] / "app/dashboard/templates/settings.html").read_text(encoding="utf-8")
    assert '<input type="checkbox" x-model="cp.replace_headers"> Replace stored headers on save' in template
    assert '<div class="custom-provider-headers" x-show="cp.replace_headers">' in template


def test_custom_provider_save_preserves_or_explicitly_replaces():
    _run_dashboard_script(
        "settings.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const calls = [];
            let fail = false;
            global.window = { dashboardApi: {
                json: async () => ({providers: {custom_openai: {configured: true, name: 'Synthetic', url: 'https://example.invalid/v1'}}}),
                request: async (url, options) => {
                    calls.push(JSON.parse(options.body));
                    if (fail) throw {detail: 'synthetic failure'};
                }
            }};
            const page = settingsPage();
            page.showProviderMessage = () => {};
            page.addCustomProvider();
            assert.equal(page.customProviders[0].replace_headers, false);
            await page.loadProviders(true);
            const cp = page.customProviders[0];
            assert.equal(cp.replace_headers, false);
            assert.equal(cp.api_key, '');
            assert.deepEqual(cp.headers, []);
            await page.saveCustomProvider(cp);
            assert.deepEqual(calls.at(-1), {name: 'Synthetic', base_url: 'https://example.invalid/v1'});
            cp.api_key = 'synthetic-key'; cp.replace_headers = true;
            cp.headers = [{key:'X-New',value:'new'}, {key:'incomplete',value:''}, {key:'',value:'ignored'}];
            await page.saveCustomProvider(cp);
            assert.equal(calls.at(-1).api_key, 'synthetic-key');
            assert.deepEqual(calls.at(-1).extra_headers, {'X-New':'new'});
            assert.equal(cp.api_key, ''); assert.equal(cp.replace_headers, false); assert.deepEqual(cp.headers, []);
            await page.saveCustomProvider(cp);
            assert.ok(!('api_key' in calls.at(-1))); assert.ok(!('extra_headers' in calls.at(-1)));
            cp.replace_headers = true; cp.headers = [{key:'incomplete',value:''}];
            await page.saveCustomProvider(cp);
            assert.deepEqual(calls.at(-1).extra_headers, {});
            cp.replace_headers = true; cp.headers = [{key:'draft',value:'retained'}];
            cp.replace_headers = false;
            await page.saveCustomProvider(cp);
            assert.ok(!('extra_headers' in calls.at(-1)));
            cp.api_key = 'retry-key'; cp.replace_headers = true; cp.headers = [{key:'retry',value:'value'}];
            fail = true;
            await page.saveCustomProvider(cp);
            assert.equal(cp.api_key, 'retry-key'); assert.equal(cp.replace_headers, true);
            assert.deepEqual(cp.headers, [{key:'retry',value:'value'}]);
            fail = false;
            await page.saveCustomProvider(cp);
            assert.deepEqual(calls.at(-1).extra_headers, {retry:'value'});
            assert.equal(cp.replace_headers, false);
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
    )


def test_chat_suggestion_only_fills_empty_composer():
    _run_dashboard_script(
        "chat.html",
        """
        const assert = require('node:assert/strict');
        const page = chatPage();
        let focused = 0;
        page.$nextTick = fn => fn();
        page.$refs = {composer: {focus: () => focused++}};
        page.sendMessage = () => { throw new Error('Suggestions must never submit'); };
        page.useSuggestion(page.suggestions[0]);
        assert.equal(page.input, page.suggestions[0]);
        assert.equal(focused, 1);
        assert.equal(page.messages.length, 0);
        page.input = 'My existing draft';
        page.useSuggestion(page.suggestions[1]);
        assert.equal(page.input, 'My existing draft');
        page.input = ' ';
        page.useSuggestion(page.suggestions[1]);
        assert.equal(page.input, ' ');
        page.input = '';
        page.streaming = true;
        page.useSuggestion(page.suggestions[1]);
        assert.equal(page.input, '');
        """,
    )


def test_model_catalog_memoizes_ok_results_and_never_throws():
    _run_dashboard_asset(
        "components.js",
        r"""
        const calls = [];
        let mode = 'ok';
        global.window = { dashboardApi: { json: async url => {
            calls.push(url);
            if (mode === 'throw') throw { detail: 'synthetic network failure' };
            if (mode === 'error') return { provider: 'anthropic', status: 'error', error_kind: 'auth', detail: 'bad key', models: [] };
            return { provider: 'anthropic', status: 'ok', cached: false, fetched_at: 'now',
                     models: [{ id: 'claude-haiku-4-5', name: 'Claude Haiku 4.5', model: 'anthropic/claude-haiku-4-5' }, { bogus: true },
                              { id: 'claude-haiku-4-5', name: 'Duplicate' }] };
        } } };
        global.document = { getElementById: () => null, addEventListener: () => {} };
        """,
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const catalog = window.dashModelCatalog;
            const first = await catalog.fetchModels('anthropic');
            assert.equal(first.status, 'ok');
            // Duplicate ids are dropped: pickers key options by id.
            assert.deepEqual(first.models.map(m => m.id), ['claude-haiku-4-5']);
            assert.equal(first.models[0].name, 'Claude Haiku 4.5');
            await catalog.fetchModels('anthropic');
            assert.equal(calls.length, 1);
            await catalog.fetchModels('anthropic', { refresh: true });
            assert.equal(calls.at(-1), '/api/admin/llm-providers/anthropic/models?refresh=true');
            catalog.invalidate('anthropic');
            mode = 'error';
            const failed = await catalog.fetchModels('anthropic');
            assert.equal(failed.status, 'error');
            assert.equal(failed.error_kind, 'auth');
            mode = 'throw';
            const thrown = await catalog.fetchModels('anthropic');
            assert.equal(thrown.status, 'error');
            assert.equal(thrown.detail, 'synthetic network failure');
            assert.equal(calls.length, 4);
            assert.ok(catalog.fallbackModels('anthropic').some(m => m.id === 'claude-opus-5-5'));
            assert.ok(!catalog.fallbackModels('anthropic').some(m => m.id.startsWith('claude-3')));
            assert.equal(catalog.placeholder('unknown'), 'model-name');
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
    )


def test_model_catalog_picker_options_label_stale_and_custom_entries():
    _run_dashboard_asset(
        "components.js",
        _COMPONENTS_PRELUDE,
        r"""
        const assert = require('node:assert/strict');
        const c = window.dashModelCatalog;
        const models = [{ id: 'claude-opus-5-5', name: 'Claude Opus 5.5' }, { id: 'llama3:latest', name: 'llama3:latest' }];
        assert.deepEqual(
            c.pickerOptions({ status: 'loading', models: [], provider: 'anthropic', name: 'x', custom: false }),
            [{ value: c.LOADING_MODEL, label: 'Loading models...', disabled: true, selected: true }]);
        const listed = c.pickerOptions({ status: 'ok', models, provider: 'anthropic', name: 'claude-opus-5-5', custom: false });
        assert.deepEqual(listed.map(o => o.label),
            ['Claude Opus 5.5 (claude-opus-5-5)', 'llama3:latest', 'Custom model...']);
        assert.deepEqual(listed.filter(o => o.selected).map(o => o.value), ['claude-opus-5-5']);
        const tagged = c.pickerOptions({ status: 'ok', models, provider: 'ollama', name: 'llama3', custom: false });
        assert.deepEqual(tagged.filter(o => o.selected).map(o => o.value), ['llama3:latest']);
        const custom = c.pickerOptions({ status: 'ok', models, provider: 'anthropic', name: 'claude-opus-5-5', custom: true });
        assert.deepEqual(custom.filter(o => o.selected).map(o => o.value), [c.CUSTOM_MODEL]);
        assert.equal(c.pickerValue({ status: 'ok', models, provider: 'ollama', name: 'llama3', custom: false }), 'llama3:latest');
        const stale = c.pickerOptions({ status: 'ok', models, provider: 'anthropic', name: 'old-model', custom: false });
        assert.deepEqual(stale[0], { value: 'old-model', label: 'old-model (not offered by provider)', disabled: false, selected: true });
        assert.equal(stale.filter(o => o.selected).length, 1);
        assert.equal(stale.at(-1).value, c.CUSTOM_MODEL);
        const empty = c.pickerOptions({ status: 'ok', models, provider: 'anthropic', name: '', custom: false });
        assert.equal(empty[0].value, '');
        assert.equal(empty[0].selected, true);
        assert.equal(c.pickerValue({ status: 'ok', models, provider: 'anthropic', name: 'old-model', custom: true }), c.CUSTOM_MODEL);
        const fallback = c.pickerOptions({ status: 'fallback', models: [], provider: 'anthropic', name: 'claude-opus-5-5', custom: false });
        assert.deepEqual(fallback.slice(0, -1).map(o => o.value), c.fallbackModels('anthropic').map(m => m.id));
        """,
    )


def test_agent_model_picker_selects_saved_model_and_keeps_stale_one():
    _run_dashboard_script(
        "agents.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const catalog = window.dashModelCatalog;
            let result = { status: 'ok', models: [{ id: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5' }] };
            catalog.fetchModels = async () => result;
            const page = agentsPage();
            const listed = page.prepareAgent({ agent_id: 'light agent', model: 'anthropic/claude-sonnet-5-5' });
            assert.equal(page.modelFieldId(listed), 'model-select-light_agent');
            const loading = page.loadProviderModels(listed, false);
            assert.deepEqual(page.modelOptions(listed).map(o => o.label), ['Loading models...']);
            assert.equal(listed._modelName, 'claude-sonnet-5-5');
            await loading;
            assert.equal(page.modelSelectValue(listed), 'claude-sonnet-5-5');
            assert.deepEqual(page.modelOptions(listed).map(o => o.label),
                ['Claude Sonnet 5.5 (claude-sonnet-5-5)', 'Custom model...']);
            assert.equal(page.modelStatusText(listed), '1 models from provider');
            assert.equal(page.isModelStale(listed), false);

            const agent = page.prepareAgent({ agent_id: 'light-agent', model: 'anthropic/claude-3-haiku-20240307' });
            await page.loadProviderModels(agent, false);
            assert.equal(page.modelOptions(agent)[0].label, 'claude-3-haiku-20240307 (not offered by provider)');
            assert.equal(page.modelSelectValue(agent), 'claude-3-haiku-20240307');
            assert.equal(agent.model, 'anthropic/claude-3-haiku-20240307');
            assert.equal(page.isModelStale(agent), true);
            page.selectModel(agent, 'claude-sonnet-5-5');
            assert.equal(agent.model, 'anthropic/claude-sonnet-5-5');
            assert.equal(page.isModelStale(agent), false);
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
        with_components=True,
    )


def test_agent_model_picker_custom_entry_saves_free_text():
    _run_dashboard_script(
        "agents.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const catalog = window.dashModelCatalog;
            catalog.fetchModels = async () => ({ status: 'ok', models: [{ id: 'claude-sonnet-5-5', name: 'claude-sonnet-5-5' }] });
            const page = agentsPage();
            const agent = page.prepareAgent({ agent_id: 'light-agent', model: 'anthropic/claude-sonnet-5-5' });
            await page.loadProviderModels(agent, false);
            assert.equal(agent._customModel, false);
            page.selectModel(agent, catalog.LOADING_MODEL);
            assert.equal(agent._customModel, false);
            page.selectModel(agent, catalog.CUSTOM_MODEL);
            assert.equal(agent._customModel, true);
            assert.equal(agent._modelName, 'claude-sonnet-5-5');
            assert.equal(page.modelSelectValue(agent), catalog.CUSTOM_MODEL);
            agent._modelName = 'my-finetune';
            page.updateModelString(agent, false);
            assert.equal(agent.model, 'anthropic/my-finetune');
            page.selectModel(agent, 'claude-sonnet-5-5');
            assert.equal(agent._customModel, false);
            assert.equal(agent.model, 'anthropic/claude-sonnet-5-5');
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
        with_components=True,
    )


def test_agent_model_picker_falls_back_to_defaults_on_error():
    _run_dashboard_script(
        "agents.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const catalog = window.dashModelCatalog;
            catalog.fetchModels = async () => ({ status: 'error', error_kind: 'auth', detail: 'bad key', models: [] });
            const page = agentsPage();
            const agent = page.prepareAgent({ agent_id: 'light-agent', model: 'anthropic/claude-3-haiku-20240307' });
            await page.loadProviderModels(agent, true);
            const values = page.modelOptions(agent).map(o => o.value);
            assert.equal(values[0], 'claude-3-haiku-20240307');
            assert.deepEqual(values.slice(1, -1), catalog.fallbackModels('anthropic').map(m => m.id));
            assert.equal(values.at(-1), catalog.CUSTOM_MODEL);
            assert.equal(page.modelSelectValue(agent), 'claude-3-haiku-20240307');
            assert.equal(page.isModelStale(agent), false);
            assert.equal(page.modelStatusText(agent), 'Could not load models: bad key, showing defaults');
            catalog.fetchModels = async () => ({ status: 'ok', models: [] });
            await page.loadProviderModels(agent, true);
            assert.equal(page.modelStatusText(agent), 'Could not load models: provider returned no models, showing defaults');
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
        with_components=True,
    )


def test_agent_model_picker_resets_only_on_user_provider_change():
    _run_dashboard_script(
        "agents.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const catalog = window.dashModelCatalog;
            catalog.fetchModels = async p => ({ status: 'ok', models: [{ id: p + '-model', name: p + '-model' }] });
            const page = agentsPage();
            const agent = page.prepareAgent({ agent_id: 'light-agent', model: 'groq/unlisted-model' });
            await page.loadProviderModels(agent, false);
            assert.equal(agent._modelName, 'unlisted-model');
            assert.equal(agent.model, 'groq/unlisted-model');
            page.selectModel(agent, catalog.CUSTOM_MODEL);
            agent._provider = 'anthropic';
            page.updateModelString(agent, true);
            await page.loadProviderModels(agent, false);
            assert.equal(agent._modelName, '');
            assert.equal(agent._customModel, false);
            assert.equal(agent.model, '');
            assert.equal(page.modelSelectValue(agent), '');
            assert.deepEqual(page.modelOptions(agent).map(o => o.value), ['', 'anthropic-model', catalog.CUSTOM_MODEL]);
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
        with_components=True,
    )


def test_agent_model_picker_treats_untagged_ollama_model_as_latest():
    _run_dashboard_script(
        "agents.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            window.dashModelCatalog.fetchModels = async () => ({ status: 'ok', models: [{ id: 'llama3:latest', name: 'llama3:latest' }] });
            const page = agentsPage();
            const agent = page.prepareAgent({ agent_id: 'light-agent', model: 'ollama/llama3' });
            await page.loadProviderModels(agent, false);
            assert.equal(page.isModelStale(agent), false);
            assert.equal(page.modelSelectValue(agent), 'llama3:latest');
            assert.equal(agent.model, 'ollama/llama3');
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
        with_components=True,
    )


def test_validator_model_picker_uses_select_and_custom_entry():
    _run_dashboard_script(
        "settings.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const catalog = window.dashModelCatalog;
            catalog.fetchModels = async () => ({ status: 'ok', models: [{ id: 'claude-haiku-5-5', name: 'Claude Haiku 5.5' }] });
            const page = settingsPage();
            page.s = { 'cache.validator.model': 'anthropic/retired-model' };
            page.validatorProvider = 'anthropic';
            page.validatorModelName = 'retired-model';
            page.savedValidatorProvider = 'anthropic';
            page.savedValidatorModelName = 'retired-model';
            await page.loadValidatorModels(false);
            assert.equal(page.validatorModelOptions()[0].label, 'retired-model (not offered by provider)');
            assert.equal(page.validatorModelSelectValue(), 'retired-model');
            assert.equal(page.isValidatorModelStale(), true);
            assert.equal(page.s['cache.validator.model'], 'anthropic/retired-model');
            page.selectValidatorModel('claude-haiku-5-5');
            assert.equal(page.s['cache.validator.model'], 'anthropic/claude-haiku-5-5');
            page.selectValidatorModel(catalog.CUSTOM_MODEL);
            assert.equal(page.validatorCustomModel, true);
            page.validatorModelName = 'my-validator';
            page.updateValidatorModel(false);
            assert.equal(page.s['cache.validator.model'], 'anthropic/my-validator');
            page.validatorProvider = 'groq';
            page.updateValidatorModel(true);
            assert.equal(page.validatorCustomModel, false);
            assert.equal(page.s['cache.validator.model'], '');
            catalog.fetchModels = async () => ({ status: 'error', detail: 'timeout', models: [] });
            await page.loadValidatorModels(true);
            assert.equal(page.validatorModelStatusText(), 'Could not load models: timeout, showing defaults');
            assert.deepEqual(page.validatorModelOptions().slice(1, -1).map(o => o.value),
                catalog.fallbackModels('groq').map(m => m.id));
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
        with_components=True,
    )


def test_custom_agent_model_override_picker_keeps_storage_format():
    _run_dashboard_script(
        "custom_agents.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const catalog = window.dashModelCatalog;
            catalog.fetchModels = async () => ({ status: 'ok', models: [{ id: 'claude-haiku-5-5', name: 'claude-haiku-5-5' }] });
            const page = customAgents();
            page.editAgent({ name: 'garden', model_override: 'anthropic/claude-haiku-5-5', intent_patterns: [] });
            await page.loadPickerModels(page.editPicker, false);
            assert.equal(page.pickerValue(page.editPicker), 'claude-haiku-5-5');
            assert.equal(page.pickerModelString(page.editPicker), 'anthropic/claude-haiku-5-5');
            page.selectPickerModel(page.editPicker, catalog.CUSTOM_MODEL);
            page.editPicker.modelName = 'free-text';
            assert.equal(page.pickerModelString(page.editPicker), 'anthropic/free-text');
            await page.setPickerProvider(page.editPicker, '');
            assert.equal(page.pickerModelString(page.editPicker), '');
            assert.equal(page.newPicker.provider, '');
            assert.equal(page.pickerModelString(page.newPicker), '');
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
        with_components=True,
    )


def test_provider_test_shows_detail_and_omits_default_custom_model():
    _run_dashboard_script(
        "settings.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const bodies = [];
            const invalidated = [];
            let response = { status: 'ok', detail: 'Connection OK, 14 models available.', model_count: 14 };
            global.window = {
                dashModelCatalog: { invalidate: p => invalidated.push(p) },
                dashboardApi: { json: async (url, options) => { bodies.push(JSON.parse(options.body)); return response; } }
            };
            const page = settingsPage();
            const messages = [];
            page.showProviderMessage = (msg, type) => messages.push([msg, type]);
            await page.testProvider('anthropic');
            assert.deepEqual(messages.at(-1), ['anthropic: Connection OK, 14 models available.', 'success']);
            assert.deepEqual(invalidated, ['anthropic']);
            response = { status: 'error', error_kind: 'auth', detail: 'Invalid API key' };
            await page.testProvider('groq');
            assert.deepEqual(messages.at(-1), ['groq (auth): Invalid API key', 'error']);
            assert.deepEqual(invalidated, ['anthropic']);
            const cp = {saved_url: 'https://a.invalid', base_url: 'https://a.invalid', api_key: '', model: ''};
            await page.testCustomProvider(cp);
            assert.ok(!('model' in bodies.at(-1)));
            await page.testCustomProvider({...cp, model: 'kimi-latest'});
            assert.equal(bodies.at(-1).model, 'custom_openai/kimi-latest');
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
    )


def test_provider_tests_require_saved_connections_and_restore_keyless_urls():
    _run_dashboard_script(
        "settings.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const tests = [];
            const providers = {
                ollama: {configured: true, url: 'http://local.invalid'},
                custom_openai: {configured: false, name: 'Local', url: 'https://a.invalid/v1'}
            };
            global.window = {dashboardApi: {
                json: async (url, opts) => {
                    if (!opts) return {providers};
                    tests.push(JSON.parse(opts.body));
                    return {status: 'ok'};
                },
                request: async () => {}
            }};
            const page = settingsPage();
            page.showProviderMessage = () => {};
            await page.loadProviders(true);
            assert.equal(page.providerKeys.ollama, providers.ollama.url);
            const cp = page.customProviders[0];
            assert.equal(cp.configured, false);
            assert.equal(cp.base_url, providers.custom_openai.url);
            await page.testCustomProvider(cp);
            await page.testProvider('ollama');
            assert.deepEqual(tests, [{provider: 'custom_openai'}, {provider: 'ollama', api_key: null}]);
            page.providerKeys.ollama = 'http://other.invalid';
            await page.testProvider('ollama');
            cp.replace_headers = true;
            await page.testCustomProvider(cp);
            cp.replace_headers = false;
            cp.api_key = 'new-key';
            await page.testCustomProvider(cp);
            cp.base_url = 'https://b.invalid/v1';
            await page.testCustomProvider(cp);
            assert.equal(tests.length, 2);
            assert.equal(page.customEndpointChanged(cp), true);
            await page.saveCustomProvider(cp);
            assert.equal(cp.configured, true);
            assert.equal(page.providerKeys.ollama, 'http://other.invalid');
            await page.testCustomProvider(cp);
            assert.deepEqual(tests[2], {provider: 'custom_openai'});
            cp.base_url += '/';
            assert.equal(page.customEndpointChanged(cp), false);
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """,
    )


def test_agent_filter_matches_identity_description_and_resets():
    _run_dashboard_script(
        "agents.html",
        """
        const assert = require('node:assert/strict');
        const page = agentsPage();
        page.agents = [
            {agent_id: 'light-agent', description: 'Controls room lights'},
            {agent_id: 'weather-agent', description: 'Forecast and temperature'},
            {agent_id: 'custom-agent', description: null}
        ];
        page.search = ' LIGHT ';
        assert.deepEqual(page.filteredAgents.map(a => a.agent_id), ['light-agent']);
        page.search = 'TEMPERATURE';
        assert.equal(page.filteredAgents[0].agent_id, 'weather-agent');
        page.search = 'not-present';
        assert.equal(page.filteredAgents.length, 0);
        page.search = '';
        assert.equal(page.filteredAgents.length, 3);
        assert.equal(page.agents.length, 3);
        """,
    )


def test_overview_charts_preserve_counts_on_refresh():
    _run_dashboard_script(
        "overview.html",
        """
        const assert = require('node:assert/strict');
        global.document = {getElementById: id => id};
        global.chartRgba = name => name;
        global.chartColors = () => ({text: '#fff'});
        global.dashChartOptions = () => ({});
        global.Chart = function(ctx, config) {
            Object.assign(this, config);
            this.update = () => {};
        };
        const page = overviewPage();
        page.data = {request_trend: {labels: [], data: []}, agent_distribution: [],
            cache_tier: {routing_hits: 4, action_hits: 2, misses: 3}};
        page.initCharts();
        assert.equal(page.agentDistChart.type, 'bar');
        assert.equal(page.agentDistChart.options.indexAxis, 'y');
        assert.deepEqual(page.cacheTierChart.data.datasets.map(d => d.data[0]), [4,2,3]);
        page.data.agent_distribution = [{agent_id: 'light-agent', request_count: 7}];
        page.data.cache_tier = {routing_hits: 5, action_hits: 3, misses: 1};
        page.updateCharts();
        assert.deepEqual(page.agentDistChart.data.labels, ['light-agent']);
        assert.deepEqual(page.agentDistChart.data.datasets[0].data, [7]);
        assert.deepEqual(page.cacheTierChart.data.datasets.map(d => d.data[0]), [5,3,1]);
        page.data.agent_distribution = [];
        page.updateCharts();
        assert.deepEqual(page.agentDistChart.data.datasets[0].data, []);
        """,
    )


# ===================================================================
# Voice profiles page
# ===================================================================


@pytest.mark.integration
class TestVoiceProfilesPage:
    async def test_voice_profiles_page_requires_auth(self, no_session_client: httpx.AsyncClient):
        resp = await no_session_client.get("/dashboard/voice-profiles")
        assert resp.status_code == 303
        assert "/dashboard/login" in resp.headers.get("location", "")

    async def test_voice_profiles_page_renders(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/voice-profiles")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        html = resp.text
        assert 'x-data="voiceProfilesPage()"' in html
        assert "/dashboard/static/css/pages/voice_profiles.css" in html
        assert "window.dashboardApi.json('/api/admin/voice/status')" in html
        assert "Only this person speaks to a satellite now" in html
        assert "HA-AgentHub STT" in html
        assert "clearInterval(this.refreshInterval)" in html
        assert 'aria-labelledby="voice-enroll-modal-title"' in html
        # Enrollment is blocked in the UI while the feature is disabled.
        assert '@click="openEnroll(p)" :disabled="!status.enabled"' in html
        assert "Enable speaker identification to enroll" in html
        assert ':disabled="submitting || !status.enabled"' in html
        # Recent results show identification timing.
        assert 'x-text="fmtMs(r.compute_ms)"' in html
        assert 'x-text="fmtMs(r.latency_ms)"' in html
        # Unknown turns show the nearest profile only as a separate candidate column.
        assert 'x-text="nearestCandidate(r)"' in html
        assert 'x-text="allScores(r)"' in html
        assert 'x-text="speechLabel(r)"' in html
        # Per-sample management and the enrollment guard setting.
        assert "'/api/admin/voice/profiles/' + profileId + '/samples'" in html
        assert '@click="deleteSample(p, sample)"' in html
        assert "voice.speaker_id.enroll_min_similarity" in html
        # Pre-VAD samples are flagged; the banner warns when silence trimming is unavailable.
        assert "sample.pre_vad" in html and "Recorded before silence trimming" in html
        assert "status.vad_state === 'failed'" in html
        # Recorded turns: playback, assignment with guard override, filters and the opt-in hint.
        assert "'/api/admin/voice/turns?' + this.turnsQuery()" in html
        assert 'controls preload="none" :src="turnAudioUrl(t)"' in html
        assert '@click="assignTurn(t, true)"' in html and "Assign anyway" in html
        assert '@click="deleteAllTurns()"' in html
        assert "voice.speaker_id.keep_audio" in html and "voice.speaker_id.audio_retention_days" in html
        assert "Recording is off" in html
        assert "no audio is kept" not in html
        # Only an open sample list is reloaded, also after the enrollment ended.
        assert "var target = current || previous;" in html and "entry && entry.open" in html
        assert "r.status !== 'unknown'" in html
        # Enrollment defaults (10 samples, 600 s) and the outlier-replacement note.
        assert "var VOICE_ENROLL_DEFAULTS = { samples: 10, timeout_s: 600 };" in html
        assert "samples: 5, timeout_s: 300" not in html
        assert 'x-text="replacedLabel(status.enrollment)"' in html

    async def test_sidebar_contains_voice_profiles_entry(self, dashboard_client: httpx.AsyncClient):
        resp = await dashboard_client.get("/dashboard/persons")
        html = resp.text
        assert 'href="/dashboard/voice-profiles"' in html
        assert "Voice Profiles" in html
        persons_idx = html.find('href="/dashboard/persons"')
        voice_idx = html.find('href="/dashboard/voice-profiles"')
        assert -1 < persons_idx < voice_idx

    def test_nav_config_places_voice_profiles_in_domain_data(self):
        from app.dashboard.nav_config import NAV_GROUPS

        domain = next(group for group in NAV_GROUPS if group["key"] == "domain_data")
        keys = [item["key"] for item in domain["items"]]
        assert "voice_profiles" in keys
        assert keys.index("voice_profiles") == keys.index("persons") + 1


def test_voice_profiles_page_script_behavior():
    _run_dashboard_script(
        "voice_profiles.html",
        r"""
        const assert = require('node:assert/strict');
        (async () => {
            const calls = [];
            const toasts = [];
            let status = {enabled: true, engine: 'ready', enrollment: null, recent: []};
            let profileLoads = 0;
            global.window = {
                toast: (message, kind) => { toasts.push({message, kind}); },
                dashboardApi: {
                    json: async (url, options) => {
                        calls.push({url, options});
                        if (url === '/api/admin/voice/status') return status;
                        if (url === '/api/admin/voice/profiles') { profileLoads += 1; return []; }
                        if (url.endsWith('/enroll')) {
                            const err = new Error('Speaker identification is disabled');
                            err.status = 409;
                            err.detail = 'Speaker identification is disabled';
                            throw err;
                        }
                        return {};
                    },
                    request: async (url, options) => { calls.push({url, options}); },
                    safeJson: async () => [],
                },
            };
            const page = voiceProfilesPage();
            assert.equal(page.fmt2(0.5), '0.50');
            assert.equal(page.fmt2(null), '-');
            assert.equal(page.fmtMs(12.34), '12.3 ms');
            assert.equal(page.fmtMs(0), '0.0 ms');
            assert.equal(page.fmtMs(null), '-');
            page.now = Date.parse('2026-01-01T00:00:00Z');
            assert.equal(page.countdown('2026-01-01T00:02:05Z'), '2:05');
            assert.equal(page.countdown('2025-12-31T23:59:00Z'), '0:00');
            assert.equal(page.engineBadge('loading'), 'badge-yellow');
            assert.equal(page.resultBadge('identified'), 'badge-green');

            // Enrollment start and progress reload profiles (sample counts).
            await page.loadStatus();
            assert.equal(profileLoads, 0);
            status = {...status, enrollment: {profile_id: 1, name: 'Laura', remaining: 3, expires_at: '2026-01-01T00:05:00Z'}};
            await page.loadStatus();
            assert.equal(profileLoads, 1);
            await page.loadStatus();
            assert.equal(profileLoads, 1);
            // A replaced outlier keeps ``remaining`` but deletes a sample: reload the profiles.
            status = {...status, enrollment: {...status.enrollment, replaced: 1, last_replaced: {sample_id: 4, score: 0.31}}};
            await page.loadStatus();
            assert.equal(profileLoads, 2);
            assert.equal(page.replacedLabel(status.enrollment), '1 outlier replaced - keep speaking');
            assert.equal(page.replacedLabel({replaced: 2}), '2 outliers replaced - keep speaking');
            assert.equal(page.replacedLabel({replaced: 0}), '');
            status = {...status, enrollment: null};
            await page.loadStatus();
            assert.equal(profileLoads, 3);

            // The enroll dialog starts with the defaults (10 samples, 600 s).
            assert.deepEqual(page.enrollForm, {samples: 10, timeout_s: 600});
            page.enrollForm = {samples: 2, timeout_s: 30};
            page.openEnroll({id: 7, name: 'Laura'});
            assert.deepEqual(page.enrollForm, {samples: 10, timeout_s: 600});
            page.enrollTarget = null;

            // Numeric settings are saved together; the enable toggle is saved on its own.
            page.s = {'voice.speaker_id.enabled': true, 'voice.speaker_id.threshold': 0.6};
            await page.saveSettings();
            const put = calls.find(c => c.url === '/api/admin/settings');
            assert.deepEqual(JSON.parse(put.options.body), {items: {'voice.speaker_id.threshold': 0.6}});

            // A rejected enrollment (409: feature disabled) surfaces the API detail as an error toast.
            page.enrollTarget = {id: 7, name: 'Laura'};
            page.enrollForm = {samples: 3, timeout_s: 120};
            await page.submitEnroll();
            assert.deepEqual(toasts.at(-1), {message: 'Speaker identification is disabled', kind: 'error'});
            assert.equal(page.enrollTarget.id, 7);
            assert.equal(page.submitting, false);
        })().catch(err => { console.error(err); process.exit(1); });
        """,
    )
