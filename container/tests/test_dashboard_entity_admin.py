"""Visibility editor and entity-index diagnostics with isolated HA snapshots."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from app.api.routes import entity_index_api as index
from app.api.routes import entity_visibility_api as visibility
from app.security.auth import require_admin_session


@pytest.fixture
def app(db_repository, monkeypatch):
    app = FastAPI()
    app.include_router(index.router)
    app.include_router(visibility.router)
    app.include_router(visibility.entities_router)
    app.dependency_overrides[require_admin_session] = lambda: {"admin": True}
    app.state.ha_client = AsyncMock()
    app.state.entity_index = Mock()
    monkeypatch.setattr(index, "ensure_setup_runtime_initialized", AsyncMock())
    return app


@pytest.fixture
async def admin(app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver/api/admin/"
    ) as client:
        yield client


async def test_visibility_rules_roundtrip_and_rejected_edit_preserves_existing_rules(admin):
    path = "entity-visibility/light-agent"
    other_rules = (await admin.get("entity-visibility/cover-agent")).json()
    rule = {"rule_type": "area_exclude", "rule_value": "office"}
    assert (await admin.put(path, json={"rules": [rule]})).json()["rules_count"] == 1
    assert (await admin.put(path, json={"rules": [dict(rule, rule_type="invalid")]})).status_code == 422
    (saved,) = (await admin.get(path)).json()
    assert {field: saved[field] for field in rule} == rule
    assert (await admin.get("entity-visibility/cover-agent")).json() == other_rules


async def test_editor_groups_domains_and_sorts_areas_and_entities(app, admin):
    app.state.ha_client.get_states.return_value = [
        {"entity_id": "sensor.room"},
        {"entity_id": "light.desk", "attributes": {"area_id": "office", "friendly_name": "Desk"}},
        {"entity_id": "light.bookcase", "attributes": {"area_id": "office"}},
        {"entity_id": "light.bed", "attributes": {"area_id": "bedroom"}},
    ]
    light, sensor = (await admin.get("entities")).json()["domains"]
    assert [light["name"], sensor["name"]] == ["light", "sensor"]
    assert [area["name"] for area in light["areas"]] == ["bedroom", "office"]
    assert light["areas"][1]["entities"] == [
        {"entity_id": "light.bookcase", "friendly_name": "light.bookcase"},
        {"entity_id": "light.desk", "friendly_name": "Desk"},
    ]
    assert sensor["areas"][0]["name"] == "unassigned"


async def test_unavailable_ha_never_clears_the_index_or_returns_an_old_entity_list(app, admin, monkeypatch):
    sync = AsyncMock()
    monkeypatch.setattr(index, "sync_entity_snapshot", sync)
    monkeypatch.setattr(index, "build_entity_snapshot", AsyncMock(side_effect=OSError))
    app.state.ha_client.get_states.side_effect = OSError
    for client in (app.state.ha_client, None):
        app.state.ha_client = client
        assert (await admin.get("entities")).json() == {"domains": []}
        assert (await admin.post("entity-index/refresh")).json()["status"] == "error"
    sync.assert_not_awaited()


async def test_stats_combine_live_embedding_status_and_domain_counts_and_report_failed_reads(app, admin, monkeypatch):
    monkeypatch.setattr(index, "get_embedding_info", AsyncMock(return_value={"model": "base", "ready": False}))
    monkeypatch.setattr(index.SettingsRepository, "get_value", AsyncMock(return_value="15"))
    store = app.state.entity_index._store
    store.get.return_value = {"metadatas": [{"domain": "light"}, {}, {"domain": "light"}]}
    app.state.entity_index.get_stats.return_value = {
        "count": 3,
        "sync": {"updated": 1},
        "embedding_status": {"ready": True},
    }
    stats = (await admin.get("entity-index/stats")).json()
    assert stats["domains"] == {"light": 2, "unknown": 1}
    assert stats["embedding"] == {"model": "base", "ready": True}
    assert stats["sync"] == {"updated": 1} and stats["sync_interval_minutes"] == 15
    store.get.side_effect = OSError("private detail")
    assert (await admin.get("entity-index/stats")).json() == {
        "count": 0,
        "error": "Failed to get entity index stats",
        "embedding": None,
        "sync": {},
    }


def test_preview_counts_never_include_unrequested_domains_on_fallback():
    entity_index = Mock()
    data = {"metadatas": [{"domain": "light"}, {"domain": "sensor"}, None]}
    entity_index._store.get.side_effect = [NotImplementedError, data, OSError, OSError]
    domains = ("light", "cover")
    assert index._count_allowed_domain_entries(entity_index, domains) == {"light": 1, "cover": 0}
    assert index._count_allowed_domain_entries(entity_index, domains) == {"light": 0, "cover": 0}
    assert index._count_allowed_domain_entries(None, domains) == {"light": 0, "cover": 0}
    assert index._count_allowed_domain_entries(entity_index, ()) == {}


def test_preview_only_shows_an_extra_name_when_ha_and_index_differ():
    entry = SimpleNamespace(ha_friendly_name="Kitchen lamp", friendly_name="Lamp")
    assert index._differing_ha_name(entry) == "Kitchen lamp"
    entry.friendly_name = entry.ha_friendly_name
    assert index._differing_ha_name(entry) is None
