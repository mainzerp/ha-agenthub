"""Verify validator fallback and persistence across provider and storage failures."""

import asyncio
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.cache import cache_validator
from app.cache.cache_manager import CacheManager
from app.cache.cache_validator import ActionCacheValidator
from app.cache.sqlite_cache_store import SqliteCacheStore
from app.db.repository import CacheValidatorAuditRepository, SettingsRepository
from app.models.cache import CachedAction


@pytest.fixture
async def scan(db_repository, tmp_path):
    with closing(SqliteCacheStore(str(tmp_path / "cache.db"))) as store:
        manager = CacheManager(store)
        manager.action_cache.store(
            query_text="desk light on",
            agent_id="light-agent",
            cached_action=CachedAction(service="light/turn_on", entity_id="light.desk"),
            response_text="Desk is now off.",
        )
        await SettingsRepository.set("cache.validator.model", "test")
        await SettingsRepository.set("cache.validator.enabled", "true")
        llm = SimpleNamespace(complete=AsyncMock())
        ha = SimpleNamespace(get_state=AsyncMock(return_value={"attributes": {"friendly_name": "Desk lamp"}}))
        index = SimpleNamespace(get_by_id_async=AsyncMock(side_effect=RuntimeError("Index offline")))
        validator = ActionCacheValidator(manager.action_cache, manager, index, ha, llm)
        yield SimpleNamespace(manager=manager, validator=validator, llm=llm, ha=ha)


async def test_empty_batch_retries_individually_and_persists_correction_with_safe_defaults(scan):
    await SettingsRepository.set("cache.validator.temperature", "invalid")
    await SettingsRepository.set("cache.validator.max_tokens", "invalid")
    scan.llm.complete.side_effect = ["", "correct_response", "Desk lamp is on."]
    result = await scan.validator.run_once()
    assert result["corrected"] == result["scanned"] == 1
    assert result["errors"] == result["deleted"] == 0
    attempts = scan.llm.complete.await_args_list
    assert [attempt.kwargs["temperature"] for attempt in attempts] == [0.2, 0.2, 0.2]
    assert [attempt.kwargs["max_tokens"] for attempt in attempts] == [16, 32, 1024]
    scan.ha.get_state.assert_awaited_once_with("light.desk")
    assert "Desk lamp" in attempts[-1].kwargs["messages"][0]["content"]
    (row,) = scan.manager.iter_action_entries()
    assert row.response_text == row.original_response_text == "Desk lamp is on."
    assert row.validated_at
    (history,) = await scan.validator.get_history()
    audit, count = await CacheValidatorAuditRepository.list_for_run(history["id"])
    assert count == 1 and audit[0]["verdict"] == "correct_response"
    assert audit[0]["old_response_text"] == "Desk is now off."
    assert audit[0]["new_response_text"] == row.response_text
    assert (await scan.validator.run_once())["scanned"] == 0
    assert scan.llm.complete.await_count == 3


async def test_invalidated_entry_stays_deleted_when_audit_and_pruning_fail(scan, monkeypatch):
    scan.llm.complete.return_value = '["invalidate"]'
    fail = AsyncMock(side_effect=RuntimeError("Audit unavailable"))
    monkeypatch.setattr(CacheValidatorAuditRepository, "insert_entry", fail)
    monkeypatch.setattr(CacheValidatorAuditRepository, "cleanup_old", fail)
    result = await scan.validator.run_once()
    assert result["deleted"] == 1 and scan.manager.action_cache.count() == 0
    assert fail.await_count == 2
    (history,) = await scan.validator.get_history()
    assert history["deleted"] == 1
    assert history["finished_at"] == result["finished_at"]


async def test_scan_read_failure_does_not_start_or_mutate_a_validation_run(scan, monkeypatch):
    monkeypatch.setattr(SettingsRepository, "get_value", AsyncMock(side_effect=RuntimeError("Settings unavailable")))
    monkeypatch.setattr(scan.manager, "iter_action_entries", Mock(side_effect=RuntimeError("Cache unavailable")))
    result = await scan.validator.run_once()
    assert result == {"scanned": 0, "inconsistent": 0, "corrected": 0, "deleted": 0, "errors": 1}
    assert await scan.validator.get_history() == []
    assert scan.manager.action_cache.count() == 1
    scan.llm.complete.assert_not_awaited()


async def test_periodic_scan_rechecks_zero_interval_and_reverts_invalid_value_to_hourly(scan, monkeypatch):
    delay = AsyncMock(side_effect=[None, asyncio.CancelledError()])
    monkeypatch.setattr(cache_validator, "asyncio", SimpleNamespace(sleep=delay, CancelledError=asyncio.CancelledError))
    monkeypatch.setattr(SettingsRepository, "get_value", AsyncMock(side_effect=["true", "0", "true", "invalid"]))
    run = AsyncMock()
    monkeypatch.setattr(scan.validator, "run_once", run)
    with pytest.raises(asyncio.CancelledError):
        await scan.validator.run_periodic()
    assert delay.await_args_list == [call(60), call(3600)]
    run.assert_awaited_once()


@pytest.mark.parametrize("lookup", ["sync", "missing"])
async def test_confirmation_falls_back_to_available_name_when_regeneration_fails(scan, lookup):
    if lookup == "sync":
        scan.validator._entity_index = SimpleNamespace(get_by_id=lambda _: SimpleNamespace(name="Office light"))
    else:
        scan.validator._entity_index = None
        scan.ha.get_state.side_effect = RuntimeError("HA offline")
    scan.llm.complete.side_effect = ['["correct_response"]', RuntimeError("Provider unavailable")]
    assert (await scan.validator.run_once())["corrected"] == 1
    (row,) = scan.manager.iter_action_entries()
    expected = "Office light" if lookup == "sync" else "light.desk"
    assert expected in row.response_text
    assert "now on" in row.response_text
