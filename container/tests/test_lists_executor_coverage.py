"""Todo list resolution, partial changes, and per-item retry boundaries."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.agents import lists_executor as lists

_LIST = "todo.shopping"
_ENTRY = SimpleNamespace(entity_id=_LIST, friendly_name="Shopping")
_MILK = {"summary": "Milk", "uid": "item-1"}
_READ = call("todo", "get_items", _LIST, {}, return_response=True)


@pytest.fixture
def todo(monkeypatch):
    index = SimpleNamespace(list_entries=Mock(return_value=[_ENTRY, SimpleNamespace(entity_id="calendar.home")]))
    visible = AsyncMock(return_value=[_ENTRY])
    monkeypatch.setattr(lists, "filter_visible_results", visible)
    ha = AsyncMock()

    async def execute(name, item="", target=None):
        return await lists.execute_lists_action(
            {"action": name, "parameters": {"item": item, "list": target}}, ha, index, None
        )

    return SimpleNamespace(index=index, ha=ha, execute=execute, visible=visible)


@pytest.mark.parametrize("stage", ["index", "visibility", "resolver"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_lookup_faults_hide_all_targets_and_never_mutate_a_list(todo, monkeypatch, stage, cancel):
    resolve = AsyncMock()
    monkeypatch.setattr(lists, "resolve_entity_deterministic_first", resolve)
    failing = {"index": todo.index.list_entries, "visibility": todo.visible, "resolver": resolve}[stage]
    failing.side_effect = asyncio.CancelledError if cancel else OSError("offline")
    request = todo.execute("complete_item", "Milk", target="Shopping" if stage == "resolver" else None)
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await request
    else:
        result = await request
        assert not result["success"] and result["cacheable"] is False
    todo.ha.call_service.assert_not_awaited()


async def test_explicit_list_overrides_entity_and_rejects_a_non_todo_match(todo, monkeypatch):
    resolve = AsyncMock(
        return_value={"entity_id": "calendar.shopping", "friendly_name": "Shopping", "metadata": {}, "speech": None}
    )
    monkeypatch.setattr(lists, "resolve_entity_deterministic_first", resolve)
    result = await lists.execute_lists_action(
        {"action": "remove_item", "entity": "Other", "parameters": {"list": "Shopping", "item": "Milk"}},
        todo.ha,
        todo.index,
        None,
    )
    resolve.assert_awaited_once_with("Shopping", todo.index, None, "lists-agent", allowed_domains={"todo"})
    assert not result["success"] and "Shopping" in result["speech"]
    todo.ha.call_service.assert_not_awaited()


async def test_single_list_resolution_only_includes_visible_todo_entries(todo):
    target = await lists._resolve_todo_entity({}, todo.ha, todo.index, None, None)
    assert target == (_LIST, "Shopping", None)
    todo.visible.assert_awaited_once_with("lists-agent", [_ENTRY], todo.index)
    todo.visible.return_value = []
    entity, name, error = await lists._resolve_todo_entity({}, todo.ha, todo.index, None, None)
    assert entity is None and name is None and "No todo list" in error


@pytest.mark.parametrize("response", [{"response": {_LIST: {"items": [_MILK]}}}, {"result": {"items": [_MILK]}}])
async def test_normalizes_todo_service_envelopes(todo, response):
    todo.ha.call_service.return_value = response
    result = await todo.execute("list_items")
    assert result["metadata"]["items"] == [_MILK]
    assert todo.ha.call_service.await_args_list == [_READ]


@pytest.mark.parametrize("action", ["list_items", "remove_item", "complete_item", "clear_completed"])
@pytest.mark.parametrize(
    "response",
    [
        None,
        {"result": {"items": "unknown"}},
        OSError("offline"),
        {"response": None},
        {"todo.other": {"items": [_MILK]}},
        {_LIST: {"items": [None]}},
        {"changed_states": []},
    ],
)
async def test_failed_reads_are_never_reported_as_empty_and_cannot_trigger_writes(todo, response, action):
    todo.ha.call_service.side_effect = [response]
    result = await todo.execute(action, "Milk")
    assert not result["success"] and result["cacheable"] is False
    assert "read" in result["speech"].lower()
    assert todo.ha.call_service.await_args_list == [_READ]


@pytest.mark.parametrize("partial", [False, True])
async def test_batch_add_reports_partial_and_total_failure(todo, partial):
    todo.ha.call_service.side_effect = [OSError("offline"), None if partial else OSError("offline")]
    result = await todo.execute("add_item", "Milk, , Bread")
    assert result["success"] is partial and not result["cacheable"]
    if partial:
        assert "Added Bread" in result["speech"] and "Could not add Milk" in result["speech"]
    else:
        assert "Failed to add" in result["speech"]
    assert todo.ha.call_service.await_args_list == [
        call("todo", "add_item", _LIST, {"item": item}) for item in ("Milk", "Bread")
    ]


@pytest.mark.parametrize("action", ["complete_item", "remove_item"])
async def test_batch_reports_uid_retry_failure_missing_item_and_ambiguous_match(todo, action):
    items = [_MILK, {"summary": "Bread"}, *[{"summary": f"Juice {n}"} for n in range(6)]]
    todo.ha.call_service.side_effect = [{_LIST: {"items": items}}, OSError("uid unsupported"), OSError("offline"), None]
    result = await todo.execute(action, "Milk, Bread, Sugar, Juice")
    assert result["voice_followup"] and result["success"] and not result["cacheable"]
    assert result["metadata"]["resolution_path"] == "item_ambiguous"
    assert all(text in result["speech"] for text in ("Milk", "Bread", "Could not find Sugar", "Juice 0", "and 2 more"))
    assert "Juice 5" not in result["speech"]
    service = "update_item" if action == "complete_item" else "remove_item"
    extra = {"status": "completed"} if action == "complete_item" else {}
    writes = [call("todo", service, _LIST, {"item": identifier, **extra}) for identifier in ("item-1", "Milk", "Bread")]
    assert todo.ha.call_service.await_args_list == [_READ, *writes]


async def test_clear_completed_retries_summary_once_and_skips_open_items(todo):
    items = [{**_MILK, "status": "completed"}, {"summary": "Bread", "status": "completed"}, {"summary": "Salt"}]
    todo.ha.call_service.side_effect = [{_LIST: {"items": items}}, OSError("uid unsupported"), None, OSError("offline")]
    result = await todo.execute("clear_completed")
    assert result["success"] and "Cleared 1" in result["speech"] and "Could not remove 1" in result["speech"]
    assert [c.args[3]["item"] for c in todo.ha.call_service.await_args_list[1:]] == ["item-1", "Milk", "Bread"]


@pytest.mark.parametrize("action", ["add_item", "list_items", "complete_item"])
async def test_cancellation_stops_retries_and_remaining_batch(todo, action):
    responses = [{_LIST: {"items": [_MILK]}}] if action == "complete_item" else []
    todo.ha.call_service.side_effect = [*responses, asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        await todo.execute(action, "Milk, Bread")
    assert todo.ha.call_service.await_count == len(responses) + 1
