"""Provider retries, streaming cleanup and tool execution boundaries."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import httpx
import openai
import pytest

from app.llm import client, model_catalog

_AGENT = "general-agent"
_TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]


class _ProviderTimeoutError(Exception):
    pass


@pytest.fixture
def provider(monkeypatch):
    send = AsyncMock()
    row = {"agent_id": _AGENT, "model": "openai/example", "max_tokens": 128}
    monkeypatch.setattr(client.AgentConfigRepository, "get", AsyncMock(return_value=row))
    monkeypatch.setattr(client, "resolve_provider_params", AsyncMock(return_value={}))
    monkeypatch.setattr(client, "LiteLLMTimeout", _ProviderTimeoutError)
    monkeypatch.setattr(client.litellm, "acompletion", send)
    monkeypatch.setattr(client, "_sleep_timed", AsyncMock(return_value=0.0))
    return send


def _tool(index, name="lookup", arguments="{}"):
    return SimpleNamespace(index=index, id=f"id_{index}", function=SimpleNamespace(name=name, arguments=arguments))


def _response(content="done", calls=None, finish="stop"):
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, delta=message, finish_reason=finish)])


async def _stream(reply):
    yield reply


def _reply(stream, *args, **kwargs):
    response = _response(*args, **kwargs)
    return _stream(response) if stream else response


async def _run_tools(stream, executor, tools=_TOOLS, **kwargs):
    if stream:
        return "".join(
            [piece async for piece in client.complete_with_tools_stream(_AGENT, [], tools, executor, **kwargs)]
        )
    return await client.complete_with_tools(_AGENT, [], tools, executor, **kwargs)


@pytest.mark.parametrize("method", ["stream", "tools", "tools_stream"])
@pytest.mark.parametrize("config,expected", [(None, "No config found"), ({"agent_id": _AGENT}, "No model configured")])
async def test_missing_config_stops_before_provider_and_tools(provider, method, config, expected):
    client.AgentConfigRepository.get.return_value = config
    executor = AsyncMock()
    with pytest.raises(ValueError, match=expected):
        if method == "stream":
            await anext(client.complete_stream(_AGENT, []))
        else:
            await _run_tools(method == "tools_stream", executor)
    provider.assert_not_awaited()
    executor.assert_not_awaited()


async def test_structured_response_format_survives_retry_and_deadline_reclamps_timeout(provider, monkeypatch):
    error = RuntimeError()
    error.status_code = "503"
    error.headers = {"Retry-After": "not a number"}
    provider.side_effect = [error, _response('{"ok":true}')]
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=clock, perf_counter=time.perf_counter))

    async def backoff(span, delay):
        clock.return_value += 1

    monkeypatch.setattr(client, "_sleep_before_retry", backoff)
    fmt = {"type": "json_object"}
    assert await client.complete(_AGENT, [], deadline=14.0, response_format=fmt) == '{"ok":true}'
    assert [attempt.kwargs["timeout"] for attempt in provider.await_args_list] == [4.0, 3.0]
    for attempt in provider.await_args_list:
        assert attempt.kwargs["response_format"] == fmt
        assert attempt.kwargs["drop_params"] is True


def test_unreadable_retry_hint_uses_response_headers_and_respects_cap():
    exc = RuntimeError()
    exc.status_code = 429
    exc.headers = Mock()
    exc.headers.get.side_effect = ValueError
    exc.response = SimpleNamespace(headers={"retry-after": "60"})
    assert client._transient_retry_delay(exc, 0, None) is None
    exc.headers = {}
    assert client._transient_retry_delay(exc, 0, None) is None


def test_network_retry_policy_distinguishes_sdk_failures_and_timeouts():
    request = httpx.Request("POST", "https://llm.invalid")
    assert client._is_transient_provider_error(openai.APIConnectionError(request=request))
    assert client._is_transient_provider_error(aiohttp.ClientConnectionError("offline"))
    assert not client._is_transient_provider_error(openai.APITimeoutError(request=request))
    assert not client._is_transient_provider_error(client.LLMError("empty"))


@pytest.mark.parametrize("retry", [False, True])
async def test_missing_choices_never_become_an_answer(provider, retry):
    provider.side_effect = ([_response("")] if retry else []) + [SimpleNamespace(choices=[])]
    with pytest.raises(client.LLMError, match="Empty choices"):
        await client.complete(_AGENT, [])
    assert provider.await_count == 1 + int(retry)


@pytest.mark.parametrize(
    "outcome,error",
    [
        (SimpleNamespace(choices=[]), client.LLMError),
        (_response("  "), ValueError),
        (asyncio.CancelledError, asyncio.CancelledError),
    ],
)
async def test_timeout_retry_preserves_error_or_cancellation_without_a_third_call(provider, outcome, error):
    provider.side_effect = [_ProviderTimeoutError, outcome]
    with pytest.raises(error):
        await client.complete(_AGENT, [])
    assert provider.await_count == 2


async def test_stream_timeout_is_never_replayed(provider):
    provider.side_effect = _ProviderTimeoutError
    with pytest.raises(_ProviderTimeoutError):
        await anext(client.complete_stream(_AGENT, []))
    provider.assert_awaited_once()


@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
async def test_cleanup_of_truncated_stream_only_propagates_cancellation(provider, error):
    response = Mock()
    response.__aiter__ = Mock(side_effect=lambda: _stream(_response("partial", finish="length")))
    response.aclose = AsyncMock(side_effect=error)
    response.usage = None
    provider.return_value = response
    stream = client.complete_stream(_AGENT, [])
    assert await anext(stream) == "partial"
    with pytest.raises(asyncio.CancelledError if error is asyncio.CancelledError else StopAsyncIteration):
        await anext(stream)
    response.aclose.assert_awaited_once()
    provider.assert_awaited_once()


@pytest.mark.parametrize("stream", [True, False])
async def test_tool_history_keeps_results_in_order_and_never_redirects_unknown_names(provider, stream):
    calls = [
        _tool(0, "lookup<|channel|>commentary", '{"room":"hall"}'),
        _tool(1, "lookup_extra"),
        _tool(2, arguments="{"),
    ]
    provider.side_effect = [_reply(stream, None, calls), _reply(stream, "partial", finish="length")]
    executor = AsyncMock(side_effect=["light.hall", ValueError("missing room")])
    result = await _run_tools(stream, executor, max_tool_rounds=1, reasoning_effort="low")
    assert result == "partial"
    assert [c.args for c in executor.await_args_list] == [("lookup", {"room": "hall"}), ("lookup", {})]
    final = provider.await_args.kwargs
    assert "tools" not in final
    assert all(c.kwargs["reasoning_effort"] == "low" and c.kwargs["drop_params"] for c in provider.await_args_list)
    assistant, *results = final["messages"]
    assert assistant["tool_calls"][0]["function"]["name"] == "lookup"
    assert [msg["tool_call_id"] for msg in results] == ["id_0", "id_1", "id_2"]
    assert results[0]["content"] == "light.hall"
    assert "invalid tool name 'lookup_extra'" in results[1]["content"]
    assert results[2]["content"] == "Tool error: missing room"


@pytest.mark.parametrize("stream", [True, False])
async def test_no_tools_available_reports_invalid_call_without_executing(provider, stream):
    provider.side_effect = [_reply(stream, None, [_tool(0)]), _reply(stream)]
    executor = AsyncMock()
    assert await _run_tools(stream, executor, tools=[]) == "done"
    executor.assert_not_awaited()
    history = provider.await_args.kwargs["messages"]
    assert len(history) == 1 and "No valid tools" in history[0]["content"]


@pytest.mark.parametrize("stream", [True, False])
async def test_tool_cancellation_never_sends_a_successful_followup(provider, stream):
    provider.return_value = _reply(stream, None, [_tool(0)])
    with pytest.raises(asyncio.CancelledError):
        await _run_tools(stream, AsyncMock(side_effect=asyncio.CancelledError))
    provider.assert_awaited_once()


@pytest.mark.parametrize("stream", [True, False])
async def test_tight_deadline_reserves_time_for_final_answer_and_skips_tool(provider, stream, monkeypatch):
    provider.side_effect = [_reply(stream, None, [_tool(0)]), _reply(stream, "no time")]
    executor = AsyncMock()
    monkeypatch.setattr(client, "_remaining_budget", lambda deadline: client._MIN_ATTEMPT_BUDGET_SEC / 2)
    assert await _run_tools(stream, executor, deadline=10) == "no time"
    executor.assert_not_awaited()
    final = provider.await_args.kwargs
    assert "tools" not in final
    assert "remaining time budget" in final["messages"][-1]["content"]


@pytest.mark.parametrize("forced", [False, True])
async def test_empty_choices_in_tool_loop_or_final_round_raise(provider, forced):
    executor = AsyncMock(return_value="found")
    provider.side_effect = ([_response(None, [_tool(0)])] if forced else []) + [SimpleNamespace(choices=[])]
    with pytest.raises(client.LLMError, match="Empty choices"):
        await _run_tools(False, executor, max_tool_rounds=1)
    assert executor.await_count == int(forced)


@pytest.mark.parametrize("message", [None, SimpleNamespace(content="  ")])
async def test_missing_tool_message_returns_empty_without_execution(provider, message):
    provider.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length")])
    executor = AsyncMock()
    assert await _run_tools(False, executor) == ""
    executor.assert_not_awaited()


async def test_cancelled_provider_stops_tool_stream_without_retry(provider):
    provider.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await _run_tools(True, AsyncMock())
    provider.assert_awaited_once()


@pytest.mark.parametrize("name", ["custom_openai", "groq", "ollama"])
async def test_unusable_catalog_configuration_does_not_contact_provider(name, monkeypatch, respx_mock):
    base = None if name == "ollama" else "https://llm.invalid"
    monkeypatch.setattr(model_catalog, "get_base_url", AsyncMock(return_value=base))
    monkeypatch.setattr(model_catalog, "get_api_key", AsyncMock(side_effect=RuntimeError("unreadable")))
    result = await model_catalog.list_provider_models(name, use_cache=False)
    assert result["error_kind"] == "not_configured"
    assert result["models"] == []
    assert not respx_mock.calls


@pytest.mark.parametrize("failure", [httpx.UnsupportedProtocol, httpx.InvalidURL, None])
async def test_model_listing_classifies_invalid_endpoints_and_payloads(failure, respx_mock):
    route = respx_mock.get("https://llm.invalid/api/tags")
    if failure:
        route.mock(side_effect=failure("invalid endpoint"))
    else:
        route.respond(200, json={"models": "invalid"})
    result = await model_catalog.list_provider_models("ollama", base_url="https://llm.invalid")
    assert result["error_kind"] == "provider_error"
    assert result["models"] == []
