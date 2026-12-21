"""Tests for orchestrator streaming gaps: cancel-interaction and streaming dispatch."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Mock litellm before importing any app modules that depend on it.
_litellm_mock = MagicMock()


class _AuthenticationError(Exception):
    pass


class _APIError(Exception):
    pass


class _RateLimitError(Exception):
    pass


_litellm_mock.exceptions.AuthenticationError = _AuthenticationError
_litellm_mock.exceptions.APIError = _APIError
_litellm_mock.RateLimitError = _RateLimitError
sys.modules.setdefault("litellm", _litellm_mock)

import app.llm.client  # noqa: E402,F401
from app.agents.orchestrator import OrchestratorAgent  # noqa: E402
from app.models.agent import AgentCard, IngressTask, TaskContext  # noqa: E402


def _make_task(text: str = "turn on light", conversation_id: str = "conv-stream") -> IngressTask:
    return IngressTask(
        description=text,
        conversation_id=conversation_id,
        context=TaskContext(language="en"),
    )


def _make_orchestrator() -> tuple[OrchestratorAgent, AsyncMock]:
    dispatcher = AsyncMock()
    registry = AsyncMock()
    cache_manager = MagicMock()
    cache_manager.apply_rewrite = AsyncMock()
    cache_manager.try_replay_action = AsyncMock(return_value=None)
    cache_manager.try_routing_skip = AsyncMock(return_value=None)
    cache_manager.store_action_async = AsyncMock()

    async def _store_routing_async(*args, **kwargs):
        return cache_manager.store_routing(*args, **kwargs)

    cache_manager.store_routing_async = _store_routing_async

    registry.list_agents = AsyncMock(
        return_value=[
            AgentCard(agent_id="light-agent", name="Light Agent", description="", skills=["light"]),
            AgentCard(agent_id="general-agent", name="General Agent", description="", skills=["general"]),
        ]
    )
    orch = OrchestratorAgent(dispatcher=dispatcher, registry=registry, cache_manager=cache_manager)
    return orch, dispatcher


# ---------------------------------------------------------------------------
# G6: Cancel-interaction in streaming mode
# ---------------------------------------------------------------------------


class TestCancelInteractionStreaming:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    async def test_cancel_interaction_streaming_yields_done_chunk(self, mock_track, mock_settings):
        """G6: Streaming with cancel-interaction classification must yield a done chunk with mediated speech."""
        mock_settings.get_value = AsyncMock(return_value="")
        orch, dispatcher = _make_orchestrator()
        mock_track.return_value = None

        # Mock the pipeline prelude to return cancel-interaction classification
        async def _mock_prelude(task, **kwargs):
            from app.agents.orchestrator import PipelinePreludeResult

            return PipelinePreludeResult(
                conversation_id=task.conversation_id or "conv-cancel",
                detected_language="en",
                lang_turns=[],
                span_collector=task.span_collector,
                classifications=[("cancel-interaction", "cancel", 1.0)],
                routing_cached=False,
                target_agent="cancel-interaction",
                condensed_task="cancel",
                confidence=1.0,
                used_origin_context=False,
            )

        orch._run_pipeline_prelude = _mock_prelude

        task = _make_task("never mind", conversation_id="conv-cancel")
        chunks = [c async for c in orch.handle_task_stream(task)]

        assert len(chunks) == 1
        assert chunks[0]["done"] is True
        assert "mediated_speech" in chunks[0]
        assert chunks[0].get("routed_to") == "cancel-interaction"
        # dispatch_stream should NOT be called for cancel-interaction
        dispatcher.dispatch_stream.assert_not_called()


# ---------------------------------------------------------------------------
# M-11: streaming dispatch timeout + fallback
# ---------------------------------------------------------------------------


class TestStreamingDispatchTimeout:
    def _patch_settings(self, mock_settings):
        mock_settings.get_value = AsyncMock(return_value="")

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_hanging_stream_falls_back_to_general_agent(self, mock_complete, mock_track, mock_settings):
        """M-11: a streaming agent that never yields hits the per-agent timeout
        and the terminal chunk carries the fallback agent's answer."""
        self._patch_settings(mock_settings)
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()
        orch._dispatch_manager.resolve_dispatch_timeout = AsyncMock(return_value=0.05)
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _hanging_stream(_request):
            await asyncio.sleep(30)
            yield {"token": "never", "done": True}

        dispatcher.dispatch_stream = _hanging_stream
        dispatcher.dispatch = AsyncMock(return_value={"speech": "Fallback answer."})

        task = _make_task("turn on light", conversation_id="conv-stream-timeout")
        chunks = [c async for c in orch.handle_task_stream(task)]

        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        final = done_chunks[0]
        assert final["routed_to"] == "general-agent"
        assert final["mediated_speech"] == "Fallback answer."
        assert isinstance(final["error"], str)
        assert "timed out" in final["error"]

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_hanging_stream_failing_fallback_yields_graceful_error(
        self, mock_complete, mock_track, mock_settings
    ):
        """M-11: when the fallback also fails, the terminal chunk carries the
        canned timeout speech and a string error (no crash)."""
        self._patch_settings(mock_settings)
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()
        orch._dispatch_manager.resolve_dispatch_timeout = AsyncMock(return_value=0.05)
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _hanging_stream(_request):
            await asyncio.sleep(30)
            yield {"token": "never", "done": True}

        dispatcher.dispatch_stream = _hanging_stream
        dispatcher.dispatch = AsyncMock(side_effect=RuntimeError("fallback down"))

        task = _make_task("turn on light", conversation_id="conv-stream-timeout-fb-fail")
        chunks = [c async for c in orch.handle_task_stream(task)]

        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        final = done_chunks[0]
        assert final["mediated_speech"] == "I couldn't process that request in time."
        assert isinstance(final["error"], str)

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_fallback_agent_timeout_skips_fallback_dispatch(self, mock_complete, mock_track, mock_settings):
        """M-11: when the target IS the fallback agent, no fallback dispatch is
        attempted -- the terminal chunk carries the canned speech directly."""
        self._patch_settings(mock_settings)
        mock_complete.return_value = "general-agent (95%): chat"
        orch, dispatcher = _make_orchestrator()
        orch._dispatch_manager.resolve_dispatch_timeout = AsyncMock(return_value=0.05)
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _hanging_stream(_request):
            await asyncio.sleep(30)
            yield {"token": "never", "done": True}

        dispatcher.dispatch_stream = _hanging_stream
        dispatcher.dispatch = AsyncMock(return_value={"speech": "unused"})

        task = _make_task("hello", conversation_id="conv-stream-timeout-general")
        chunks = [c async for c in orch.handle_task_stream(task)]

        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        final = done_chunks[0]
        assert final["routed_to"] == "general-agent"
        assert final["mediated_speech"] == "I couldn't process that request in time."
        dispatcher.dispatch.assert_not_called()


# ---------------------------------------------------------------------------
# M-12: streaming directive turns persist turn + trace
# ---------------------------------------------------------------------------


class TestStreamingDirectiveTurn:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streaming_directive_turn_stores_turn_and_trace(self, mock_complete, mock_track, mock_settings):
        """M-12: a directive terminal chunk in streaming mode persists the turn
        and creates a trace before the chunk is yielded."""
        from app.analytics.tracer import SpanCollector

        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Set a timer"
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _directive_stream(_request):
            yield {
                "token": "Timer set for 5 minutes.",
                "done": True,
                "directive": "start_timer",
                "reason": "timer_created",
            }

        dispatcher.dispatch_stream = _directive_stream
        orch._store_turn = AsyncMock()
        orch._create_trace = AsyncMock()

        task = _make_task("set a 5 minute timer", conversation_id="conv-directive-stream")
        task.span_collector = SpanCollector("trace-directive-stream")
        chunks = [c async for c in orch.handle_task_stream(task)]

        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        final = done_chunks[0]
        assert final["directive"] == "start_timer"
        assert final["reason"] == "timer_created"
        orch._store_turn.assert_awaited_once()
        assert orch._store_turn.await_args.args[2] == "Timer set for 5 minutes."
        orch._create_trace.assert_awaited_once()


# ---------------------------------------------------------------------------
# M-9 / M-10: streaming mediation correctness
# ---------------------------------------------------------------------------


class TestStreamingMediation:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_empty_personality_reminder_keeps_agent_answer(self, mock_complete, mock_track, mock_settings):
        """M-9: mediation-streaming enabled + empty personality + active
        reminder: the user receives the agent's answer WITH the reminder
        appended (blocking path), never the reminder alone."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "orchestrator.mediation_streaming_enabled": "true",
                "personality.prompt": "",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._calendar_injector = MagicMock()
        orch._calendar_injector.inject_reminders = AsyncMock(return_value="Meeting at 3pm.")

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream
        orch._should_send_filler = AsyncMock(return_value=False)

        task = _make_task("turn on light", conversation_id="conv-m9")
        chunks = [c async for c in orch.handle_task_stream(task)]

        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0]["mediated_speech"] == "Light is on. Meeting at 3pm."
        # No lone-reminder token was streamed before the terminal chunk.
        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        assert token_chunks == []

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_mediation_stream_failure_before_first_token_falls_back(
        self, mock_complete, mock_track, mock_settings
    ):
        """M-10: mediation LLM failing before the first token falls back to the
        blocking path -- the full (mediated) answer is delivered and stored.

        Mediation is active because a personality is configured and a
        calendar reminder applies."""
        from app.agents.mediation import MediationStreamError

        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "orchestrator.mediation_streaming_enabled": "true",
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._calendar_injector = MagicMock()
        orch._calendar_injector.inject_reminders = AsyncMock(return_value="Meeting at 3pm.")

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _failing_mediation_stream(**kwargs):
            raise MediationStreamError("LLM stream broke")
            yield  # pragma: no cover -- async generator shape

        orch._mediate_response_stream = _failing_mediation_stream
        orch._mediate_response = AsyncMock(return_value=("Friendly full answer.", False))
        orch._store_turn = AsyncMock()

        task = _make_task("turn on light", conversation_id="conv-m10-zero")
        chunks = [c async for c in orch.handle_task_stream(task)]

        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0]["mediated_speech"] == "Friendly full answer."
        orch._store_turn.assert_awaited_once()
        assert orch._store_turn.await_args.args[2] == "Friendly full answer."

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_mediation_stream_failure_mid_stream_stores_original(self, mock_complete, mock_track, mock_settings):
        """M-10: mediation LLM failing mid-stream keeps the spoken partial
        output but stores the ORIGINAL full agent answer (no truncation).

        Mediation is active because a personality is configured and a
        calendar reminder applies."""
        from app.agents.mediation import MediationStreamError

        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "orchestrator.mediation_streaming_enabled": "true",
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._calendar_injector = MagicMock()
        orch._calendar_injector.inject_reminders = AsyncMock(return_value="Meeting at 3pm.")

        async def _stream(_request):
            yield {"token": "Full agent answer.", "done": True}

        dispatcher.dispatch_stream = _stream
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _partial_mediation_stream(**kwargs):
            yield "Partial mediated "
            raise MediationStreamError("LLM stream broke mid-way")

        orch._mediate_response_stream = _partial_mediation_stream
        orch._store_turn = AsyncMock()

        task = _make_task("turn on light", conversation_id="conv-m10-partial")
        chunks = [c async for c in orch.handle_task_stream(task)]

        # The partial mediated token was already spoken to the client; the
        # trailing holdback is dropped on mid-stream failure so a partial
        # tag can never leak.
        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        assert "".join(c["token"] for c in token_chunks) == "Partial mediated"
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        # mediated_speech suppressed (tokens were streamed) and the stored
        # turn holds the ORIGINAL full agent answer.
        assert done_chunks[0].get("mediated_speech") is None
        orch._store_turn.assert_awaited_once()
        assert orch._store_turn.await_args.args[2] == "Full agent answer."


# ---------------------------------------------------------------------------
# H-1: recoverable classification failure -> terminal chunk carries string error
# ---------------------------------------------------------------------------


class TestClassificationErrorStreaming:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    async def test_recoverable_classification_failure_yields_string_error_chunk(self, mock_track, mock_settings):
        """H-1: recoverable classification failure yields one terminal chunk with
        a string ``error`` (never a dict) plus ``mediated_speech``."""
        mock_settings.get_value = AsyncMock(return_value="")
        orch, _dispatcher = _make_orchestrator()
        from app.agents.classification_engine import _RecoverableClassificationError

        orch._pipeline_director.run_classification = AsyncMock(
            side_effect=_RecoverableClassificationError("Classification service is unavailable.", code="llm_error")
        )

        task = _make_task("turn on light", conversation_id="conv-clf-error")
        chunks = [c async for c in orch.handle_task_stream(task)]

        assert len(chunks) == 1
        final = chunks[0]
        assert final["done"] is True
        assert final["error"] == "Classification service is unavailable."
        assert isinstance(final["error"], str)
        assert final["mediated_speech"] == "Classification service is unavailable."


# ---------------------------------------------------------------------------
# G14: Streaming dispatch: filler generation, queue reader, token processing
# ---------------------------------------------------------------------------


class TestStreamingDispatchInternals:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streaming_filler_generation_and_queue_reader(self, mock_complete, mock_track, mock_settings):
        """G14: Filler threshold exceeded must trigger filler generation and queue-based consumption."""
        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()

        # Deterministic slow agent: it answers only after the filler went out
        # (no real sleep racing the 50ms threshold).
        filler_seen = asyncio.Event()

        async def _slow_stream(_request):
            await asyncio.wait_for(filler_seen.wait(), timeout=5)
            yield {"token": "Light ", "done": False}
            yield {"token": "is on.", "done": True}

        dispatcher.dispatch_stream = _slow_stream
        task = _make_task("turn on light", conversation_id="conv-filler")

        orch._should_send_filler = AsyncMock(return_value=True)
        orch._get_filler_threshold_ms = AsyncMock(return_value=50)
        orch._invoke_filler_agent = AsyncMock(return_value="One moment please.")

        chunks = []
        async for chunk in orch.handle_task_stream(task):
            chunks.append(chunk)
            if chunk.get("filler_push"):
                filler_seen.set()

        filler_chunks = [c for c in chunks if c.get("filler_push")]
        assert len(filler_chunks) >= 1
        assert filler_chunks[0]["filler_push"] == "One moment please."

        # P0: with mediation inactive (no personality, no reminder) the
        # agent tokens relay immediately; the terminal chunk carries no
        # mediated_speech duplicate.
        relayed = [c for c in chunks if not c.get("done") and c.get("token")]
        assert [c["token"] for c in relayed] == ["Light ", "is on."]
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0].get("mediated_speech") is None

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streaming_token_processing_collects_speech(self, mock_complete, mock_track, mock_settings):
        """G14: Stream tokens must be collected; P0 relays them immediately
        when mediation is inactive, so the terminal chunk carries the action
        metadata but no mediated_speech duplicate."""
        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()

        async def _token_stream(_request):
            yield {"token": "The ", "done": False}
            yield {"token": "light ", "done": False}
            yield {"token": "is on.", "done": True, "action_executed": {"service": "light/turn_on"}}

        dispatcher.dispatch_stream = _token_stream
        task = _make_task("turn on light", conversation_id="conv-tokens")
        orch._should_send_filler = AsyncMock(return_value=False)

        chunks = []
        async for chunk in orch.handle_task_stream(task):
            chunks.append(chunk)

        relayed = [c for c in chunks if not c.get("done") and c.get("token")]
        assert [c["token"] for c in relayed] == ["The ", "light ", "is on."]
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        final = done_chunks[0]
        assert final.get("mediated_speech") is None
        assert final.get("action_executed") == {"service": "light/turn_on"}

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streaming_queue_reader_cancels_on_exception(self, mock_complete, mock_track, mock_settings):
        """G14: Queue reader task must be cancelled cleanly when stream raises."""
        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()

        async def _broken_stream(_request):
            yield {"token": "The ", "done": False}
            raise RuntimeError("stream broke")

        # Set dispatch_stream on the underlying mock to return an async generator
        dispatcher.dispatch_stream = _broken_stream
        # Also need to bypass AsyncMock wrapping for the dispatch_stream attribute
        type(dispatcher).dispatch_stream = property(lambda self: _broken_stream)

        task = _make_task("turn on light", conversation_id="conv-broken")
        orch._should_send_filler = AsyncMock(return_value=True)
        orch._get_filler_threshold_ms = AsyncMock(return_value=50)
        orch._invoke_filler_agent = AsyncMock(return_value="One moment please.")

        chunks = []
        async for chunk in orch.handle_task_stream(task):
            chunks.append(chunk)

        # Should still yield a terminal chunk; filler may or may not be sent
        # depending on race, but the pipeline must not crash.
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streaming_filler_cancelled_when_agent_answers_first(self, mock_complete, mock_track, mock_settings):
        """P1: the t=0 filler task is cancelled when the first agent chunk
        beats the threshold (no dangling filler LLM call, no filler_push)."""
        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()

        async def _fast_stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _fast_stream
        task = _make_task("turn on light", conversation_id="conv-filler-cancel")

        filler_cancelled = asyncio.Event()

        async def _hanging_filler(user_text, agent_id, language):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                filler_cancelled.set()
                raise

        orch._should_send_filler = AsyncMock(return_value=True)
        orch._get_filler_threshold_ms = AsyncMock(return_value=5000)
        orch._invoke_filler_agent = AsyncMock(side_effect=_hanging_filler)

        chunks = []
        async for chunk in orch.handle_task_stream(task):
            chunks.append(chunk)

        filler_chunks = [c for c in chunks if c.get("filler_push")]
        assert len(filler_chunks) == 0
        assert filler_cancelled.is_set()
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1


# ---------------------------------------------------------------------------
# M-8: sequential-send terminal chunk carries the bridge metadata
# ---------------------------------------------------------------------------


class TestSequentialSendStreamingMetadata:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    async def test_sequential_send_done_chunk_carries_bridge_metadata(self, mock_track, mock_settings):
        """M-8: sequential-send terminal chunk carries routed_to + action_executed."""
        mock_settings.get_value = AsyncMock(return_value="")
        orch, _dispatcher = _make_orchestrator()

        async def _mock_prelude(task, **kwargs):
            from app.agents.orchestrator import PipelinePreludeResult

            return PipelinePreludeResult(
                conversation_id=task.conversation_id or "conv-seq-meta",
                detected_language="en",
                lang_turns=[],
                span_collector=task.span_collector,
                classifications=[
                    ("general-agent", "Summarize", 0.95),
                    ("send-agent", "Send it", 0.95),
                ],
                routing_cached=False,
                target_agent="general-agent",
                condensed_task="Summarize",
                confidence=0.95,
                used_origin_context=False,
            )

        orch._run_pipeline_prelude = _mock_prelude
        orch._should_send_filler = AsyncMock(return_value=False)
        orch._dispatch_and_finalize = AsyncMock(
            return_value={
                "speech": "Sent your summary.",
                "routed_to": "general-agent, send-agent",
                "action_executed": {"action": "notify", "entity_id": "notify.telegram", "success": True},
                "voice_followup": False,
            }
        )

        task = _make_task("summarize and send", conversation_id="conv-seq-meta")
        chunks = [c async for c in orch.handle_task_stream(task)]

        assert chunks[0].get("status") == "sequential_send"
        done = chunks[-1]
        assert done["done"] is True
        assert done["routed_to"] == "general-agent, send-agent"
        assert done["action_executed"] == {"action": "notify", "entity_id": "notify.telegram", "success": True}


# ---------------------------------------------------------------------------
# CORE-M4: sequential-send filler race must not abandon the handle_task future
# ---------------------------------------------------------------------------


class TestSequentialSendFillerRace:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    async def test_cancel_mid_filler_cancels_detached_handle_task(self, mock_track, mock_settings):
        """CORE-M4: cancelling the stream mid-filler must cancel and await the
        detached handle_task future instead of abandoning it."""
        mock_settings.get_value = AsyncMock(return_value="")
        orch, _dispatcher = _make_orchestrator()

        async def _mock_prelude(task, **kwargs):
            from app.agents.orchestrator import PipelinePreludeResult

            return PipelinePreludeResult(
                conversation_id=task.conversation_id or "conv-seq-cancel",
                detected_language="en",
                lang_turns=[],
                span_collector=task.span_collector,
                classifications=[
                    ("light-agent", "Turn on light", 0.95),
                    ("send-agent", "Send it", 0.95),
                ],
                routing_cached=False,
                target_agent="light-agent",
                condensed_task="Turn on light",
                confidence=0.95,
                used_origin_context=False,
            )

        orch._run_pipeline_prelude = _mock_prelude
        orch._should_send_filler = AsyncMock(return_value=True)
        orch._get_filler_threshold_ms = AsyncMock(return_value=0)

        handle_task_cancelled = asyncio.Event()

        async def _hanging_handle_task(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                handle_task_cancelled.set()
                raise
            raise AssertionError("handle_task should have been cancelled")

        async def _hanging_filler(*args, **kwargs):
            await asyncio.Event().wait()
            return ""

        orch._dispatch_and_finalize = _hanging_handle_task
        orch._invoke_filler_agent = _hanging_filler

        task = _make_task("turn on light and send it", conversation_id="conv-seq-cancel")
        agen = orch.handle_task_stream(task)
        first = await agen.__anext__()
        assert first.get("status") == "sequential_send"

        consumer = asyncio.create_task(agen.__anext__())
        await asyncio.sleep(0.05)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        assert handle_task_cancelled.is_set()
        await agen.aclose()


# ---------------------------------------------------------------------------
# P0: first-frame latency — relay when mediation is inactive, streaming default
# ---------------------------------------------------------------------------


class TestFirstFrameLatency:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streaming_mediation_is_default_on(self, mock_complete, mock_track, mock_settings):
        """P0: with no explicit setting, streaming mediation defaults to ON --
        a personality+reminder turn streams mediated tokens instead of using
        the blocking mediation call."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                # orchestrator.mediation_streaming_enabled deliberately absent:
                # the new default ("true") must kick in.
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._calendar_injector = MagicMock()
        orch._calendar_injector.inject_reminders = AsyncMock(return_value="Meeting at 3pm.")
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        async def _fake_mediation_stream(**kwargs):
            yield "Friendly answer with reminder."

        orch._mediate_response_stream = _fake_mediation_stream
        orch._mediate_response = AsyncMock()

        task = _make_task("turn on light", conversation_id="conv-p0-default-on")
        chunks = [c async for c in orch.handle_task_stream(task)]

        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        # The trailing-tag holdback re-chunks frames; compare the spoken text.
        assert "".join(c["token"] for c in token_chunks) == "Friendly answer with reminder."
        # The blocking mediation path was NOT used.
        orch._mediate_response.assert_not_called()
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0].get("mediated_speech") is None

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_mediation_skipped_when_personality_and_reminder_empty(
        self, mock_complete, mock_track, mock_settings
    ):
        """P0: no personality and no reminder -> no mediation LLM call at all;
        the executor confirmation relays as an immediate token."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(return_value="")
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)
        orch._mediate_response = AsyncMock()

        async def _fail_mediation_stream(**kwargs):
            raise AssertionError("mediation stream must not run on a mediation-inactive turn")
            yield  # pragma: no cover -- async generator shape

        orch._mediate_response_stream = _fail_mediation_stream

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        task = _make_task("turn on light", conversation_id="conv-p0-no-mediation")
        chunks = [c async for c in orch.handle_task_stream(task)]

        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        assert [c["token"] for c in token_chunks] == ["Light is on."]
        orch._mediate_response.assert_not_called()
        # Only the classification LLM call happened (no mediation round-trip).
        assert mock_complete.await_count == 1
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0].get("mediated_speech") is None

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_personality_only_turn_streams_mediated_tokens(self, mock_complete, mock_track, mock_settings):
        """Personality WITHOUT reminder triggers mediation again (personality
        applies to all system responses): the raw agent tokens stay buffered
        and the streamed mediation output is relayed instead (streaming
        mediation defaults to ON)."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)
        orch._mediate_response = AsyncMock()

        async def _stream(request):
            yield {"token": "Light ", "done": False}
            yield {"token": "is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        async def _fake_mediation_stream(**kwargs):
            yield "Friendly: light is on."

        orch._mediate_response_stream = _fake_mediation_stream

        task = _make_task("turn on light", conversation_id="conv-personality-only")
        chunks = [c async for c in orch.handle_task_stream(task)]

        # No raw agent tokens leaked downstream; the mediated tokens were
        # streamed instead.
        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        # The trailing-tag holdback re-chunks frames; compare the spoken text.
        assert "".join(c["token"] for c in token_chunks) == "Friendly: light is on."
        # The blocking mediation path was NOT used.
        orch._mediate_response.assert_not_called()
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0].get("mediated_speech") is None

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_reminder_only_mediation_still_weaves_followup(self, mock_complete, mock_track, mock_settings):
        """The mediation path still runs the LLM (reminder weaving) and still
        detects the [FOLLOWUP] tag when the turn allows an organic follow-up
        -- here with streaming mediation disabled so the blocking path
        mediates."""
        mock_complete.side_effect = [
            "light-agent (95%): Turn on light",  # classify
            "Light is on. Meeting at 3pm. Should I dim it?[FOLLOWUP]",  # mediation
        ]
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "personality.prompt": "You are friendly.",
                "orchestrator.mediation_streaming_enabled": "false",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._calendar_injector = MagicMock()
        orch._calendar_injector.inject_reminders = AsyncMock(return_value="Meeting at 3pm.")
        orch._should_send_filler = AsyncMock(return_value=False)
        # The organic follow-up roll won for this turn (reminder from the injector).
        real_prepare = orch._prepare_mediation_inputs

        async def _prepare_with_organic(*args, **kwargs):
            reminder_text, _allow = await real_prepare(*args, **kwargs)
            return reminder_text, True

        orch._prepare_mediation_inputs = _prepare_with_organic

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        task = _make_task("turn on light", conversation_id="conv-p0-followup")
        chunks = [c async for c in orch.handle_task_stream(task)]

        # Mediation active: nothing relayed, the terminal frame carries the
        # mediated speech without the tag and asks for the followup.
        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        assert token_chunks == []
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        final = done_chunks[0]
        assert final["mediated_speech"] == "Light is on. Meeting at 3pm. Should I dim it?"
        assert final.get("voice_followup") is True
        # The mediation LLM call received the reminder to weave in.
        mediation_messages = mock_complete.await_args_list[1].args[1]
        assert any("Meeting at 3pm." in m.get("content", "") for m in mediation_messages)

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_filler_precedes_relayed_tokens(self, mock_complete, mock_track, mock_settings):
        """P0 interplay: when the filler fires on a slow agent and mediation
        is inactive, the filler push is emitted BEFORE the relayed tokens."""
        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "general-agent (95%): search the web"
        orch, dispatcher = _make_orchestrator()

        # Deterministic slow agent: it answers only after the filler went out.
        filler_seen = asyncio.Event()

        async def _slow_stream(_request):
            await asyncio.wait_for(filler_seen.wait(), timeout=5)
            yield {"token": "Real ", "done": False}
            yield {"token": "answer.", "done": True}

        dispatcher.dispatch_stream = _slow_stream
        orch._should_send_filler = AsyncMock(return_value=True)
        orch._get_filler_threshold_ms = AsyncMock(return_value=50)
        orch._invoke_filler_agent = AsyncMock(return_value="One moment please.")

        task = _make_task("search something", conversation_id="conv-p0-filler-order")
        chunks = []
        async for c in orch.handle_task_stream(task):
            chunks.append(c)
            if c.get("filler_push"):
                filler_seen.set()

        filler_idx = next(i for i, c in enumerate(chunks) if c.get("filler_push"))
        first_token_idx = next(i for i, c in enumerate(chunks) if not c.get("done") and c.get("token"))
        assert filler_idx < first_token_idx
        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        assert [c["token"] for c in token_chunks] == ["Real ", "answer."]


# ---------------------------------------------------------------------------
# ISSUE 3: [FOLLOWUP] marker must never leak into streamed token frames (TTS)
# ---------------------------------------------------------------------------


class TestFollowupTagNotStreamed:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_followup_tag_split_across_tokens_is_never_streamed(self, mock_complete, mock_track, mock_settings):
        """A trailing [FOLLOWUP] marker split across token boundaries must not
        appear in any token frame; the spoken text is the stripped text and
        the done frame still signals the follow-up."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)
        orch._mediate_response = AsyncMock()
        # The organic follow-up roll won for this turn.
        orch._prepare_mediation_inputs = AsyncMock(return_value=(None, True))

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        async def _fake_mediation_stream(**kwargs):
            yield "Gerne behilflich sein?"
            yield "[FOL"
            yield "LOWUP]"

        orch._mediate_response_stream = _fake_mediation_stream

        task = _make_task("turn on light", conversation_id="conv-i3-tag-split")
        chunks = [c async for c in orch.handle_task_stream(task)]

        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        spoken = "".join(c["token"] for c in token_chunks)
        assert "FOLLOWUP" not in spoken
        assert "[FOL" not in spoken
        assert spoken == "Gerne behilflich sein?"
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0].get("voice_followup") is True
        assert done_chunks[0].get("mediated_speech") is None
        orch._mediate_response.assert_not_called()

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_stream_without_tag_flushes_holdback_and_sets_no_followup(
        self, mock_complete, mock_track, mock_settings
    ):
        """Without the marker, the full mediated text still arrives across
        frames (the 10-char holdback is flushed before the done frame) and no
        voice_followup flag is set."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        async def _fake_mediation_stream(**kwargs):
            yield "Light "
            yield "is on."

        orch._mediate_response_stream = _fake_mediation_stream

        task = _make_task("turn on light", conversation_id="conv-i3-no-tag")
        chunks = [c async for c in orch.handle_task_stream(task)]

        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        assert "".join(c["token"] for c in token_chunks) == "Light is on."
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0].get("voice_followup") is None
        assert done_chunks[0].get("mediated_speech") is None

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_mid_stream_failure_drops_partial_tag_prefix(self, mock_complete, mock_track, mock_settings):
        """A mid-stream MediationStreamError after a partial tag prefix emits
        no tag fragment: the unflushed holdback is dropped."""
        from app.agents.mediation import MediationStreamError

        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        async def _partial_mediation_stream(**kwargs):
            yield "Partial answer [FO"
            raise MediationStreamError("LLM stream broke mid-way")

        orch._mediate_response_stream = _partial_mediation_stream
        orch._store_turn = AsyncMock()

        task = _make_task("turn on light", conversation_id="conv-i3-partial-tag")
        chunks = [c async for c in orch.handle_task_stream(task)]

        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        spoken = "".join(c["token"] for c in token_chunks)
        assert "[FO" not in spoken
        assert "FOLLOWUP" not in spoken
        # Only the text beyond the 10-char holdback was spoken.
        assert spoken.rstrip() == "Partial answer"
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_aside_and_tag_with_trailing_newline_never_streamed(self, mock_complete, mock_track, mock_settings):
        """A mediated stream carrying a parenthetical aside and a trailing
        "[FOLLOWUP]\n" emits neither the aside nor any tag characters, and the
        done frame still signals the follow-up."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)
        # The organic follow-up roll won for this turn.
        orch._prepare_mediation_inputs = AsyncMock(return_value=(None, True))

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream

        async def _fake_mediation_stream(**kwargs):
            yield "Light is on"
            yield " (quietly"
            yield ") now. Want more?"
            yield "[FOLLOWUP]\n"

        orch._mediate_response_stream = _fake_mediation_stream

        task = _make_task("turn on light", conversation_id="conv-i3-aside-tag")
        chunks = [c async for c in orch.handle_task_stream(task)]

        token_chunks = [c for c in chunks if not c.get("done") and c.get("token")]
        spoken = "".join(c["token"] for c in token_chunks)
        assert "(" not in spoken
        assert "quietly" not in spoken
        assert "FOLLOWUP" not in spoken
        assert spoken.strip() == "Light is on now. Want more?"
        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert done_chunks[0].get("voice_followup") is True


# ---------------------------------------------------------------------------
# Text-only sources (OpenAI-compatible /v1 ingress): no filler, no voice
# follow-up; every source records user_id as a root-span attribute.
# ---------------------------------------------------------------------------


def _make_source_task(source: str, conversation_id: str, user_id: str | None = None) -> IngressTask:
    return IngressTask(
        description="turn on light",
        conversation_id=conversation_id,
        context=TaskContext(language="en", source=source, user_id=user_id),
    )


class TestTextOnlySourceRules:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_openai_source_skips_filler_and_relays_tokens(self, mock_complete, mock_track, mock_settings):
        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()

        async def _slow_stream(_request):
            await asyncio.sleep(0.06)
            yield {"token": "Light ", "done": False}
            yield {"token": "is on.", "done": True}

        dispatcher.dispatch_stream = _slow_stream
        orch._should_send_filler = AsyncMock(return_value=True)
        orch._get_filler_threshold_ms = AsyncMock(return_value=0)
        orch._invoke_filler_agent = AsyncMock(return_value="One moment please.")

        task = _make_source_task("openai", "conv-openai-filler")
        chunks = [c async for c in orch.handle_task_stream(task)]

        assert not [c for c in chunks if c.get("filler_push")]
        orch._invoke_filler_agent.assert_not_awaited()
        orch._should_send_filler.assert_not_awaited()
        relayed = [c for c in chunks if not c.get("done") and c.get("token")]
        assert [c["token"] for c in relayed] == ["Light ", "is on."]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["ha", "chat", "api"])
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_other_sources_still_get_filler(self, mock_complete, mock_track, mock_settings, source):
        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()

        filler_seen = asyncio.Event()

        async def _slow_stream(_request):
            await asyncio.wait_for(filler_seen.wait(), timeout=5)
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _slow_stream
        orch._should_send_filler = AsyncMock(return_value=True)
        orch._get_filler_threshold_ms = AsyncMock(return_value=0)
        orch._invoke_filler_agent = AsyncMock(return_value="One moment please.")

        task = _make_source_task(source, f"conv-{source}-filler")
        chunks = []
        async for c in orch.handle_task_stream(task):
            chunks.append(c)
            if c.get("filler_push"):
                filler_seen.set()

        assert [c["filler_push"] for c in chunks if c.get("filler_push")] == ["One moment please."]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("source", "expected"), [("openai", False), ("ha", True)])
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_voice_followup_by_source(self, mock_complete, mock_track, mock_settings, source, expected):
        """An agent clarifying question (agent ``voice_followup``), rephrased by
        personality mediation without any tag, requests a voice follow-up for
        HA but never for the text-only openai source (frame and trace); the
        pending clarifying question is kept for both."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        mock_settings.get_value = AsyncMock(
            side_effect=lambda k, d=None: {
                "personality.prompt": "You are friendly.",
                "orchestrator.organic_followup_enabled": "false",
            }.get(k, d)
        )
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)
        orch._create_trace = AsyncMock()

        async def _stream(_request):
            yield {"token": "Which light do you mean?", "done": True, "voice_followup": True}

        dispatcher.dispatch_stream = _stream

        async def _fake_mediation_stream(**kwargs):
            yield "Which light would you like?"

        orch._mediate_response_stream = _fake_mediation_stream

        from app.analytics.tracer import SpanCollector

        conversation_id = f"conv-{source}-followup"
        task = _make_source_task(source, conversation_id)
        task.span_collector = SpanCollector(f"trace-{source}", source=source)
        chunks = [c async for c in orch.handle_task_stream(task)]

        done_chunks = [c for c in chunks if c.get("done")]
        assert len(done_chunks) == 1
        assert bool(done_chunks[0].get("voice_followup")) is expected
        orch._create_trace.assert_awaited_once()
        assert orch._create_trace.await_args.kwargs["voice_followup"] is expected
        assert orch._conversation_manager.pop_pending_question(conversation_id) is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("user_id", ["0123456789abcdef0123456789abcdef", None])
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_user_id_recorded_on_root_span(self, mock_complete, mock_track, mock_settings, user_id):
        from app.analytics.tracer import SpanCollector, sanitize_trace_metadata

        mock_settings.get_value = AsyncMock(return_value="")
        mock_complete.return_value = "light-agent (95%): Turn on light"
        orch, dispatcher = _make_orchestrator()
        orch._should_send_filler = AsyncMock(return_value=False)
        orch._create_trace = AsyncMock()

        async def _stream(_request):
            yield {"token": "Light is on.", "done": True}

        dispatcher.dispatch_stream = _stream
        collector = SpanCollector("trace-user", source="openai")
        task = _make_source_task("openai", "conv-user-id", user_id=user_id)
        task.span_collector = collector
        _ = [c async for c in orch.handle_task_stream(task)]

        collector.record_root_span(
            {"span_id": "root", "span_name": "POST /v1/chat/completions", "parent_span": None, "metadata": {}}
        )
        root = collector.get_spans()[-1]
        assert "user_id" in root["metadata"]
        # The 32-char hex HA user id must survive trace redaction verbatim.
        assert sanitize_trace_metadata(root["metadata"])["user_id"] == user_id


# ---------------------------------------------------------------------------
# Streamed mediation fallback rule: nothing emitted -> blocking mediation
# fallback via mediated_speech; something emitted -> committed to the stream.
# ---------------------------------------------------------------------------


def _setup_mediated_turn(mock_settings, mediation_stream, first_token_timeout="15", idle_timeout="10"):
    from app.analytics.tracer import SpanCollector

    mock_settings.get_value = AsyncMock(
        side_effect=lambda k, d=None: {
            "personality.prompt": "You are friendly.",
            "orchestrator.organic_followup_enabled": "false",
            "mediation.stream_first_token_timeout_sec": first_token_timeout,
            "mediation.stream_idle_timeout_sec": idle_timeout,
        }.get(k, d)
    )
    orch, dispatcher = _make_orchestrator()
    orch._should_send_filler = AsyncMock(return_value=False)
    orch._create_trace = AsyncMock()
    orch._store_turn = AsyncMock()
    orch._mediate_response = AsyncMock(return_value=("Friendly full answer.", False))

    async def _stream(_request):
        yield {"token": "Full agent answer.", "done": True}

    dispatcher.dispatch_stream = _stream
    if mediation_stream is not None:
        orch._mediate_response_stream = mediation_stream
    collector = SpanCollector("trace-mediation", source="ha")
    return orch, collector


async def _run_turn(orch, collector, conversation_id):
    task = _make_task("turn on light", conversation_id=conversation_id)
    task.span_collector = collector
    chunks = [c async for c in orch.handle_task_stream(task)]
    spoken = "".join(c["token"] for c in chunks if not c.get("done") and c.get("token"))
    done_chunks = [c for c in chunks if c.get("done")]
    assert len(done_chunks) == 1
    dispatch = [s for s in collector.get_spans() if s["span_name"] == "dispatch"]
    assert len(dispatch) == 1
    return spoken, done_chunks[0], dispatch[0]["metadata"]


class TestStreamedMediationFallback:
    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_safe_sentence_reaches_caller_before_next_provider_chunk(
        self, mock_complete, mock_track, mock_settings
    ):
        mock_complete.return_value = "light-agent (95%): Turn on light"
        sentence = "The kitchen lights are on and both hallway lamps are now dimmed."
        waiting = asyncio.Event()
        release = asyncio.Event()

        async def provider(*args, **kwargs):
            yield sentence
            waiting.set()
            await release.wait()
            yield " (smiles"
            yield " warmly) Anything else? **[FOL"
            yield "LOWUP]**"

        orch, collector = _setup_mediated_turn(mock_settings, None)
        orch._prepare_mediation_inputs = AsyncMock(return_value=(None, True))
        task = _make_task(conversation_id="conv-early-sentence")
        task.span_collector = collector
        chunks = []

        async def consume():
            async for chunk in orch.handle_task_stream(task):
                chunks.append(chunk)

        def spoken():
            return "".join(c["token"] for c in chunks if not c.get("done") and c.get("token"))

        with patch("app.llm.client.complete_stream", provider):
            async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
                tasks.create_task(consume())
                await waiting.wait()
                early = spoken()
                release.set()

        assert len(early) >= 61 and sentence.startswith(early)
        expected = f"{sentence} Anything else?"
        assert spoken().rstrip() == expected
        (done,) = [c for c in chunks if c.get("done")]
        assert done["voice_followup"] is True
        assert "mediated_speech" not in done
        orch._mediate_response.assert_not_awaited()
        orch._store_turn.assert_awaited_once()
        assert orch._store_turn.await_args.args[2] == expected

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_failure_within_holdback_falls_back_to_blocking(self, mock_complete, mock_track, mock_settings):
        """Tokens arrived but stayed inside the hold-back: nothing was emitted,
        so the terminal frame carries the blocking mediation result."""
        from app.agents.mediation import MediationStreamError

        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _short_then_fail(**kwargs):
            yield "Hi there"
            raise MediationStreamError("LLM stream broke")

        orch, collector = _setup_mediated_turn(mock_settings, _short_then_fail)
        spoken, done, meta = await _run_turn(orch, collector, "conv-holdback-fail")

        assert spoken == ""
        assert done["mediated_speech"] == "Friendly full answer."
        orch._mediate_response.assert_awaited_once()
        assert orch._store_turn.await_args.args[2] == "Friendly full answer."
        assert meta["mediation_streamed"] is False
        assert meta["mediation_fallback"] == "stream_error"
        assert "non_filler_tokens_buffered_until_terminal" not in meta

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_short_successful_stream_is_flushed_and_committed(self, mock_complete, mock_track, mock_settings):
        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _short(**kwargs):
            yield "Okay."

        orch, collector = _setup_mediated_turn(mock_settings, _short)
        spoken, done, meta = await _run_turn(orch, collector, "conv-short-ok")

        assert spoken == "Okay."
        assert "mediated_speech" not in done
        orch._mediate_response.assert_not_awaited()
        assert meta["mediation_streamed"] is True
        assert isinstance(meta["mediation_first_token_ms"], float)
        assert "mediation_fallback" not in meta
        assert "mediation_truncated" not in meta

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streamed_mediation_records_return_span_with_store_decision(
        self, mock_complete, mock_track, mock_settings
    ):
        """The streamed path traces the same return span as the blocking path."""
        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _short(**kwargs):
            yield "Okay."

        orch, collector = _setup_mediated_turn(mock_settings, _short)
        orch._store_after_dispatch = AsyncMock(return_value=(True, False))
        _spoken, _done, meta = await _run_turn(orch, collector, "conv-stream-return")

        assert meta["mediation_streamed"] is True
        returns = [s for s in collector.get_spans() if s["span_name"] == "return"]
        assert len(returns) == 1
        ret = returns[0]["metadata"]
        assert ret["from_agent"] == "light-agent"
        assert ret["agent_response"] == "Full agent answer."
        assert ret["final_response"] == "Okay."
        assert ret["mediated"] is True
        assert ret["cache_stored_action"] is True
        assert ret["cache_stored_response"] is True
        assert ret["cache_stored_routing"] is False
        orch._store_after_dispatch.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_all_aside_output_falls_back(self, mock_complete, mock_track, mock_settings):
        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _aside_only(**kwargs):
            yield "(smiles warmly at the user)"

        orch, collector = _setup_mediated_turn(mock_settings, _aside_only)
        spoken, done, meta = await _run_turn(orch, collector, "conv-aside-only")

        assert spoken == ""
        assert done["mediated_speech"] == "Friendly full answer."
        orch._mediate_response.assert_awaited_once()
        assert meta["mediation_streamed"] is False
        assert meta["mediation_fallback"] == "empty_output"

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_first_token_stall_uses_deterministic_fallback(self, mock_complete, mock_track, mock_settings):
        """A stall skips the second mediation LLM call: the agent speech plus
        the reminder goes out as mediated_speech."""
        mock_complete.return_value = "light-agent (95%): Turn on light"
        state = {"closed": False}

        async def _stalled(**kwargs):
            try:
                await asyncio.sleep(10)
                yield "never"
            finally:
                state["closed"] = True

        orch, collector = _setup_mediated_turn(mock_settings, _stalled, first_token_timeout="0.05")
        orch._calendar_injector = MagicMock()
        orch._calendar_injector.inject_reminders = AsyncMock(return_value="Meeting at 3pm.")
        spoken, done, meta = await asyncio.wait_for(_run_turn(orch, collector, "conv-first-stall"), timeout=5)

        assert spoken == ""
        assert done["mediated_speech"] == "Full agent answer. Meeting at 3pm."
        orch._mediate_response.assert_not_awaited()
        assert orch._store_turn.await_args.args[2] == "Full agent answer. Meeting at 3pm."
        assert state["closed"] is True
        assert meta["mediation_streamed"] is False
        assert meta["mediation_fallback"] == "stall_timeout"
        assert "mediation_first_token_ms" not in meta

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_gap_stall_before_emission_uses_deterministic_fallback(
        self, mock_complete, mock_track, mock_settings
    ):
        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _short_then_stall(**kwargs):
            yield "Hi"
            await asyncio.sleep(10)
            yield " never"

        orch, collector = _setup_mediated_turn(mock_settings, _short_then_stall, idle_timeout="0.05")
        spoken, done, meta = await asyncio.wait_for(_run_turn(orch, collector, "conv-gap-early"), timeout=5)

        assert spoken == ""
        assert done["mediated_speech"] == "Full agent answer."
        orch._mediate_response.assert_not_awaited()
        assert meta["mediation_streamed"] is False
        assert meta["mediation_fallback"] == "stall_timeout"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["stall", "error"])
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_failure_after_emission_stays_committed(self, mock_complete, mock_track, mock_settings, failure):
        """Once text was emitted: no fallback text, no mediated_speech, and the
        original agent speech is stored."""
        from app.agents.mediation import MediationStreamError

        mock_complete.return_value = "light-agent (95%): Turn on light"
        state = {"closed": False}

        async def _emit_then_fail(**kwargs):
            try:
                yield "The kitchen light is now on"
                if failure == "stall":
                    await asyncio.sleep(10)
                else:
                    raise MediationStreamError("LLM stream broke mid-way")
                yield " and bright."
            finally:
                state["closed"] = True

        orch, collector = _setup_mediated_turn(mock_settings, _emit_then_fail, idle_timeout="0.05")
        spoken, done, meta = await asyncio.wait_for(_run_turn(orch, collector, f"conv-commit-{failure}"), timeout=5)

        # Stable text was already spoken. A later failure must not append fallback speech.
        assert spoken == "The kitchen light is now on"
        assert "mediated_speech" not in done
        orch._mediate_response.assert_not_awaited()
        assert orch._store_turn.await_args.args[2] == "Full agent answer."
        assert state["closed"] is True
        assert meta["mediation_streamed"] is True
        assert meta["mediation_truncated"] is True
        assert "mediation_fallback" not in meta

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_streamed_tokens_drop_markdown_markers(self, mock_complete, mock_track, mock_settings):
        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _markdown(**kwargs):
            for token in ("## Status\n", "**Kitchen** light", " is `on`.\n- ", "Hall is *off*."):
                yield token

        orch, collector = _setup_mediated_turn(mock_settings, _markdown)
        spoken, done, _meta = await _run_turn(orch, collector, "conv-markdown")

        assert spoken == "Status\nKitchen light is on.\nHall is off."
        assert done["sanitized"] is True

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_trace_flags_survive_redaction(self, mock_complete, mock_track, mock_settings):
        from app.analytics.tracer import sanitize_trace_metadata

        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _ok(**kwargs):
            yield "The kitchen light is now on."

        orch, collector = _setup_mediated_turn(mock_settings, _ok)
        _spoken, _done, meta = await _run_turn(orch, collector, "conv-trace-flags")

        sanitized = sanitize_trace_metadata(meta)
        assert sanitized["mediation_streamed"] is True
        assert sanitized["mediation_first_token_ms"] == meta["mediation_first_token_ms"]

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    @patch("app.agents.orchestrator.track_request", new_callable=AsyncMock)
    @patch("app.llm.client.complete", new_callable=AsyncMock)
    async def test_bold_wrapped_followup_tag_streamed_and_collected(self, mock_complete, mock_track, mock_settings):
        mock_complete.return_value = "light-agent (95%): Turn on light"

        async def _bold_tag(**kwargs):
            yield "Frage? **[FOLLOWUP]**"

        orch, collector = _setup_mediated_turn(mock_settings, _bold_tag)
        # The organic follow-up roll won for this turn.
        orch._prepare_mediation_inputs = AsyncMock(return_value=(None, True))
        spoken, done, _meta = await _run_turn(orch, collector, "conv-bold-tag")

        # A space before the tag may be emitted first (known, out of scope).
        assert spoken.rstrip() == "Frage?"
        assert done.get("voice_followup") is True
        # Collected path: the stored turn carries the cleaned text.
        assert orch._store_turn.await_args.args[2] == "Frage?"

    @pytest.mark.asyncio
    @patch("app.agents.orchestrator.SettingsRepository")
    async def test_invalid_timeout_settings_fall_back_to_defaults(self, mock_settings):
        from app.agents.orchestrator import _positive_float_setting

        mock_settings.get_value = AsyncMock(side_effect=lambda k, d=None: {"a": "0", "b": "abc", "c": "2.5"}.get(k, d))
        assert await _positive_float_setting("a", 15.0) == 15.0
        assert await _positive_float_setting("b", 10.0) == 10.0
        assert await _positive_float_setting("c", 10.0) == 2.5
        assert await _positive_float_setting("missing", 7.0) == 7.0
