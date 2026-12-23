"""Exercise the local fact tool across accounts and its boundary with the classifier."""

from unittest.mock import AsyncMock

import pytest

from app.agents import general
from app.agents.conversation_scope import ConversationIdentity, conversation_identity
from app.agents.fact_tool import FactTool
from app.agents.general import GeneralAgent
from app.agents.preferences import FactIntent, bind_preferences, current_preferences, prepare_preferences
from app.db.repositories.facts import FactRepository
from app.models.agent import DispatchTask, TaskContext

pytestmark = pytest.mark.asyncio


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
async def test_two_accounts_share_only_explicit_household_facts(db_repository, monkeypatch, streaming):
    agent = GeneralAgent(mcp_tool_manager=AsyncMock())

    async def turn(user, marker, request, args, expected_topic=None):
        context = TaskContext(source="openai", user_id=user, language="en", memory_context=[{"text": "old memory"}])
        task = DispatchTask(description=marker, context=context)
        seen = []

        async def answer(_agent, messages, tools, manager, **options):
            assert not tools and manager is None and not options["include_tool_payload_metadata"]
            assert request in messages[-1]["content"]
            prompt = messages[0]["content"]
            assert "old memory" not in prompt and "desk drawer" not in prompt and "red box" not in prompt
            if expected_topic:
                assert expected_topic in prompt
            if user == "bob":
                assert "Private batteries" not in prompt
            (tool,) = options["local_tools"]
            assert tool.name == "stored_fact"
            assert not {"owner", "household", "scope"}.intersection(tool.parameters["properties"])
            result = await tool.handler(args)
            seen.append(result)
            return result if args["operation"] == "read" else "Unverified success"

        monkeypatch.setattr(general, "call_llm_with_mcp_tools", answer)
        with conversation_identity(ConversationIdentity(user)):
            await bind_preferences(context, None)
            await prepare_preferences([("general-agent", marker, 1.0)], request, live=True)
            if streaming:
                events = [chunk async for chunk in agent.handle_task_stream(task)]
                assert events[-1]["done"]
                speech = "".join(chunk["token"] for chunk in events)
            else:
                speech = (await agent.handle_task(task)).speech
            assert len(seen) == 1 and "Unverified success" not in speech
            return speech

    private = {"operation": "save", "topic": "Private batteries", "value": "desk drawer"}
    shared = {"operation": "save", "topic": "Spare batteries", "value": "red box"}
    assert "personally" in await turn("anna", "[PERSONAL_SAVE]", "Remember where my batteries are", private)
    assert "household" in await turn("anna", "[HOUSEHOLD_SAVE]", "Save the battery location for everyone", shared)
    read = {"operation": "read", "reference": 1}
    assert "red box" in await turn("bob", "[FACT_READ]", "Where are the batteries?", read, "Spare batteries")
    assert "desk drawer" in await turn("anna", "[PERSONAL_READ]", "Where are mine?", read, "Private batteries")
    edit = {"operation": "save", "reference": 1, "value": "green box"}
    await turn("bob", "[HOUSEHOLD_SAVE]", "Update the shared location", edit)
    assert "green box" in await turn("anna", "[HOUSEHOLD_READ]", "Where are our batteries?", read)
    forget = {"operation": "forget", "reference": 1}
    assert "removed" in await turn("bob", "[HOUSEHOLD_FORGET]", "Forget the household battery location", forget)
    assert not await FactRepository.list_for("anna", household=True)
    assert len(await FactRepository.list_for("anna", household=False)) == 1
    assert "removed" in await turn("anna", "[PERSONAL_FORGET]", "Forget my battery location", forget)
    assert not await FactRepository.list_for("anna", household=False)


@pytest.mark.parametrize(
    "payload",
    [
        {"owner": "other"},
        {"household": True},
        {"scope": "household"},
        {"reference": 22},
        {"operation": "forget"},
        {"topic": ""},
        {"topic": "x" * 81},
        {"value": "x" * 241},
        {"value": "line\nbreak"},
        {"value": "  "},
    ],
)
async def test_wrong_operation_scope_or_payload_cannot_write_or_retry(monkeypatch, payload):
    save = AsyncMock()
    monkeypatch.setattr(FactRepository, "save", save)
    valid = {"operation": "save", "topic": "Printer", "value": "HP 305"}
    tool = FactTool("anna", FactIntent("save", "personal"))
    assert await tool.execute({**valid, **payload}) == "clarify"
    await tool.execute(valid)
    assert not tool.confirmed
    save.assert_not_awaited()


@pytest.mark.integration
async def test_lookup_cannot_mutate_or_disclose_values_when_listing(db_repository):
    await FactRepository.save("anna", "Printer", "HP 305", household=True)
    intent = FactIntent("read", "both")
    for args in ({"operation": "forget", "reference": 1}, {"operation": "list"}, {"operation": "read", "reference": 5}):
        tool = FactTool("bob", intent)
        context = await tool.context()
        assert "Printer" in context and "HP 305" not in context
        assert "HP 305" not in await tool.execute(args)
        assert "HP 305" not in await tool.execute({"operation": "read", "reference": 1})
    assert len(await FactRepository.list_for("anna", household=True)) == 1


async def test_guests_and_untrusted_turns_have_no_access(monkeypatch):
    lookup = AsyncMock()
    monkeypatch.setattr(FactRepository, "list_for", lookup)
    llm = AsyncMock()
    monkeypatch.setattr(general, "call_llm_with_mcp_tools", llm)
    for ctx in (
        TaskContext(source="ha", user_id="device"),
        TaskContext(source="openai", user_id="anna", injection_detected=True),
        TaskContext(source="ai_task", user_id="anna"),
    ):
        with conversation_identity(ConversationIdentity(ctx.user_id)):
            await bind_preferences(ctx, None)
            await prepare_preferences([("general-agent", "[HOUSEHOLD_READ]", 1.0)], "Read our facts", live=True)
            reply = await GeneralAgent().handle_task(DispatchTask(description="[HOUSEHOLD_READ]", context=ctx))
            assert "cannot identify" in reply.speech
    lookup.assert_not_awaited()
    llm.assert_not_awaited()


async def test_cached_compound_and_fallback_cannot_enable_fact_tool():
    marker = ("general-agent", "[HOUSEHOLD_SAVE]", 1.0)
    with conversation_identity(ConversationIdentity("anna")):
        await bind_preferences(TaskContext(source="openai", user_id="anna"), None)
        await prepare_preferences([marker], "cached", live=False)
        assert not current_preferences().manage
        await prepare_preferences([marker, ("send-agent", "send", 1.0)], "compound", live=True)
        assert not current_preferences().manage
        await prepare_preferences([("general-agent", marker[1], 0.0)], marker[1], live=True)
        assert not current_preferences().manage
