"""Keep the classifier's fact boundaries aligned across localized prompt assets."""

from pathlib import Path

import pytest

from app.agents.classification_engine import ClassificationEngine

_PROMPTS = Path(__file__).resolve().parents[1] / "app" / "prompts"


@pytest.mark.parametrize("language", ["de-DE", "en", "es", "fr", "it"])
async def test_localized_fact_examples_separate_durable_facts_from_ha_tasks(language):
    async def load(name: str) -> str:
        assert name == f"orchestrator_examples_{language[:2]}"
        return (_PROMPTS / f"{name}.txt").read_text(encoding="utf-8")

    examples = await ClassificationEngine._load_agent_examples(load, language)
    block = examples.split("- general-agent (durable facts):\n", 1)[1].split("\n\n", 1)[0]
    routes = [line.split(" → ", 1)[1] for line in block.splitlines()]
    assert {route for route in routes if route.startswith("general-agent")} == {
        "general-agent (100%): [HOUSEHOLD_SAVE]",
        "general-agent (100%): [PERSONAL_SAVE]",
        "general-agent (100%): [FACT_READ]",
        "general-agent (100%): [HOUSEHOLD_FORGET]",
    }
    for agent in ("calendar-agent", "lists-agent", "timer-agent"):
        (task,) = [route.removeprefix(f"{agent}: ") for route in routes if route.startswith(f"{agent}: ")]
        assert task.strip() and "[" not in task
