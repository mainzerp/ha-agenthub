"""FLOW-MED-4: canonical sanitizer corpus.

The container's :func:`app.agents.sanitize.strip_markdown` is the
canonical implementation. The HA custom_component's
``_strip_markdown`` in ``custom_components/ha_agenthub/conversation.py``
MUST produce identical output for every input in
``tests/data/sanitize_corpus.txt``. This test locks the container
side; HA parity is verified manually from the PR description.
"""

from __future__ import annotations

import itertools
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.agents.mediation import StreamedSpeechFilter, _strip_followup_tag
from app.agents.sanitize import strip_markdown, strip_parenthetical_asides
from tests._ha_stubs import install_ha_stubs

CORPUS_PATH = Path(__file__).parent / "data" / "sanitize_corpus.txt"


def _ensure_ha_module_mocks():
    """Stub out Home Assistant modules so the integration's conversation.py can import.

    Matches the lessons.md pattern: mock voluptuous and homeassistant.helpers.selector
    (plus the other HA modules the integration imports) before importing custom_components.
    """
    install_ha_stubs(
        [
            "homeassistant.components.assist_pipeline",
            "homeassistant.components.conversation",
            "homeassistant.helpers.device_registry",
            "homeassistant.helpers.entity_registry",
            "homeassistant.helpers.intent",
            "homeassistant.helpers.selector",
            "homeassistant.helpers.entity_platform",
            "voluptuous",
        ]
    )

    # Provide attributes required by the integration.
    sys.modules["homeassistant.const"].MATCH_ALL = "__ALL__"
    sys.modules["homeassistant.const"].CONF_URL = "url"
    sys.modules["homeassistant.const"].CONF_API_KEY = "api_key"
    sys.modules["homeassistant.const"].CONF_NAME = "name"
    sys.modules["homeassistant.const"].Platform = types.SimpleNamespace(
        AI_TASK="ai_task", CONVERSATION="conversation", STT="stt"
    )

    sys.modules["homeassistant.core"].HomeAssistant = type("HomeAssistant", (), {})
    sys.modules["homeassistant.exceptions"].HomeAssistantError = Exception

    sys.modules["homeassistant.config_entries"].ConfigEntry = type("ConfigEntry", (), {})
    sys.modules["homeassistant.config_entries"].ConfigFlow = type("ConfigFlow", (), {})
    sys.modules["homeassistant.config_entries"].ConfigFlowResult = dict
    sys.modules["homeassistant.config_entries"].OptionsFlow = type("OptionsFlow", (), {})

    conv_mod = sys.modules["homeassistant.components.conversation"]
    conv_mod.ConversationEntityFeature = types.SimpleNamespace(CONTROL=1)
    conv_mod.ConversationEntity = type("ConversationEntity", (), {})
    conv_mod.ConversationResult = type("ConversationResult", (), {})

    assist_mod = sys.modules["homeassistant.components.assist_pipeline"]
    assist_mod.PipelineEvent = type("PipelineEvent", (), {})

    dr_mod = sys.modules["homeassistant.helpers.device_registry"]
    dr_mod.DeviceEntry = type("DeviceEntry", (), {})
    er_mod = sys.modules["homeassistant.helpers.entity_registry"]
    er_mod.RegistryEntry = type("RegistryEntry", (), {})
    er_mod.async_get = MagicMock(return_value=MagicMock())

    intent_mod = sys.modules["homeassistant.helpers.intent"]
    intent_mod.IntentResponse = type("IntentResponse", (), {})

    platform_mod = sys.modules["homeassistant.helpers.entity_platform"]
    platform_mod.AddConfigEntryEntitiesCallback = type("AddConfigEntryEntitiesCallback", (), {})

    selector_mod = sys.modules["homeassistant.helpers.selector"]
    selector_mod.TextSelector = lambda config=None: config
    selector_mod.TextSelectorConfig = type("TextSelectorConfig", (), {})
    selector_mod.TextSelectorType = types.SimpleNamespace(PASSWORD="password", URL="url")

    voluptuous_mod = sys.modules["voluptuous"]
    voluptuous_mod.Schema = lambda schema: types.SimpleNamespace(schema=schema)
    voluptuous_mod.Required = lambda schema, default=None: ("required", schema, default)
    voluptuous_mod.Optional = lambda schema, default=None: ("optional", schema, default)
    voluptuous_mod.In = lambda values: values


@pytest.fixture(scope="module")
def integration_strip_markdown():
    """Import the HA integration's _strip_markdown after mocking HA deps."""
    _ensure_ha_module_mocks()

    # Ensure the workspace root is on sys.path so custom_components is importable.
    workspace_root = str(Path(__file__).resolve().parents[2])
    if workspace_root not in sys.path:
        sys.path.insert(0, workspace_root)

    from custom_components.ha_agenthub.conversation import _strip_markdown

    yield _strip_markdown

    # Best-effort cleanup so other tests are not affected.
    for key in list(sys.modules):
        if key.startswith("custom_components"):
            del sys.modules[key]


def _load_cases() -> list[tuple[str, str]]:
    """Parse the corpus into (input, expected) pairs.

    Format:
      # comment lines start with '#'
      INPUT_LINE(s)
      <blank line>
      EXPECTED_LINE(s)
      ---
    """
    raw = CORPUS_PATH.read_text(encoding="utf-8")
    # Strip leading comment header
    cleaned_lines = []
    for line in raw.splitlines():
        if line.startswith("#"):
            continue
        cleaned_lines.append(line)
    body = "\n".join(cleaned_lines).strip("\n")

    cases: list[tuple[str, str]] = []
    for block in body.split("\n---\n"):
        block = block.strip("\n")
        if not block:
            continue
        parts = block.split("\n\n", 1)
        if len(parts) != 2:
            continue
        input_text, expected_text = parts[0], parts[1]
        cases.append((input_text, expected_text))
    return cases


CASES = _load_cases()


@pytest.mark.parametrize("input_text,expected_text", CASES)
def test_strip_markdown_corpus(input_text: str, expected_text: str) -> None:
    assert strip_markdown(input_text) == expected_text


def test_corpus_is_nonempty() -> None:
    assert len(CASES) >= 10, "corpus should cover the main markdown constructs"


@pytest.mark.parametrize("input_text,expected_text", CASES)
def test_integration_strip_markdown_parity(input_text: str, expected_text: str, integration_strip_markdown) -> None:
    """FLOW-MED-4: HA integration _strip_markdown must match the container sanitizer."""
    assert integration_strip_markdown(input_text) == expected_text


class TestStripMarkdown:
    """Tests for the strip_markdown TTS sanitization utility."""

    def test_empty_string(self):
        assert strip_markdown("") == ""

    def test_none_returns_none(self):
        assert strip_markdown(None) is None

    def test_plain_text_unchanged(self):
        text = "The weather today is sunny with a high of 72 degrees."
        assert strip_markdown(text) == text

    def test_strips_headers(self):
        assert strip_markdown("## Weather Today") == "Weather Today"
        assert strip_markdown("# Title\n## Subtitle") == "Title\nSubtitle"

    def test_strips_bold(self):
        assert strip_markdown("This is **important** info") == "This is important info"

    def test_strips_italic(self):
        assert strip_markdown("This is *emphasized* text") == "This is emphasized text"

    def test_strips_bold_italic(self):
        assert strip_markdown("This is ***very important***") == "This is very important"

    def test_strips_links(self):
        result = strip_markdown("Check [BBC News](https://bbc.com) for details")
        assert result == "Check BBC News for details"

    def test_strips_images(self):
        result = strip_markdown("![weather icon](https://example.com/icon.png)")
        assert result == "weather icon"

    def test_strips_inline_code(self):
        assert strip_markdown("Run `pip install`") == "Run pip install"

    def test_strips_code_blocks(self):
        text = "Example:\n```python\nprint('hello')\n```\nDone."
        result = strip_markdown(text)
        assert "```" not in result
        assert "print('hello')" in result

    def test_strips_bullet_lists(self):
        text = "Items:\n- First\n- Second\n- Third"
        result = strip_markdown(text)
        assert "- " not in result
        assert "First" in result

    def test_strips_numbered_lists(self):
        text = "Steps:\n1. First\n2. Second"
        result = strip_markdown(text)
        assert "1. " not in result
        assert "First" in result

    def test_strips_horizontal_rules(self):
        text = "Section one\n---\nSection two"
        result = strip_markdown(text)
        assert "---" not in result

    def test_strips_html_tags(self):
        assert strip_markdown("Hello<br>World") == "HelloWorld"

    def test_strips_bare_urls(self):
        text = "Visit https://example.com/long/path for more"
        result = strip_markdown(text)
        assert "https://" not in result

    def test_strips_blockquotes(self):
        assert strip_markdown("> This is a quote") == "This is a quote"

    def test_strips_strikethrough(self):
        assert strip_markdown("~~old~~ new") == "old new"

    def test_collapses_whitespace(self):
        text = "Hello\n\n\n\nWorld"
        result = strip_markdown(text)
        assert "\n\n\n" not in result

    def test_complex_web_search_response(self):
        text = (
            "## Weather in Berlin\n\n"
            "According to **Weather.com**, the current temperature is *15C*.\n\n"
            "- Humidity: 60%\n"
            "- Wind: 10 km/h\n\n"
            "Source: [Weather.com](https://weather.com/berlin)\n"
        )
        result = strip_markdown(text)
        assert "##" not in result
        assert "**" not in result
        assert "*" not in result
        assert "[" not in result
        assert "https://" not in result
        assert "- " not in result
        assert "Weather in Berlin" in result
        assert "15C" in result


class TestStripParentheticalAsides:
    """Tests for the strip_parenthetical_asides TTS sanitization utility."""

    def test_empty_string(self):
        assert strip_parenthetical_asides("") == ""

    def test_none_returns_none(self):
        assert strip_parenthetical_asides(None) is None

    def test_plain_text_unchanged(self):
        text = "The weather today is sunny with a high of 72 degrees."
        assert strip_parenthetical_asides(text) == text

    def test_single_parenthetical_removed(self):
        assert strip_parenthetical_asides("Hello (world) there") == "Hello there"

    def test_multiple_parentheticals_removed(self):
        text = "Start (first aside) middle (second aside) end"
        assert strip_parenthetical_asides(text) == "Start middle end"

    def test_multi_word_aside_removed(self):
        text = "Done. (I fixed the entity name.)"
        assert strip_parenthetical_asides(text) == "Done."

    def test_whitespace_collapsed_after_removal(self):
        text = "Hello  (world)  there"
        assert strip_parenthetical_asides(text) == "Hello there"

    def test_no_parens_unchanged(self):
        text = "No parentheses here at all."
        assert strip_parenthetical_asides(text) == text


class TestStripFollowupTag:
    """Tests for _strip_followup_tag trailing-whitespace tolerance."""

    def test_tag_with_trailing_newline(self):
        assert _strip_followup_tag("Hi? [FOLLOWUP]\n") == ("Hi?", True)

    def test_tag_without_trailing_whitespace(self):
        assert _strip_followup_tag("Hi? [FOLLOWUP]") == ("Hi?", True)

    def test_no_tag_returns_text_unchanged(self):
        assert _strip_followup_tag("Hi?") == ("Hi?", False)

    def test_non_string_passthrough(self):
        assert _strip_followup_tag(None) == (None, False)


class TestStreamedSpeechFilter:
    """StreamedSpeechFilter applies the collected-text cleanup (asides +
    [FOLLOWUP]) incrementally to mediated token streams."""

    def test_plain_text_crosses_stream_threshold_without_a_later_token(self):
        speech = StreamedSpeechFilter()
        text = "Your kitchen lights are now off and the hallway lamp is still on."
        assert speech.feed(text[:60]) == text[:60]
        assert speech.feed(text[60:61]) == text[60:61]
        assert speech.feed(text[61:]) == text[61:]
        assert speech.finish() == ("", False)

    def test_followup_prefix_is_released_when_it_becomes_plain_text(self):
        speech = StreamedSpeechFilter()
        first = speech.feed("The device name is [FOLL")
        assert first.rstrip() == "The device name is"
        assert first + speech.feed("OW ME].") == "The device name is [FOLLOW ME]."
        assert speech.finish() == ("", False)

    @pytest.mark.parametrize("marker", ["#", "######", "-", "+", "*"])
    def test_new_line_marker_waits_for_disambiguation(self, marker):
        speech = StreamedSpeechFilter()
        prefix = "The following devices are available."
        assert speech.feed(prefix + "\n" + marker) == prefix
        assert speech.feed(" **Office**") == "\nOffice"
        assert speech.finish() == ("", False)

    def test_aside_and_tag_in_one_token(self):
        f = StreamedSpeechFilter()
        spoken = f.feed("Sure (smiles) the light is on. [FOLLOWUP]")
        tail, followup = f.finish()
        spoken += tail
        assert "(" not in spoken
        assert "smiles" not in spoken
        assert "FOLLOWUP" not in spoken
        assert spoken.strip() == "Sure the light is on."
        assert followup is True

    def test_tag_split_across_tokens(self):
        f = StreamedSpeechFilter()
        spoken = "".join(f.feed(t) for t in ("Want more?", " [FOLL", "OWUP]"))
        tail, followup = f.finish()
        spoken += tail
        assert "FOLLOWUP" not in spoken
        assert "[" not in spoken
        assert spoken.strip() == "Want more?"
        assert followup is True

    def test_tag_followed_by_newline(self):
        f = StreamedSpeechFilter()
        spoken = "".join(f.feed(t) for t in ("Light is on.", " [FOLLOWUP]\n"))
        tail, followup = f.finish()
        spoken += tail
        assert "FOLLOWUP" not in spoken
        assert "[" not in spoken
        assert spoken.strip() == "Light is on."
        assert followup is True

    def test_aside_split_across_tokens(self):
        f = StreamedSpeechFilter()
        emitted = []
        for t in ("Sure", " (smi", "les) the light is on."):
            emit = f.feed(t)
            assert "(" not in emit
            assert "smiles" not in emit
            emitted.append(emit)
        tail, followup = f.finish()
        assert "".join(emitted) + tail == "Sure the light is on."
        assert followup is False

    def test_unclosed_paren_emitted_at_finish(self):
        f = StreamedSpeechFilter()
        emit = f.feed("Wait (checking")
        assert emit == ""
        tail, followup = f.finish()
        assert tail == "Wait (checking"
        assert followup is False

    def test_plain_text_full_output(self):
        f = StreamedSpeechFilter()
        spoken = "".join(f.feed(t) for t in ("Light ", "is on."))
        tail, followup = f.finish()
        assert spoken + tail == "Light is on."
        assert followup is False

    def test_markdown_markers_removed_char_by_char(self):
        text = "  # Status\n**Kitchen** light is `on`.\n* Hall: *off*\n- Porch -5 degrees. #home [FOLLOWUP]"
        f = StreamedSpeechFilter()
        spoken = "".join(f.feed(ch) for ch in text)
        tail, followup = f.finish()
        # The space before the tag is emitted before the tag is recognised.
        assert spoken + tail == "Status\nKitchen light is on.\nHall: off\nPorch -5 degrees. #home "
        assert followup is True
        assert f.emitted_chars == len(spoken + tail)

    def test_bold_wrapped_followup_tag(self):
        f = StreamedSpeechFilter()
        spoken = "".join(f.feed(t) for t in ("Frage? **[FOLL", "OWUP]**"))
        tail, followup = f.finish()
        assert (spoken + tail).strip() == "Frage?"
        assert followup is True

    def test_lone_asterisk_between_spaces_kept(self):
        f = StreamedSpeechFilter()
        spoken = f.feed("Five times three: 5 * 3 = 15, so **fifteen** it is.")
        tail, _ = f.finish()
        assert spoken + tail == "Five times three: 5 * 3 = 15, so fifteen it is."

    @pytest.mark.parametrize(
        "splits",
        [
            (1,),
            (3, 7, 11),
            (2, 5, 9, 14, 20, 27),
            (6, 13, 21, 34, 55),
            (4, 8, 16, 32, 64),
        ],
    )
    def test_incremental_output_matches_whole_text(self, splits):
        text = (
            "## Plan\n**Kitchen** is `on`, 5 * 3 = 15.\n* Hall: *off* (dimmed)\n- Porch -5 degrees. Ok?**[FOLLOWUP]**"
        )
        whole = StreamedSpeechFilter()
        expected = whole.feed(text)
        expected_tail, expected_followup = whole.finish()
        expected += expected_tail

        f = StreamedSpeechFilter()
        bounds = [0, *[s for s in splits if s < len(text)], len(text)]
        spoken = "".join(f.feed(text[a:b]) for a, b in itertools.pairwise(bounds))
        char_f = StreamedSpeechFilter()
        char_spoken = "".join(char_f.feed(ch) for ch in text)
        tail, followup = f.finish()
        char_tail, _ = char_f.finish()

        assert spoken + tail == expected
        assert char_spoken + char_tail == expected
        assert followup is expected_followup is True
        assert "*" not in expected.replace("5 * 3", "")
        assert "FOLLOWUP" not in expected

    def test_short_output_counts_emitted_chars(self):
        f = StreamedSpeechFilter()
        assert f.feed("  Hi") == ""
        assert f.emitted_chars == 0
        tail, _ = f.finish()
        assert tail == "Hi"
        assert f.emitted_chars == 2

    def test_all_aside_output_emits_nothing(self):
        f = StreamedSpeechFilter()
        assert f.feed("(smiles warmly at the user)") == ""
        tail, _ = f.finish()
        assert tail == ""
        assert f.emitted_chars == 0
