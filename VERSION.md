# Version

**Current Version:** 3.21.5

## Recent Changes

(tracking changes since 3.21.5)

## Version History

### 3.21.5 (PATCH) -- aliases and new commands after a question

- Device agents now see up to five Home Assistant aliases per candidate.
  A name such as a common mishearing can be matched to the device it
  belongs to, instead of ending in "device not found" (fa36a52).
- A complete new command given while the assistant waits for an answer
  goes to its own agent and keeps its own action. "Close the blinds"
  after a question about lights no longer turns into "switch off". Short
  answers still reach the agent that asked (fa36a52).
- Waiting for voice recordings that finish at the same moment no longer
  hangs. This only affected the test suite (644384c).

### 3.21.4 (PATCH) -- reliable alarms, todo lists and cache updates

- Editing a recurring alarm now tolerates malformed saved metadata. If the
  stored time zone is invalid, the alarm uses UTC for both the time and
  the zone label (6a75e6d, 061d425).
- A failed Home Assistant todo read now reports an error. It cannot make
  a list appear empty or select items from another list for completion
  or removal (57691e4).
- Current weather and forecast requests with explicit entity IDs only
  accept weather entities (60f995f).
- Failed vector replacements preserve the previous entries. The first
  semantic routing search no longer blocks later cache updates. Empty ID
  filters return no rows, and both stores support an offset without a
  page limit (778f6b7, 800decd).
- A failed settings write no longer leaves a plugin marked as loaded.
  Plugins enabled from saved paths can be disabled and enabled again
  without losing their file location (dccf741).
- Added Chromium regression tests for the dashboard and expanded backend
  tests for voice, device actions, reminders and recovery. CI now enforces
  95% Python line coverage and reports branch coverage separately
  (832d6b4, fae9342, 0d013d5, 3654c04, 0901fe8).

### 3.21.3 (PATCH) -- dashboard navigation and provider credentials

- Dashboard messages are visible again, including long errors on small
  screens. The dashboard now initializes components and starts polling
  once per page load (05db372, 5c07ed6).
- The command palette supports keyboard focus, scrolling and Escape.
  Cache actions ask for confirmation, use the selected tier and report
  failures. The obsolete custom-agent reload command was removed because
  saving already reloads the agents (7b28ea3, c446a8d).
- Settings search returns to the selected category when cleared. Direct
  links and browser history work again. Mobile menus, category tabs and
  Memory navigation stay accessible on narrow screens (6d7eed6, 2df4af0,
  01189c9).
- Setup can test a custom OpenAI-compatible provider without an API key.
  Keyless endpoints remain visible in Settings. Save changes to the custom
  provider or Ollama connection before testing them (9242cb2, baf243a).
- Changing the custom provider URL clears its previous API key and extra
  headers. Re-enter credentials for the new endpoint. A trailing slash alone
  keeps the credentials. General settings omit these headers and reject
  writes to the custom URL and headers. API clients should use
  `PUT /api/admin/llm-providers/custom-openai` instead (baf243a, b7b3a00).
- Updated the Python base image, ddgs, pydantic-settings, the transformers
  minimum, pytest-xdist, uv and the release action (#254 through #260).

### 3.21.2 (PATCH) -- better routing for spoken device choices

Fix in 556019b

- When an agent asks which device to control, the existing classifier can
  compare a misheard reply with the device names in the spoken question.
  The model still decides whether the reply answers it or changes the topic.
- Both streaming and non-streaming replies retain the final spoken order.
  Noise restores the pending choices on the same device and conversation.
- The `classify.conversation_turns` trace span reports `offered_choice_count`
  for pending questions. A zero count means no structured choices were sent.

No additional LLM calls, cache changes, new settings or database migration
are required. The request processing order is unchanged.

### 3.21.1 (PATCH) -- forecast dates and faster voice replies

Fixes in 7ccd5b0

- Single-day forecasts use local weekdays and dates. Speech and display show
  the requested day or report that it is unavailable.
- Opening and closing covers can be acknowledged as soon as motion in the
  requested direction is detected. Motion is distinct from confirmed completion.
- Calendar reminders keep all enabled events, including all-day events. If
  wording takes longer than 800 ms per reminder, the existing text is used.
- Stateless AI tasks retain explicit length, count, format and tone requests
  when the task is condensed. Single quips are prompted to stay concise.
- Concurrent satellite tests isolate database visibility locks per event loop.

Request order, cache behavior and speaker thresholds are unchanged. No
configuration changes or database migration are required from 3.21.0.

### 3.21.0 (MINOR) -- multiroom voice, Music Assistant and personal memory

**Upgrade**

Back up the full `/data` volume before starting the new container. The database migrates automatically from schema 59 to 64. Update the Home Assistant integration through HACS as well to receive the bridge changes. Review `memory.scope` on shared installations. Existing global memory settings remain global.

**Voice and conversations**

- The Home Assistant bridge separates simultaneous requests by conversation, device and user. AgentHub reuses registry and satellite lookups, streams replies earlier and avoids repeating the request in filler speech (327d6c3, 154bd0f, 5396355).
- Satellite profiles expose device capabilities, current playback, linked players and preferred players. The dashboard shows device links and idle remote Music Assistant connections (72d744d, 8a7cc43, 65a64c3, 233d7e5).
- Conversations keep separate local histories. A recognized speaker can continue a topic across multiple rooms within five minutes when the destination has no active conversation or pending question. The model adjusts spoken detail to the request (7cffff4, b01c46e, 7b637c5, c6e0d49).
- Personal lighting and playback defaults, personal facts and shared household facts can be managed from the dashboard. Private records require a mapped dashboard identity (162789c, fa93e74).

**Playback, timers and diagnostics**

- Transfer an active Music Assistant queue, group players across rooms, select playback by floor or area label and ask for the current song or artist. The dashboard includes multiroom diagnostics (e91eeda, 3247053, 0639fbf, c26aa94, 73ec016).
- Manage native satellite timers across rooms and see live countdowns, target traces and diagnostics. Announcements can target selected rooms and Assist satellites. Intercom remains device-managed (5d97de2, a8ccb23, c128e93, 5fe73ba, a7a6c00).
- View per-satellite processing percentiles and on-demand Assist pipeline timings. Latency uses the reported end of speech when available (1edd942, 0336681, 2eb862c).
- Weather replies can carry device-specific visual data. Display rendering still requires a compatible adapter (a0e4f5d).

**Dependencies**

- Update the Python base image, LiteLLM, RapidFuzz, OpenTelemetry API, pytest, uv, CodeQL and the release action (6580a7f, #245, #246, #247, #248, #250, #251, #252, #253). Refresh the Linux lock for both architectures, require patched filelock and transformers versions and remove the unused Pillow runtime dependency.

### 3.20.1 (PATCH) -- dependency refresh and a lint fix

(commits e68ab27, deca31d, 67a07c8, 17bc63c, 1bfacf3, 2005349, ff8cbd3, a631c7b, 2858212, 31095eb, cec0956; PRs #228-#235, #243, #244)

- Deps: fastapi 0.143.3 to 0.162.4 (the hashed `container/requirements.lock` is regenerated for both platforms); container base image `python` moves to digest `935c3c5`; dev tooling ruff 0.17.6, mypy >= 2.4.1, pytest-asyncio >= 1.5.0, tzdata >= 2026.6.
- CI: GitHub Actions bumps (`home-assistant/actions/hassfest`, the CodeQL action group, `softprops/action-gh-release` 3.0.4, `docker/login-action` 4.8.0).
- Fix (agents): the music service-data builder folds the nested `repeat_set` check into its `elif` (ruff SIM102); behavior is unchanged.
- Docs: code navigation moves from jcodemunch to Gortex in `AGENTS.md`; the Haru-4B full-duplex voice evaluation joins the backlog.
- Upgrade: pull the new image; no migration, no settings change. The integration only changes its version string.
- Verification: full gate `scripts/ci.py` (Ruff, self-docs and card sync, lock check for x86_64 and aarch64, container suite 5892 passed with coverage 87.08%, bridge suite 337 passed, bandit, pip-audit for both lock files, docker build and smoke test, Trivy with 0 unignored HIGH/CRITICAL findings); mypy stays report-only. The first gate run lost one xdist worker (`worker crashed` in `test_voice_recordings.py`, no assertion failure; the file passes alone) and was rerun clean. Not verified: behaviour on the live instance with fastapi 0.162.4.

### 3.20.0 (MINOR) -- truthful replies, better device recall, no LLM call for a bare wake word

(commits 8391de3, ee1d683, 34836f7, eecbb10, ab23926, 55982c9, 28322a6, b18bac0; issues #237-#242; from a review of 105 live requests 2026-11-14 to 20)

- Fix (orchestrator, #237): the personality mediation no longer invents follow-up questions or offers. A mediated or merged `[FOLLOWUP]` counts only when an organic follow-up was rolled; before, "Timer auf zwölf Minuten" got an invented question and the answer "Ja" started a second timer. Results with an unverified action are localized instead of personality-mediated, so "not confirmed yet" is no longer spoken as done; prompts keep hedges and speak in the first person.
- Fix (entity, #238): keyword recall uses the previous user turn only while a question is pending ("Estisch einschalten" after an Ambiente command recalled only Ambiente lights); a fuzzy name-hit class recovers speech-to-text misspellings (>= 6 characters, rapidfuzz ratio >= 0.85); config/diagnostic entities and outranked unavailable entities (a satellite LED ring) leave the candidate list; single-digit entity_id tokens give no identity hits; HA voice aliases are read from the entity registry (`config/entity_registry/get_entries`); a single exact name match gets a prompt hint (the LLM still picks).
- Fix (agents, #239): pause or stop on an idle, off or standby player is sent without waiting for an unreachable state ("Nothing is playing on X"); idle after a pause from playing counts as reached; unavailable lights are not called and the reply says so.
- Fix (orchestrator, #240): an `ai_task` from an automation gets a classifier context hint, and a domain agent's clarifying question is re-dispatched once to the general agent instead of becoming the automation's text.
- Feature (llm, #241): `llm_provider_call` spans record `attempts`, `backoff_ms`, `total_ms`, `usage_track_ms` and `error` (`timeout`/`empty`). LiteLLM calls pass `max_retries=0`, so the OpenAI SDK no longer retries up to twice on its own past the turn deadline.
- Feature (orchestrator, #242): a transcript that is only the configured wake word is finalized as noise without the classifier LLM call (`noise_reason: wake_word_only`); fillers over 15 words, with several sentences or a label prefix are dropped; the general agent uses at most two web searches per request.
- Fix (voice): upstream re-uploaded the speaker model on 2026-11-19 (only the ONNX `producer_version` header changed, weights identical), which broke the image build and the runtime download checksum; the pinned SHA-256 and size are updated. Stored voice profiles stay valid.
- Docs: drift fixes in api-reference, architecture, troubleshooting and user-guide (HA aliases are read now).
- Upgrade: no migration. Entity `entity_category` and HA aliases arrive with the next entity-index sync.
- Verification: new regression tests per issue (mediation guard, recall, state verification, ai_task re-dispatch, span timing, wake word, filler); full gate `scripts/ci.py` (see release notes). Not verified: behaviour on the live instance.

### 3.19.4 (PATCH) -- the integration loads on Home Assistant cores without voluptuous_openapi

(commit 25bd24f)

- Fix (integration): Home Assistant replaced voluptuous with probatio and no longer ships `voluptuous_openapi`. Setting up the config entry failed with `ModuleNotFoundError: No module named 'voluptuous_openapi'` while loading the AI Task platform. The bridge now uses `probatio.to_openapi` for AI Task structures and `probatio` schemas in the config flow and the activity WebSocket command, and falls back to `voluptuous`/`voluptuous_openapi` on older cores (minimum stays 2025.8.0).
- Upgrade: update the integration through HACS and restart Home Assistant; no container change, no migration.
- Verification: bridge suite 337 passed with `probatio` mocked; `probatio` 0.13.0 checked directly (`Schema`, `Required`, `Optional` with defaults, `to_openapi` with `custom_serializer`); full gate `scripts/ci.py` (Ruff, self-docs and card sync, lock check, container suite 5739 passed with coverage 87.00%, bridge suite 337 passed, bandit, pip-audit, docker build and smoke test); its Trivy step timed out in the secret scanner and was rerun as `trivy image --scanners vuln --timeout 20m` with 0 HIGH/CRITICAL findings. Not verified: setup on a real Home Assistant core with probatio.

### 3.19.3 (PATCH) -- another speaker's turns no longer steer routing

(commits f71ad58, 7731f57; issue #236)

- Fix (orchestrator): on a shared satellite Home Assistant reuses the conversation id for minutes and across household members. A room-only command ("Küche einschalten") was routed to climate-agent as a fan request, because the history held another person's fan requests plus the hint "the previous turn was handled by climate-agent". Stored turns now carry their time and the identified voice speaker. When the current speaker is identified and differs from the speaker of the last turn, that other speaker's exchanges, the recently-used-entity hints and an open clarifying question addressed to them are dropped before classification and dispatch (`turn_scope` trace span). Turns without an identified speaker are kept.
- Fix (orchestrator): the current request has priority over the history. The previous-agent routing hint is given only when the newest turn is at most 120 s old or a clarifying question is open; older history is sent as background only (`history_fresh` on the `classify.conversation_turns` span). RULE 3 of the classifier prompt classifies a self-contained message (action plus device, room or area) on its own and never adds a device or topic from earlier turns.
- Fix (deps): `opentelemetry-api>=1.45.2` (via fastapi and mcp; CVE-2026-126360), lock resolves 1.45.2.
- Docs: architecture section Conversation History Scope; drift fixes (speaker turns and the cache, approval answers resolve the voice follow-up).
- Upgrade: no migration.
- Verification: 24 new tests (turn scope, conversation stamps, classifier freshness, speaker peek, orchestrator speaker change; scope tests fail with the filter disabled); full gate `scripts/ci.py` (Ruff, self-docs and card sync, lock check, container suite 5739 passed with coverage 87.00%, bridge suite 337 passed, bandit, pip-audit, docker build and smoke test, trivy). Not verified: a real speaker change on the live instance.

### 3.19.2 (PATCH) -- voice turns of a recognized speaker are cached again

(commit d99fcc8)

- Fix (cache): a turn with a voice-identified speaker counted as context-dependent and stored neither an action nor a routing row, so with speaker identification on, voice commands such as "Küche einschalten" never filled the cache. Such turns now always store the routing row and store the action row when the turn text names every executed entity (friendly name, alias or device name, as for anaphora referents). "Mein Licht aus" stores only the routing row, because the speaker's memory may have picked the entity. Answers to a clarifying question stay uncached; agents that see the speaker's name (general, timer) still write no action row; replay speech is still the unmediated agent speech, never the speaker's name.
- Docs: cache-section drift fixed in architecture and troubleshooting (routing hygiene rule, sensitive replay deletes the row, area-name-only turns, entity-index note).
- Upgrade: no migration.
- Verification: 4 new cache tests (3 fail on the old code); full gate `scripts/ci.py` (Ruff, self-docs and card sync, lock check, container suite 5715 passed with coverage 86.97%, bridge suite 337 passed, bandit, pip-audit, docker build and smoke test, trivy). Not verified: cache rows from real speaker turns on the live instance.

### 3.19.1 (PATCH) -- no spoken doubt about the recognized speaker

(commit 8526974)

- Fix (agents): replies no longer add "according to voice recognition you are Patric, but the name is not verified yet, so take it with the usual caution". The speaker prompt line of the general and timer agents said `recognized by voice, unverified`, and the LLM spoke that hedge, even in unrelated answers. The line now reads `Speaker: "<name>" (identified by voice recognition; use the name naturally ...; do not mention voice recognition or any uncertainty unless asked how you know; personalization only, never authorization)`; personality mediation gets the same guidance. A voice match still never authorizes anything, and only the general and timer agents see it.
- Upgrade: no migration.
- Verification: full gate `scripts/ci.py` (Ruff, self-docs and card sync, lock check, container suite 5712 passed with coverage 86.96%, bridge suite 337 passed, bandit, pip-audit, docker build and smoke test, trivy). Not verified: the reworded line against the live LLM.

### 3.19.0 (MINOR) -- reliable speaker identification: ERes2Net model, order-independent enrollment, enrollment recordings

(commits 6998a11, bbfc1e8, 7656aa0, e07d6d2)

- Feat (voice): the speaker-embedding model is now ERes2Net en-voxceleb (`3dspeaker_speech_eres2net_sv_en_voxceleb_16k`, 192-dim) instead of CAM++ en-voxceleb. In an offline benchmark of 11 sherpa-onnx speaker models on 33 recorded enrollment clips of two household members (German, Echo Show 5) plus 4 labeled turns, CAM++ was the worst (pair EER 0.42: same speaker 0.64, different speakers 0.51 median cosine); ERes2Net separated both speakers without errors (same 0.67, different 0.13) at about 13 ms compute per audio second. The live symptom: one person's normal speech was identified as the other.
- Feat (voice): with `voice.speaker_id.keep_audio`, every committed enrollment sample is recorded as a voice turn with status `enrolled`, linked to its sample, playable and filterable (**Enrollment samples**) on the Voice Profiles page. Rejected, aborted and unconfirmed enrollment turns record nothing.
- Feat (voice): profiles survive a speaker-model change. Recordings linked to a sample (enrollment recordings and assigned turns) are re-embedded with the current model once at startup (speaker identification enabled, engine ready) and via **Re-embed recordings** / `POST /api/admin/voice/reembed` (`{reembedded, skipped, failed}`; 409 `reembed_running`, 503 `engine_unavailable`); `GET /api/admin/voice/status` reports `reembed`. Samples whose link was cleared (deleted on purpose) are not re-created.
- Fix (voice): enrollment no longer depends on who enrolls first. An armed enrollment or an admin assignment stores a sample that sounds like another profile with a `closer_to_other` warning (result fields `warning`, `warning_name`, `warning_score`; banner count) instead of rejecting it as `rejected_other_speaker`, which is removed. Before, the second person's typical samples were dropped and their profile kept only atypical ones. `rejected_too_short`, `rejected_inconsistent` and the session outlier review are unchanged. The sample list reports `overlap` (centroid cosine to each other profile) and flags samples whose closest other profile scores at least as high as their own fit.
- Fix (deps): `soupsieve>=4.0.0` (beautifulsoup4 via wikipedia; CVE-2026-126190), lock resolves 4.1.
- Docs: drift checks of API reference, configuration, user guide, troubleshooting and architecture (voice sections) against the code; findings verified and fixed.
- Upgrade: migration 57 sets `voice.speaker_id.threshold` 0.45, `margin` 0.15 and `enroll_min_similarity` 0.5 for every stored row, customized values included (values tuned for CAM++ do not carry over). Samples of the old model are ignored; profiles enrolled with recording on are rebuilt automatically at startup, all others show "not enrolled" and must be reset and enrolled again.
- Verification: full gate `scripts/ci.py` on the merged tree (Ruff, self-docs and card sync, lock check, container suite 5712 passed with coverage 86.96%, bridge suite 337 passed, bandit, pip-audit, docker build and smoke test, trivy); real ERes2Net model embedded real recordings inside the image; test image with the enrollment fix deployed live and used for a fresh enrollment (recordings stored, warnings shown). Not verified: the ERes2Net build on the live instance, identification on satellites other than the Echo Show 5, and the startup re-embed against live data.

### 3.18.0 (MINOR) -- strip a spoken wake word from voice input

(commits 9d0f218, 866422e, 9f6faca, 08beea0, f42422f)

- Feat (conversation): new setting `voice.wake_words` (comma- or newline-separated phrases, empty by default = off; Settings page, category Voice). Voice setups that pass the whole utterance including the wake word to speech-to-text, so short commands are not clipped, sent "Alexa, schalte Küche ein" unchanged into cache, classification and agents: exact cache keys differed from the wake-word-free form and the wake word could be read as a device name (Alexa/Echo media players). The HA conversation routes (REST, SSE, WebSocket) now remove one configured wake phrase from the start of the text before anything else sees it: case-insensitive, whole words only ("Alexander" does not match "alexa"), tolerant of STT punctuation ("Hey, Jarvis!" matches "hey jarvis"), longest phrase wins, and the original text is kept when nothing would remain. The trace root span records `wake_word_stripped`. Dashboard chat, AI tasks and background turns are not touched. The settings API rejects values over 500 characters. Applies without a restart (settings cache, up to 60 s).
- Deps: torch 2.15.0, uv 0.13.7, python-multipart, sentence-transformers and certifi updates, CodeQL action group update.
- Upgrade: migration 56 seeds `voice.wake_words` empty; nothing changes until it is set. Do not list a wake word that is also the name of one of your devices ("Alexa lauter" would become "lauter").
- Verification: 39 new unit and route tests; full gate `scripts/ci.py` on the release tree (Ruff, self-docs and card sync, lock check, container suite 5667 passed with coverage 86.93%, bridge suite 337 passed, bandit, pip-audit, docker build and smoke test, trivy). The first docker build failed on a transient package download and passed on re-run. Not verified: a real spoken command with the wake word on a live instance.

### 3.17.2 (PATCH) -- timers survive HA outages, distinct unnamed timers, home time zone, slat position on blinds

(commits 5d3b35d, a8883cf, 727a34d)

- Fix (timer): a timer or alarm that comes due while Home Assistant is unreachable (restart, update) no longer disappears. It stays pending, retries every 15 s and rings up to 5 minutes late; afterwards it is marked missed and one missed notice is sent once Home Assistant is back. Before, the failed ring was marked fired and the alarm was lost silently. An HTTP error or a timeout after the request was sent is not retried, so nothing rings twice. A recurring alarm schedules its next occurrence exactly once. Each ring now first checks that Home Assistant answers (`GET /api/`). The missed notice reads "While AgentHub or Home Assistant was offline, these were missed: ...". Audit FIX-22.
- Fix (timer): unnamed timers are stored with a duration label ("5 minutes timer") instead of "timer", so several unnamed timers no longer collide: cancel, pause, resume, finish and extend ask which one is meant and list the time left, and snooze no longer cancels other running timers. Duration references ("the 5-minute timer", "Fünf-Minuten-Timer") and the new `timer_duration` selector find the timer. Cancelling an alarm accepts relative and date-only selectors ("cancel my alarm for tomorrow" only considers that day), an alarm with a day but no time asks for the time instead of ringing at midnight, and every-other-week alarms first ring on the nearest listed weekday. Timer prompt updated. Audit FIX-11 (PKG-10).
- Fix (timer): missed-timer notices, the Timers page (scheduled time and history) and memory date labels use the Home Assistant time zone instead of the container's UTC. `GET /api/admin/timers` returns a `timezone` field. Audit FIX-12 (PKG-11).
- Fix (agents): blinds whose slats only accept a position (SET_TILT_POSITION without OPEN_TILT/CLOSE_TILT, for example free@home, `supported_features` 143) open and close the slats with tilt position 100 / 0 instead of answering "does not support tilting" (live trace 7be721310bb1456c).
- Tests: scheduler tests poll with real time instead of event-loop yields (a recurring-alarm test failed once on a slow CI runner).
- Docs: timers in the user guide and troubleshooting, the timer endpoints in the API reference (response shapes, PATCH and DELETE contracts), the slat-position fallback in user guide and architecture.
- Upgrade: no migration. Timers already stored as "timer" are treated as unnamed and labelled by their duration.
- Verification: container suite 5623 passed on the merged tree; drift checks of user guide, troubleshooting, API reference and architecture against the code (no contradictions); full gate `scripts/ci.py` on the release commit. Not verified: a real Home Assistant outage and the new timer phrasings by voice. Known gaps: paused timers are not listed on the Timers page, extending a paused timer fails, the edit dialog uses the browser's time zone.

### 3.17.1 (PATCH) -- own entity names include integration names

(commit e649469)

- Fix (entity): an entity's own name is now what Home Assistant's `entity_name()` returns: the user-set registry `name`, else the integration's `original_name`. 3.17.0 used only the user-set name, so entities named by their integration (free@home: `light.wohnzimmer` "Wohnzimmer", `cover.kuppel_bad`, the Wohnzimmer radiators, the actor switches) kept the device-prefixed `friendly_name`, and HA's entity settings offered no way to fix it because they already showed the own name. The exact "<device name> <own name>" check and the per-domain collision guard are unchanged; integration names shared by several entities of a domain (for example "Konnektivität" on every Alexa) keep HA's full name. On the live data, 28 of 28 device-prefixed controllable entities get their own name. The container log line reads `... own entity names from HA registry`.
- Upgrade: no migration. The first entity sync renames the affected entities and deletes their cache rows with reason `entity_name_changed`.
- Verification: container suite 5516 passed; the naming code run on the live Home Assistant registry (read-only); Entity Index match preview on a local instance against the same Home Assistant with `agent_id` light-agent, cover-agent and climate-agent: 15 of 15 queries resolve to the expected entity by its own name (`exact_friendly_name`, one match). Full gate `scripts/ci.py` on the release commit.

### 3.17.0 (MINOR) -- own entity names under HA 2026.11 naming, separate mediation and merge reasoning, docs aligned with the code

(commits 21308af, 3cf0207, ed65471, e88e858)

- Feat (entity): an entity the owner named is matched, listed and spoken by its own name. Since Home Assistant 2026.11 the `friendly_name` of a renamed entity is "<device name> <own name>" (for example "Dimmer (Unterverteilung Gäste) (ABB700C7FF30) Wohnzimmer"), and AgentHub indexed that string unchanged, so technical device names reached keyword recall, candidate lists and replies. The index now uses the registry's user-set name when the `friendly_name` is exactly that composition; integration-named entities, a device's main entity, names HA's migration froze, `homeassistant: customize` names and older HA versions keep HA's name. A collision guard keeps HA's names when own names would clash within a domain. The user names come from the existing `config/entity_registry/list` read (no new HA call). An index name change deletes the entity's cache rows with the new reason `entity_name_changed`; expect one batch of these on the first sync after the upgrade. State queries and device lists of the light, cover, climate, media, music, security and vacuum agents, presence queries and wake-briefing sensors use the same name. The Entity Index page and match preview show the index name and, when different, HA's `friendly_name` (`ha_friendly_name`).
- Feat (llm): personality mediation and the multi-agent merge get their own reasoning setting: `mediation.reasoning_effort` (mediation, streamed and blocking, and template localization) and `mediation.merge_reasoning_effort` (merge), values none, low, medium, high. Both are seeded empty, which inherits the orchestrator agent config as before, so nothing changes until set. `mediation.*` settings now apply without a restart, and every `llm_provider_call` span records the effective `reasoning_effort`. The Personality page has two dropdowns (with a hint when litellm does not list the model as reasoning-capable) and no longer allows saving before the page has loaded, which could overwrite the personality prompt with empty values.
- Docs: drift checks of architecture, API reference, configuration, project definition, troubleshooting and user guide against the code, with every finding re-verified and fixed: endpoint paths, request bodies, response fields and status codes; which settings apply without a restart; seeded keys without effect and unseeded keys; seeded agent defaults; the dashboard pages and settings categories as they exist (no alias editor, no visibility-rule editor, no timer or event creation in the dashboard); request-flow and matching-pipeline order. Known limitation documented: Home Assistant voice aliases are not read today.
- Upgrade: no migration. The two mediation settings rows are seeded on start. The first entity sync re-embeds only entities whose name changes.
- Verification: container suite on each feature branch (entity names: 5483 passed; mediation reasoning: 5458 passed), and the full gate `scripts/ci.py` on the release commit (container suite 5515 passed, coverage 86.81%, bridge suite 337 passed, Ruff, self-docs and card sync, lock check, bandit, pip-audit, docker build and smoke test, trivy). Not verified: real HA 2026.11 registry payloads, the Entity Index and Personality pages in a browser, and a provider call with `reasoning_effort` none for mediation.

### 3.16.0 (MINOR) -- presence agent, camera streams on screens, calendar and ai_task fixes, ring sounds, timer history

(commits bfaee21, 0468da3, e938af8, 0f56333, d9123fc, c972b85, d816ba8, 907de7e, 68eac83, c251b0b, f187862, cabb551; PRs #217, #218, #219, #220)

- Feat (agents): new read-only `presence-agent` answers "who is home", "how many people are home", "is Laura home" and "where is Patric" from live `person.*` state (and a named `device_tracker.*`): home, not home, or the zone name; counts include visible persons only; coordinates are never spoken; an unknown and a hidden person get the same answer. DB-gated and seeded disabled (personal location data, opt-in on the Agents page); migration 54 adds the config row and the `person` / `device_tracker` visibility rules. Routing examples in all five orchestrator example files. Live traces bde6053f8481421f and 64b3634a5ab5433e had sent these questions to general-agent, which had no presence access.
- Feat (agents): the media-agent shows a camera on a screen ("show the doorbell camera on the TV", also with "turn on the TV first"). New action `play_camera` resolves the camera (camera domain only, deterministic resolver, visibility honored) and the target player and calls `camera.play_stream` (HLS); `play_media` with a content id that exactly names a visible camera takes the same path and also plays URLs and `media-source://` items. A target that is off or in standby is turned on first (at most 4 s). Targets HA reports as unavailable, audio-only (`speaker` for video) or without `PLAY_MEDIA`, and cameras without a stream, are refused with a specific reason; an unknown or ambiguous camera gets a question. Migration 55 adds `domain_include camera` to the media-agent where it already had include rules. Live traces 4c09c7bb8a454c38 and 4b51ce5b47c44d55 failed with "play media failed" because the camera name was sent as the content id.
- Feat (agents): streams prefer Google Cast players. When the target is not a Cast entity and exactly one visible, available Cast player of the same device exists (same manufacturer, model and name, a lookup through `integration_entities('cast')` and the device registry, cached for 300 s), the stream goes to that player while the answer keeps the name the user used; a `stream_target_substituted` span records it. Several or no matches keep the target; Music Assistant wrappers (`speaker`) are never chosen; a box in standby is woken through the original entity. New setting `media.stream_prefer_cast` (default on, seeded on startup). A stream rejected with "Invalid media type" names the Cast option in the answer. Found on a real Android TV box: only its Cast entity plays HLS as video, the Android TV Remote entity rejects the media type and a Music Assistant player starts only the audio.
- Fix (agents): calendar week and date-range queries ("Termine diese Woche") work. The calendar candidate list told the LLM to ask which calendar, and its question was dropped because it did not end in `?`. Agents without entity actions (calendar, lists, timer) now receive the recalled entities as optional context, every agent's time context carries the weekday, the calendar prompt has week rules and few-shots, and a short reply whose question leads it counts as a clarification (voice follow-up) instead of a parse error. A real parse miss logs the raw LLM output and says what to add. Live traces 169b477c82814280 and de3ebb58c0f146f5.
- Fix (agents): an AI task (`source="ai_task"`) is a one-shot generation. The general-agent gets an AI-task addendum (words such as "always" or "only" describe the format of this result, never a standing rule), and the session-memory search is skipped for stateless task turns (`memory_retrieval` span: `skipped`, `skip_reason=stateless_task`). A recurring automation prompt had been refused as a standing-behavior instruction in 3 of 12 runs (trace c329d0dd1c0240fd).
- Feat (agents): timers play a three-chime sound (about 6 s) and alarms their own four-beep sound (about 7.5 s) as the satellite pre-announce sound, with a chime fallback on media players; active only with `sound_base_url` set in the notification profile (`ring_sounds_enabled` switches it off). Files are generated by `scripts/gen_ring_sounds.py` and served from `/dashboard/static/sounds/` (PR #217).
- Fix (agents): `music_assistant.play_media` is cut off after 6 s and the player polled 2 s more, so a slow start is reported as "still loading" instead of a dispatch timeout; new `media_stop` action; commands to `unavailable` players are refused; music-agent is declared `expected_latency="high"` so the interim filler is spoken (PR #218).
- Feat (dashboard): `GET /api/admin/timers/history` and a History section on the Timers page list fired, missed and cancelled timers and alarms of the last 30 days; finished rows older than 30 days are purged at startup and at most every 6 hours (PR #219).
- Deps and CI: ten more filelock advisories ignored with reasons in `PIP_AUDIT_IGNORED` (PR #220); ruff 0.17.x (`TimeoutError` builtin in the bridge), aiohttp floor `>=3.14.5`, pytest-mock, uv and setuptools floors, and the docker/login, hassfest, setup-python and CodeQL action bumps.
- Upgrade: migrations 54 (presence-agent, disabled) and 55 (camera visibility for the media-agent) run on start; enable the presence-agent on the Agents page if wanted.
- Verification: full gate `scripts/ci.py` on the release branch (container suite 5426 passed, coverage 86.67%, bridge suite 337 passed, Ruff, self-docs and card sync, lock check, bandit, pip-audit, docker build and smoke test, trivy); the HA template for the Cast lookup rendered against the real Home Assistant and parsed (80 players); `camera.play_stream` called directly on three entities of a real Android TV box (Cast: video in 2.1 s; Android TV Remote: rejected; Music Assistant: audio only). Not verified: the voice paths of the presence, camera and Cast features through the agents, the calendar and AI-task fixes with a real LLM, and `media_stop`.

### 3.15.0 (MINOR) -- recorded voice turns as an enrollment source, dependency advisories

(commits c394555, 845eac0; PRs #212, #211)

- Deps (container image): setuptools 84.0.0 -> 84.2.1, floor `>=84.1.0` (pip-audit: GHSA-xmj3-9gf7-h52w); `container/requirements.lock` regenerated. filelock 3.32.7 (CVE-2026-112940, CVE-2026-112913, CVE-2026-112907, fixed in 4.2.1) stays, because every litellm release requires `filelock<4.0`; the three advisories are ignored with reasons in `PIP_AUDIT_IGNORED` (`scripts/ci.py`, mirrored in pre-commit and `local-ci.ps1`; the Trivy gate reads the same set from `.trivyignore`): two affect only `ReadWriteLock`, which no installed dependency uses, one only Windows soft locks.
- Feat (voice): opt-in recording of voice turns for enrollment from real requests. With `voice.speaker_id.keep_audio` (default off) every identified or unknown turn that produced an embedding and was confirmed by the bridge (aborted turns are deleted again; turns before the first profile exists are recorded as `no_profiles`) keeps its VAD-trimmed speech as a 16 kHz mono WAV in `<data dir>/voice_turns/` plus a `voice_turns` row (result, embedding, model, linked trace; migration 53), recorded in the background without delaying the turn; enrollment turns are never recorded. The Voice Profiles page gets a "Recorded Turns" section (playback, transcript linked to the trace, filters, delete one or all) where a turn is assigned to a profile as a sample without an armed enrollment; the enrollment guard runs and a rejection can be overridden ("Assign anyway"). New admin endpoints `GET/DELETE /api/admin/voice/turns`, `GET .../turns/{id}/audio`, `POST .../turns/{id}/assign`, `DELETE .../turns/{id}`; `GET /api/admin/voice/status` adds `keep_audio`, `audio_retention_days`, `recorded_turns`. Recordings expire after `voice.speaker_id.audio_retention_days` (default 30, 1-365; pass one minute after startup and hourly, also deletes orphaned files); deleting a sample or profile makes its turn assignable again, and `DELETE /api/admin/voice/profiles/{id}?delete_recordings=true` (default in the dashboard) also deletes the profile's recorded turns. Turns whose speaker lookup timed out show the nearest trace of their conversation as the transcript.
- Fix (core): a write scope cancelled during its `BEGIN`, rollback or commit no longer leaves the shared SQLite write connection inside an open transaction; the next write rolls the abandoned transaction back (or reconnects) instead of failing with "cannot start a transaction within a transaction".
- Verification: full gate `scripts/ci.py` on the release branch (container suite 5255 passed, bridge suite 337 passed, Ruff, self-docs and card sync, lock check, bandit, pip-audit, docker build and smoke test, trivy); feature PR #212 and dependency PR #211 passed all GitHub checks (quality, security, docker build, CodeQL, hassfest, HACS); independent review of the voice diff with nine findings fixed. Not verified: the Recorded Turns section in a real browser and with a real satellite.

### 3.14.0 (MINOR) -- card load hardening, content-hash delivery and orb layout fixes

(commits a51df21, ecba8fc, 2468eee; PR #202)

- Fix (integration): the card file is served under a content-hash URL (`?v=<first 12 hex of the sha256>`) and with `Cache-Control: no-cache` plus ETag revalidation instead of 31 days, so an updated card is picked up without clearing caches, even when HA is not restarted; a small view replaces the stock static path.
- Fix (integration): the card load gate waits up to 30 s (was 10 s) for the HA frontend boot, detects a replaced `window.customElements` and registers the card again on the polyfilled registry, and never throws: errors in `run()`, lifecycle methods, the render loop and subscription callbacks are caught, logged once and recorded in `window.__AGENTHUB_ORB_DIAG__`.
- Feat (integration): new card option `debug` (diagnostics panel inside the card: build, load path, connection state, last errors) and console diagnostics for field reports.
- Fix (dashboard): the cached sphere layer was composited with a different operator than the direct path (about 14 percent dimmer core, a brightness pop after about 4.5 s in Chrome); both now render the same pixels.
- Fix (dashboard): the orb is exactly centred in the widget (the ring is offset to balance perspective, top and bottom margins within 1 px) and the central sphere is 13 to 16 percent smaller with a glow that stays at least 4 px clear of every agent.
- Verification: full gate `scripts/ci.py` (container suite 5202 passed, bridge suite 337 passed, Ruff, self-docs and card sync, lock check, bandit, pip-audit; docker build, smoke test and trivy in a second run after Docker Desktop was started); real Firefox 158 and Chrome against the real HA index and bundle (12 cold and warm runs, throttled and delayed-boot runs, fault injection); not verified: the card inside a real Home Assistant instance and the Companion app.

### 3.13.0 (MINOR) -- selectable Lovelace card, tilted orbit and Firefox load-order fix

(commits ead77a0, a8c00de, 9ae462e; PR #200)

- Fix (integration): the Lovelace card is defined only after the HA frontend has booted. HA replaces `window.customElements` with the scoped-custom-element-registry polyfill during boot, and a definition made earlier (the module is loaded through `add_extra_js_url`) was invisible to Lovelace ("Custom element doesn't exist" in Firefox on every load, in Chrome on a cold cache). `scripts/sync_orb_card.py` wraps the generated file in a gate that runs on `whenDefined('home-assistant')` with a 10 s fallback.
- Feat (integration): the card is selectable in the "Add card" picker (live demo preview, no subscription) and configurable in the UI editor (`getConfigForm`); new options `show_title`, `height`, `width`, `transparent`, `background` next to `title`, `compact`, `demo` and `entry_id`; sections-view grid options follow the configured height; "Waiting for HA-AgentHub" hint after 5 s offline; render profiles for dark and light surfaces with eased switching.
- Feat (dashboard): the agent orbit is tilted (fixed roll plus a solved inclination), so far satellites pass above the sphere silhouette and near ones in front of it; the layout derives from the real stage size and works at any aspect ratio.
- Perf (dashboard): the orb builds its geometry in time slices on the first frame and shares it between cards, uses cached sprites and cheaper frames, debounces colour reads and steps the quality tier down on stalled frames.
- Verification: full gate `scripts/ci.py` on 9ae462e, identical content to main 64300a1 (container suite 5202 passed, bridge suite 325 passed, Ruff, self-docs and card sync, lock check, bandit, pip-audit, docker build and smoke test, trivy); real Firefox 158 and Chrome against the real HA frontend bundle (12 cold and 12 warm runs each: the card is defined every time, the 3.12.0 file failed every Firefox run); card, editor, sizing and light/dark profile checks in a mock-HA harness. Not verified: the card inside a real Home Assistant instance.

### 3.12.0 (MINOR) -- live agent activity orb and Lovelace card

(commits c14c033, 1a0b3db, 1052cc8, 88f01f9, 896d1c4, 40ae69d, bb89be8; PR #198)

- Fix (dashboard): Cache page Details buttons (routing, action, validator) now scroll the detail panel into view; validator audit-entry load failures show an error message and toast instead of the empty state; the validator tab no longer sends `tier=validator` (HTTP 422) on reload, delete and flush; entry tables no longer hide while a reload is in flight.
- Fix (dashboard): phone layouts no longer squeeze text into one-letter columns. Tables inside cards keep word boundaries and scroll horizontally (cards set `overflow-wrap: anywhere`), buttons and badges stay on one line, toolbars and header rows wrap, `.stat-grid-6`, `.tab-nav`, `.detail-list`, `.btn-group` and `.form-row` mobile rules that were silently overridden by `components.css` now apply, and the page title (not the subtitle) clears the hamburger.
- Feat (dashboard): mobile layout pass on the Cache page (stacked `.data-table--stack` tables, stacked tab row and search row, backup card divider), sidebar backdrop and `dvh` heights on phones, `.max-w-200`/`.max-w-128`/`.min-w-0` utilities.
- Feat (dashboard): live Agent Activity Orb on the System Overview page. New `<agenthub-activity-orb>` custom element (Canvas2D, Shadow DOM, embeddable on any dashboard page, `demo` attribute for previews) shows the orchestrator as a wireframe sphere and five agent satellites with real-time dispatch and return pulses; new admin SSE stream `GET /api/admin/activity/stream` (ids, span names, timing and status only) fed from the span tracer; the Requests, Latency and Cache hit rate cards now sit beside the widget.
- Feat (dashboard, integration): the Activity Orb shows the seven most recently used agents (least recently used idle one rotates out, distinct colours, labels drawn above the sphere); new `GET /api/admin/activity/recent` and API-key endpoints `GET /api/activity/stream` and `GET /api/activity/recent`; the HACS bridge relays the stream over the HA websocket command `ha_agenthub/activity/subscribe` and serves a generated Lovelace card (`custom:agenthub-activity-orb-card`, options `title`, `compact`, `demo`, `entry_id`) that it registers automatically (`scripts/sync_orb_card.py` builds it; `ci.py` checks it).
- Deps (container image): certifi 2026.7.22 -> 2026.10.19 and pillow 12.3.0 -> 13.0.0 (security fixes); pip-audit and trivy report no findings.
- Verification: full gate `scripts/ci.py` on bb89be8, identical content to main 3cbcc53 (container suite 5202 passed, bridge suite 325 passed, Ruff, self-docs and card sync, lock check, bandit, pip-audit, docker build and smoke test, trivy); real local container checks of all four activity endpoints, live events, the bridge relay including a container restart, and the dashboard in headless Chrome. Not verified: the Lovelace card inside a real Home Assistant instance (mocked tests, hassfest and HACS validation only).

### 3.11.2 (PATCH) -- admin API error hardening

(commit 1d6e3dd)

- Fix (dashboard): admin API endpoints no longer return raw exception text; entity-index `stats`, `refresh` and `match-preview` (`deterministic.error`, `hybrid_error`) and the external user mapping update return fixed messages, full details stay in the logs. Resolves CodeQL `py/stack-trace-exposure` alerts #542-#545.
- Security (code scanning): eight CodeQL alerts dismissed after triage (path-injection #538/#539 guarded by the agent-id regex, clear-text-logging #546/#547 log names or proxy CIDRs only, test-only regex/substring checks #540/#541/#548/#549). The open Trivy alerts are Debian bookworm base-image CVEs without an available fix; the release gate ignores unfixed findings.
- Verification: full gate `scripts/ci.py` on main ca5566a (container suite 5104 passed, integration suite 269 passed, Ruff, self-docs sync, lock check, bandit, pip-audit, docker build and smoke test, Trivy). Not yet verified live.

### 3.11.1 (PATCH) -- dependency updates and CI scanning

(commits c289111, da49f68, daf98a5, 678432c, fa02d21)

- Deps (container image): fastapi 0.142.2 -> 0.143.3, pydantic 2.13.5 -> 2.14.1 (pydantic-core 2.46.5 -> 2.50.1), cryptography 50.0.1 -> 50.0.2, python 3.12-slim-bookworm base image digest refresh; requirement floors raised for litellm (`>=1.105.1`) and python-dotenv (`>=1.2.4`), both already locked at those versions. `container/requirements.lock` regenerated.
- Deps (dev): uv 0.11.32 -> 0.13.0, pre-commit 4.6.2 -> 4.7.0, tzdata `>=2026.5`.
- CI (docker): the `docker-build` job uploads a Trivy SARIF for main pushes, so code scanning on the default branch is current again (it had been stale since 2026-05-08); the orphaned `docker-build.yml:docker` scanning configuration was deleted.
- CI (deps): all codeql-action steps on v4.39.0; Dependabot groups codeql-action updates and ignores python minor/major base-image bumps (the stack does not build on 3.15 yet).
- Test (core): the per-test fixture resets the DB write lock, fixing the flaky `test_fire_omits_generic_logical_name_from_timer_name` ("Lock is bound to a different event loop"); the approval secrecy test uses a long alarm code (89dc888).
- Verification: full gate `scripts/ci.py` on main 383c836 (container suite 5104 passed, integration suite 269 passed, Ruff, self-docs sync, lock check, bandit, pip-audit, docker build and smoke test, Trivy). No runtime behavior change intended; not yet verified live.

### 3.11.0 (MINOR) -- quiet enrollment turns

(commit 3d70851)

- Feature (voice): enrollment turns are not processed by agents. A satellite voice turn whose `/ws/voice` session started while an enrollment was armed (marked on the turn-store entry at `start`) gets a fixed reply right away -- `OK` (sample accepted, or no result within 3 s) or `Not saved` / `Nicht gespeichert` (sample not taken) -- with no cache lookup or store, conversation-turn or memory write, filler, classification, mediation, voice follow-up or trace rows (`SpanCollector.discard()`). Typed and API turns are processed normally. Rejected enrollment samples log the guard's scores (`own`, `best_other`, `lead`, speech, `threshold`, `margin`, `min_similarity`).
- Verification: full gate `scripts/ci.py` (container suite 5104 passed, integration suite 269 passed, Ruff, self-docs sync, lock check, bandit, pip-audit, docker build and smoke test, Trivy). Not yet verified on a live satellite.

### 3.10.1 (PATCH) -- live run review fixes

(commit 0a73558)

- Fix (orchestrator): classifier lines with an empty task after the colon (`noise (85%):`) parse again, so background speech stays silent instead of getting a general-agent answer; a leftover `(NN%)` suffix on the agent id no longer maps to an unknown agent.
- Fix (conversation): the container derives `area_id` and `device_name` from `device_id` via its synced HA device registry; an explicit `area_id` wins. Satellite turns resolve "the light" in their own room.
- Fix (entity): the startup sync loads HA's hidden/disabled list before the first entity-index snapshot (waits up to 30 s for the WebSocket), so hidden entities are never searchable during startup; state events are not indexed before that.
- Fix (cache): explicitly named recent referents are cached ("Keller ausschalten" after "Keller einschalten"); only turns resolved from conversation context stay uncached.
- Fix (trace): streamed-mediation turns record the `return` span with the cache store decision; skipped cache lookups record `hit_type` `skipped` with `skip_reason` instead of a null `cache_hit_type`.
- Fix (analytics): the cache hit rate is per request on all overview and analytics endpoints; the admin overview no longer always reports 0%.
- Fix (llm): LiteLLM runs on its httpx transport; the aiohttp transport leaked sessions of evicted OpenAI-SDK clients ("Unclosed client session" errors). The HA WebSocket client never orphans its aiohttp session on reconnect, cancel or close errors.
- Verification: full gate `scripts/ci.py` (container suite 5074 passed, integration suite 269 passed, Ruff, self-docs sync, lock check, bandit, pip-audit, docker build and smoke test, Trivy). The LiteLLM session leak was reproduced locally and is gone with the httpx transport; its match to the live errors is inferred from timing, not proven. Not yet verified live.

### 3.10.0 (MINOR) -- global action cache, robust keys, durable rows

(commit 7b11fda)

- Upgrade notes: action-cache schema 6 purges older action rows at the first start (cold action cache; rows re-learn from live turns); cache imports skip pre-6 action entries.
- Feature (cache): action-cache rows are global -- one row per normalized text and language, replayed for any satellite, area or none. A row is bound to the turn's area only when the executed entity lies in that area (replays only there); `device_id` is never part of the binding; the last live result wins. Exact cache keys (action and routing) treat punctuation inside the utterance as separators, join in-word apostrophes and keep numbers ("21,5", "10:30", "-3"); LLM and embedding input is unchanged.
- Feature (trace): `cache_lookup` records `action_tier_reason` even when the routing tier hits; new `hit_type` values `visibility_rejected`, `visibility_deferred_index_not_ready`, `replay_failed`, `origin_mismatch` (with `expected_area_id` / `actual_area_id`).
- Fix (cache): registry events delete rows only for relevant changes (entity rename/removal, name, aliases, area, device, device class, hidden, disabled; area removal or rename; device name or area change, that device's entities only); icon, label, create and reorder events no longer wipe rows. Rows failing the visibility recheck before the entity index loaded its first snapshot are kept but not replayed. Every row deletion is logged with its reason (bulk deletions of more than 3 rows also at WARNING); cache stats gain `deletions` and `deletions_deferred_index_not_ready`.
- Fix (cache validator): regenerated replies use the row's stored language and validation prompts never correct a reply for its language; an unknown language keeps the stored reply (audit verdict `keep_original`); the English template fallback applies only to English rows, other rows are deleted when no model is configured.
- Verification: full gate `scripts/ci.py` (container suite 5037 passed, integration suite 269 passed, Ruff, self-docs sync, lock check, bandit, pip-audit, docker build and smoke test, Trivy) on the second run; the first run hit Windows SQLite "disk I/O error" flakes in unrelated tests that pass in isolation. Root cause of the vanished light rows is inferred from live cache/trace data (INFO logs were lost on restart), not proven. Not yet verified live.

### 3.9.1 (PATCH) -- model fields as real dropdowns

(commit 26eed0c)

- Fix (dashboard): the agent Model field, the cache validator model and the custom-agent Model Override are real dropdowns listing the provider's live models (3.9.0 used a text field with suggestions that browsers only show while typing). "Custom model..." at the end allows free entry; when the list cannot be loaded the built-in defaults are shown; a saved model the provider no longer offers stays selected and is labelled "(not offered by provider)". Custom agents now pick provider and model separately ("Default (general agent model)" still saves no override). The embedding model stays a text field.
- Fix (dashboard): duplicate model ids from a provider no longer leave the dropdown empty; choosing the "-- select model --" placeholder no longer saves it as a model name; large lists (OpenRouter, about 470 models) select and type faster; the custom-agent edit form renders its model list once instead of once per card.
- Verification: full gate `scripts/ci.py` (container suite 4956 passed, integration suite 269 passed, Ruff, self-docs sync, lock check, bandit, pip-audit, docker build and smoke test, Trivy); the real agents, settings and custom-agents templates exercised in headless Edge with vendored Alpine 3.14.1 and a stubbed model API (selection after async load, refresh, reopen, stale model, custom entry, provider change, 470-entry list). Not covered: real mouse/keyboard use, Firefox, Safari.

### 3.9.0 (MINOR) -- live provider model catalog and key test

(commit 994c87a)

- Upgrade notes: no action required. The provider **Test** no longer spends tokens; agents still configured with a model the provider has retired (for example `anthropic/claude-3-haiku-20240307`) now show a warning in the agent editor and should be switched to a current model.
- Feature (container): provider model catalog (`app/llm/model_catalog.py`) -- the LLM provider **Test** (admin and setup wizard) validates the key by listing the provider's models instead of a completion against a hardcoded model (no tokens; Anthropic `/v1/models`, Groq, Cerebras, OpenRouter `/models` plus `/api/v1/key`, Ollama `/api/tags`, custom OpenAI `/models` with an optional test-model completion fallback). Provider failures answer HTTP 200 with `status: error` and `error_kind` (`auth`, `not_configured`, `unsupported`, `unreachable`, `provider_error`) instead of HTTP 500.
- Feature (container): `GET /api/admin/llm-providers/{provider}/models` (cached 1 h, `?refresh=true`; key saves and provider settings writes clear it).
- Feature (dashboard): agent and cache-validator model pickers suggest the provider's live models with a Refresh list button and static fallback (free text stays); a warning shows when a saved model is no longer offered; custom provider card gains an optional Test model field. Fallback lists drop retired Claude 3 ids.
- Fix: the Anthropic key test returned HTTP 500 (retired `claude-3-haiku-20240307`, `litellm.NotFoundError` not caught); the setup wizard's custom endpoint test always sent an empty URL (`base_url` vs `custom_provider_url`).
- Fix (setup wizard): the custom OpenAI provider is saved again (the form posted `custom_openai_*`, the handler read `custom_provider_*`, so nothing was stored); it now saves through the same helper as `PUT /api/admin/llm-providers/custom-openai` and rejects an invalid URL or name with 422. In the wizard test, an empty OpenRouter/Groq key now falls back to the stored key.
- Verification: full gate `scripts/ci.py` (container suite 4944 passed, integration suite 269 passed, Ruff, self-docs sync, lock check, bandit, pip-audit, docker build and smoke test, Trivy) before the wizard save fix; after it Ruff plus 308 targeted tests (setup, API, model catalog, LLM, admin routes), full suite via PR CI. Provider HTTP is mocked in tests; not yet verified live.

### 3.8.0 (MINOR) -- AI Task entity, sensitive-action approval, security and CI hardening

(commits 4795224, 140fac4, a91e658, 93cdffe, 6c73213, 2597971, f1c44e8)

- Upgrade notes: the HA integration now requires Home Assistant 2025.8.0 or later; container URL and API key moved from the integration options to Reconfigure; sensitive actions (unlock, alarm arm/disarm, opening garage/gate/door covers) now ask for a spoken or typed yes, and automations/AI tasks need `approval.allowlist_entities` for them; `/docs` and `/openapi.json` are off unless `ENABLE_API_DOCS=true`; the first start runs migration 52 after a pre-migration snapshot in `/data/backups/`.
- Feature (container): `POST /api/ai_task` for Home Assistant `ai_task.generate_data` -- one non-streaming orchestrator turn with the new request source `ai_task` (routing and device actions as usual; no action/routing cache read or write, filler, voice follow-up, mediation, calendar reminder, pending question, conversation history or session memory), an optional vision pre-step for up to 4 image attachments (`vision-agent`, `app/agents/task_vision.py`) and an optional JSON-schema formatter with one repair attempt (`task-formatter`, `app/agents/task_formatter.py`); spans `task_vision` / `task_format`; migration 52 seeds both helper rows; `jsonschema` is now an explicit dependency.
- Feature (integration): AI Task entity (`ai_task` platform, GENERATE_DATA + SUPPORT_ATTACHMENTS) that forwards `ai_task.generate_data` (instructions, structure converted to JSON schema, up to 4 images of max 8 MB) to `POST /api/ai_task`; shares the device with the conversation entity; new `client.py` POST helper using HA's shared aiohttp session. Minimum Home Assistant version raised from 2025.4.0 to 2025.8.0 (`hacs.json`; the invalid `homeassistant` key was removed from `manifest.json`, hassfest rejects it).
- Security (container): code-enforced approval for sensitive actions -- `lock.unlock`/`lock.open`, alarm disarm and every arm service, and open/position/toggle on `garage`/`gate`/`door` covers are held on interactive turns and asked for ("Should I unlock Front Door?", 60 s); the next turn's verbatim answer is classified by the orchestrator LLM (`prompts/approval_confirm.txt`, fail closed) before cache replay and runs exactly the held calls under a scoped approval token after a visibility recheck (`approval` trace span). AI tasks, delayed actions and OpenAI requests without `X-OpenWebUI-Chat-Id` are refused, except delayed alarm arming (every arm mode, no approval or allowlist; per-source exemption `SOURCE_EXEMPT_SERVICES`, delayed disarm/unlock still impossible); a backstop in `HARestClient.call_service`/WS `call_service` raises `SensitiveActionBlocked` for any unapproved sensitive call (cache replay, plugins, background). Only the asking channel and user can approve; covers with an unreadable device class count as sensitive. Sensitive results are never action-cached; agent automations may only close access covers (arming the alarm stays allowed). New settings `approval.enabled` (default `true`) and `approval.allowlist_entities`; new `TaskContext.conversation_resumable`.
- DB migration safety: before applying pending schema migrations to an existing database, startup writes a `VACUUM INTO` snapshot to `backups/` next to the DB file (`pre-migration-v<from>-to-v<to>-<UTC timestamp>.db`, newest 3 kept) and aborts if the snapshot fails (new env `MIGRATION_BACKUP`, default `true`). A database whose schema version is newer than the build's latest migration is refused at startup (`SchemaDowngradeError`) instead of being run by older code. Restore procedure in `docs/backup-restore.md`.
- Integration: setup probes `GET /api/health` with the API key (401/403 -> HA re-authenticate flow, unreachable -> HA retries setup); standard reauth (`reauth_confirm`) and new Reconfigure flow for URL and API key (removed from the options dialog); runtime 401/403 on conversation (REST and WS handshake), AI Task and the STT tee starts reauth once; `diagnostics.py` with redacted key and URL; per-entry state in `entry.runtime_data`; HA's shared aiohttp session instead of private sessions.
- Security: fetch-metadata CSRF guard (`app/security/middleware.py`) blocks cookie-authenticated POST/PUT/PATCH/DELETE requests that are not same-origin (`Sec-Fetch-Site` other than `same-origin`/`none`, or an `Origin` that does not match the request host). Bearer/API-key clients and explicit `CORS_ORIGINS` entries pass; form `verify_csrf` is unchanged. Closes the gap where any page on the same host (e.g. HA on :8123) could call the admin JSON API with the session cookie.
- Security: responses carry `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin` and CSP `frame-ancestors` (new env `FRAME_ANCESTORS`, default `'self'`). `/docs`, `/redoc` and `/openapi.json` are off unless the new env `ENABLE_API_DOCS=true`.
- Fix: the admin and setup-wizard LLM "test connection" calls time out after 30 s instead of hanging.
- CI/build: Docker image built and runtime-checked on PRs and main pushes (no push); release image is multi-arch `linux/amd64,linux/arm64` with SBOM and max provenance; all actions pinned by commit SHA; new `validate.yml` (hassfest, HACS) and `codeql.yml`; dependencies installed from the hashed `container/requirements.lock` (`python scripts/ci.py --update-lock` / `--check-lock`), torch pinned separately (`requirements-torch.txt`, 2.14.1), torchvision/torchaudio removed; `setuptools>=83` (PYSEC-2026-3447); the container listens on `CONTAINER_PORT` (default 8080) and the image healthcheck follows it; entrypoint `chown -R /data` only when ownership is wrong; pre-commit ruff and bandit skips aligned with `ci.py`. Release smoke test removes the local amd64 image before the arm64 run (Docker refused to pull the same digest twice: "cannot overwrite digest"); Trivy SARIF uploads only run when the report exists.
- CI: pip-audit findings now fail `scripts/ci.py` and `scripts/local-ci.ps1`; the stale ignore list (chromadb CVE-2026-45829, CVE-2026-28684) is removed.
- Cleanup: removed the unused `app/mcp/client_legacy.py` and the deprecated `app/agents/notification_dispatcher.py` shim; removed the stray `validator_settings.json`.
- Docs: Fernet key backup corrected (`POST /api/admin/fernet-key-backup` with passphrase, `encrypted_key`) plus a restore procedure in `docs/backup-restore.md`; `SECURITY.md` supported versions; `.env.example` `FERNET_KEY_PATH`; `HA_AGENTHUB_TAG` default; English compose comments; `TODO.md` cleanup.
- Verification: container suite 4904 passed (4 skipped, 9 xfailed, 3 xpassed), integration suite 269 passed, Ruff, self-docs sync, dependency-lock check (x86_64 + aarch64), bandit, pip-audit; image build validated only without torch/apt/model steps (amd64 and arm64 under QEMU). Not yet verified live.

### 3.7.0 (MINOR) -- filler generated in parallel with classification

(commit 270ec3b)

- Filler: on the streaming path the filler LLM call starts speculatively right after the action-cache check (language known), in parallel with classification, instead of at dispatch. The send gate is unchanged: the filler is pushed only when routing lands on a target with `expected_latency: "high"` and `filler.threshold_ms` (counted from request start) has passed. Otherwise the task is discarded: low-latency target, noise, cancel, multi-agent, classification error, exceptions and client disconnects. Since the target is unknown at start, the filler prompt omits the `Agent:` line and its generic fallback applies. The non-streaming path never starts it. Trigger: trace 5a90a16acd2b40b2 (filler started at dispatch, 803 ms; first frame 1085 ms).
- Setting: new `filler.speculative_start` (default `true`, seeded for existing installs), toggle "Speculative start" on the dashboard personality page. `false` restores the dispatch-time start. Turn it off when one single-slot local backend serves both the classifier and the filler model.
- Traces: `filler_generate` now starts at the real task start and its duration is the generation time (was: threshold expiry and race duration); new attributes `speculative`, `cancelled`, `cancel_reason` (`target_not_eligible`, `multi_agent`, `noise`, `cancel_interaction`, `agent_first`, prelude exit types). A filler that finished but lost to the agent is now traced with `was_sent=false`.
- Fix: `_cancel_filler_future` no longer swallows a cancellation of the calling task while it awaits the cancelled filler.
- Verification: `scripts/ci.py` full gate passed: 4680 container tests (4 skipped, 9 xfailed, 3 xpassed, coverage 85.55%), 215 integration tests, Ruff, self-docs sync check, bandit, pip-audit, Docker build and smoke test, Trivy. Not yet verified live.

### 3.6.0 (MINOR) -- general agent knows HA-AgentHub itself

(commit 6f524a0)

- General agent: answers questions about HA-AgentHub itself (what it is, which agents it has, how to use, configure, or troubleshoot it) through a built-in in-process tool `agenthub_self_info` (`app/agents/self_info.py`): topic `overview` renders version, registered agents (internal-only agents skipped), loaded plugins, and MCP server names with connection state; topic `docs` searches the user docs bundled at `container/app/knowledge/`. The general agent now always runs the tool loop, even without MCP tools; local tools shadow MCP tools of the same name and are traced as `mcp_tool_call` spans with `local: true`. Custom agents do not get the tool. Card description and skills (`self_description`) and `general.txt` (identity statement; self-questions answered only from the tool result) updated; routing examples added in all five languages.
- Build: `scripts/sync_self_docs.py` copies `docs/user-guide.md`, `docs/configuration.md`, `docs/troubleshooting.md`, and `README.md` into `container/app/knowledge/` (generated marker, LF); `--check` is part of `scripts/ci.py`; `container/.dockerignore` includes `app/knowledge/*.md`.
- Verification: `scripts/ci.py` full gate passed: 4646 container tests (4 skipped, 9 xfailed, 3 xpassed, coverage 85.50%), 215 integration tests, Ruff, self-docs sync check, bandit, pip-audit, Docker build and smoke test (knowledge files present in the image), Trivy. Not yet verified live.

### 3.5.3 (PATCH) -- no voice follow-ups while enrolling

(commit 59e2d1e)

- Voice: follow-ups are paused while a voice-profile enrollment is armed (and speaker identification is enabled). Every finalization path (blocking, streaming, sequential-send, multi-agent merge) decides the voice follow-up through `app/agents/followup.py::resolve_voice_followup`, which returns `voice_followup=false` while `app/voice/service.py::enrollment_active()` is true (in-memory enrollment state; the cached enabled setting is read only while armed; no service or disabled means no suppression). A won organic follow-up roll is dropped, so mediation adds no closing question; clarifying questions are still spoken and kept as the pending question. The trace records `followup_suppressed: "enrollment"` on the `return` span (when present) and the root span. Reason: a follow-up turn starts without wake word right after TTS, so the assistant's voice tail ended up in enrollment samples.
- Verification: `scripts/ci.py` full gate passed: 4617 container tests (4 skipped, 9 xfailed, 3 xpassed, coverage 85.37%), 215 integration tests, Ruff, bandit, pip-audit, Docker build and smoke test, Trivy. Not yet verified live.

### 3.5.2 (PATCH) -- enrollment outlier replacement, filler spoken early

(commits e92ba0d, 212e9cc)

- Voice: enrollment defaults 10 samples within 600 s (were 5 within 300 s; ranges unchanged `1-20` / `30-1800`) for the admin API body (`DEFAULT_ENROLL_SAMPLES`, `DEFAULT_ENROLL_TIMEOUT_S`) and the dashboard enroll dialog.
- Voice: end-of-session outlier replacement. When the sample that reaches an enrollment's target count is committed (on `end`) and the profile has at least 4 current-model samples, the session sample with the lowest leave-one-out score (`find_session_outlier`, cosine to the centroid of the profile's other samples) is deleted when it is below `voice.speaker_id.enroll_min_similarity`, and the enrollment stays armed for one more sample (original expiry). At most 3 replacements per session (`MAX_OUTLIER_REPLACEMENTS`), only samples of the current session are candidates. The armed enrollment exposes `replaced` and `last_replaced` (`sample_id`, `score`, `at`); the dashboard banner shows "N outlier(s) replaced - keep speaking"; completion is logged at INFO with the replaced count. Closes the gap where a poor second sample was never re-checked by the guard (live: one sample at leave-one-out 0.317 among samples at 0.60-0.79).
- Integration: HA's assist pipeline starts streaming TTS only after more than 60 characters of assistant text (`STREAM_RESPONSE_CHARS`), so short fillers stayed buffered until the final answer. The bridge pads the filler delta with trailing whitespace to 61 characters, so it is spoken while the agent works; the final result speech stays unpadded. (e92ba0d)
- Verification: `scripts/ci.py` full gate passed: 4595 container tests (4 skipped, 9 xfailed, 3 xpassed, coverage 85.35%), 215 integration tests, Ruff, bandit, pip-audit, Docker build and smoke test, Trivy. Not yet verified live.

### 3.5.1 (PATCH) -- keep inner pauses, relax the enrollment anchor

(commit 1a20f94)

- Voice: silence trimming before speaker embedding cuts only the outer silence. The embedded region runs from the first to the last detected speech, padded by 0.2 s on each side (`_EDGE_PAD_S`, clamped to the buffer); pauses inside the utterance are kept. 3.5.0 joined the speech segments, which removed inner pauses and destabilized same-speaker embeddings (live: same speaker and headset, cosine 0.14-0.38 between samples, every later enrollment sample rejected). Offline CAM++/Silero experiment, 72 leave-one-out centroid trials: joined segments 14 errors, whole buffer 10, new region 7. `speech_s` still counts detected speech only (summed segments), so the duration rules are unchanged; `SpeechTrim.embedded_s` carries the embedded duration internally.
- Voice: the enrollment guard's `rejected_inconsistent` rule (own score below `voice.speaker_id.enroll_min_similarity`) applies only once the profile has at least two accepted samples of the current model, comparing against their centroid; a single poor first sample no longer blocks a whole enrollment session. The other-speaker rules (lead over the closest other profile below `margin * 0.5`, first sample identified as another profile) still apply from the first sample on. `ProfileCentroid` carries `sample_count`.
- Bridge: the STT wrapper's `audio_processing` falls back to HA's `stt.DEFAULT_AUDIO_PROCESSING` instead of `None` when the inner entity is missing or reports none (HA's pipeline runs `asdict()` on it). The voice tee connects with `compress=0`, so PCM frames are not zlib-compressed on HA's event loop.
- Action required after upgrading: reset the samples of every voice profile and enroll it again (Voice Profiles page, **Reset samples**, then **Enroll**). Samples enrolled with 3.5.0 were embedded with the inner pauses removed and do not match turns embedded by the new trimming.
- Verification: `scripts/ci.py` full gate passed: 4583 container tests (4 skipped, 9 xfailed, 3 xpassed, coverage 85.33%), 215 integration tests, Ruff, bandit, pip-audit, Docker build and smoke test, Trivy. Real Silero VAD tests pass inside the image; a German TTS command padded with 4 s of silence and noise yields 4.77 s of speech and a 5.17 s embedded region (inner pauses kept). Not yet verified live.

### 3.5.0 (MINOR) -- trace identity, loaded memories, speaker ID reliability

(PR #159: commits 509c424, ac915a5; PR #160: commit 672d5e9)

- Trace: the `speaker_id` span records the matched profile's linked HA user (`speaker_ha_user_id`); it, `user_id`, `search_user_id`, `conversation_id` and `matched_conversation_id` are kept verbatim by the trace sanitizer (API-key and bearer patterns still redact). The trace detail API adds `identity_source`, `user_name`, `user_name_source` and a `speaker` object (status, name, profile, score, margin, duration, linked HA user).
- Trace: `trace_summary` gains nullable `user_name`, `user_name_source` and `identity_source` columns (migration 50). On the cache-miss path they are filled at finalize with the resolved requester (HA person name, else identified voice speaker), the name's own source and the personalization source. Action-cache replays take the HA person name only from an already cached person map (`PersonDirectory.lookup_cached`, never waits; a cold map starts a background refresh); voice-only replays get no name. The trace list shows and searches the user name; the CSV export adds a `User` column.
- Trace: the `memory_retrieval` span records `scope`, `search_user_id` and a bounded `memories` list (conversation, session, turn id, similarity, last turn, 150-character snippet redacted before truncation, continuation count, attached flag true only when the matches reached the task context). `MemoryMatch` carries `turn_id`; `MemoryService.search` accepts an optional `search_info` dict that receives the effective scope.
- Dashboard: the trace detail summary shows an Identity group (name with its own source badge, personalization source, person, HA user id, voice result, speaker's linked HA user), also for voice-only turns; the span inspector lists loaded memories with session links. The agent-communication "Memory" toggle is renamed "Conversation history" (UI label only).
- Voice: speaker identification and enrollment embed only detected speech. A sherpa-onnx Silero VAD (`app/voice/vad.py`, `silero_vad.onnx` shipped in the image under `/opt/models/speaker`, else downloaded once into `/data/models/speaker` with size and SHA-256 checks) trims silence and pauses in a worker thread; when it is unavailable or fails, the whole turn is embedded and marked `vad=false`, never failing a turn. `min_duration_s` and `min_enroll_duration_s` count speech seconds. Trigger: two enrolled speakers scored 0.57-0.75 against each other on every turn (margin 0.05 the only guard).
- Voice: enrollment sample guard. From a profile's second sample on, a sample is rejected when it does not lead the closest other profile by at least half of `voice.speaker_id.margin`, which includes scoring higher against another profile (`rejected_other_speaker`), or when its own score is below the new setting `voice.speaker_id.enroll_min_similarity` (default 0.45, `rejected_inconsistent`); a first sample that would be identified as another profile is rejected too; too little or no speech is `rejected_too_short`. Rejected samples are not stored and do not count; a rejection is counted and shown only when `end` confirms the turn (an aborted turn records nothing). The armed enrollment reports `collected`, `rejected` and `last_rejection`. New result status `rejected_sample`. While the VAD is still loading (or not started), an enrollment turn answers `unavailable` / `vad_not_ready` and stores nothing; when the VAD is unavailable (load failed, sherpa-onnx missing), samples are stored untrimmed with `speech_s` NULL and the enrollment banner warns. A VAD model in the data directory that fails to load is deleted so the next attempt (after the 60 s backoff) downloads it again; turns at other sample rates than 16 kHz are not trimmed.
- Voice: per-sample management. `GET /api/admin/voice/profiles/{id}/samples` lists samples with speech/turn seconds, leave-one-out score, closest other profile and `pre_vad` (stored without silence trimming, `speech_s` NULL); `DELETE /api/admin/voice/profiles/{id}/samples/{sample_id}` deletes one. `voice_samples` gains a nullable `speech_s` column (migration 51). The dashboard shows a per-profile sample list with a delete button per sample, flagging samples that fit another profile better and pre-VAD samples.
- Voice diagnostics: every result, the recent results (`/api/admin/voice/status`) and the `speaker_id` span carry `scores` (every profile, best first), `speech_s`, `vad` (and `duration_s`, the raw turn), and for `identified` results `second_name` / `second_score`. An `unknown` result no longer names the nearest profile; the dashboard shows it in a separate, muted "Nearest candidate" column. The status API adds `vad`, `vad_state` and `vad_error`. An empty speech buffer is never embedded (`too_short` / `no_speech`, also with `min_duration_s` 0). An opt-in test (`tests/test_voice_vad_integration.py`, runs when sherpa-onnx and the model are present) checks the real detector.
- Settings: defaults `voice.speaker_id.margin` 0.05 -> 0.12, `min_duration_s` 1.5 -> 1.0 (speech), `min_enroll_duration_s` 2.0 -> 1.5 (speech). Migration 51 updates stored values only where they still equal the old defaults and seeds `enroll_min_similarity`.
- Action required after upgrading: reset the samples of every voice profile and enroll it again (Voice Profiles page, **Reset samples**, then **Enroll**). Samples enrolled before this change embed the whole turn including silence (`speech_s` NULL, flagged pre-VAD) and keep the silence bias that made speakers look alike. Behavior change: short commands with less than 1.0 s of detected speech now report `too_short` instead of guessing a speaker.
- Test: two no-wait personalization tests use a 2 s wait budget with a 1 s bound; the 150 ms bound failed in isolation from cold-start overhead. (ac915a5)
- Verification: `scripts/ci.py` full gate passed: 4576 container tests (3 skipped, 9 xfailed, 3 xpassed, coverage 85.31%), 213 integration tests, Ruff, bandit, pip-audit, Docker build (both speaker models checksum-verified) and smoke test, Trivy. In the built image the Silero VAD loads and trims a German TTS command padded with 4 s of silence and noise (9.68 s in, 4.77 s speech out). Independent reviews of both PRs; all findings fixed before release. Not yet verified live.

### 3.4.0 (MINOR) -- requesting person for text turns

(PR #157: commits 2ae7886, ec3e164)

- Personalization: a request carrying a Home Assistant `user_id` (Companion App typed turn, Assist dialog, mapped Open WebUI user) is named after the linked `person.*` entity. The orchestrator prelude resolves it once per turn on the cache-miss path (`app/ha_client/persons.py`, `PersonDirectory`: one cached `get_states` map, 300 s TTL with stale-while-revalidate, invalidated by person `state_changed` events and WS reconnects (an invalidated map is never served again), 1.5 s bounded join, 30 s retry after an HA failure, refreshes cancelled at shutdown) into `TaskContext.requester_person` / `requester_name`. `requester_identity` prefers that name over a voice match; it feeds the general/timer prompt line (`User: "<name>" (the Home Assistant user making this request)`; allowlist unchanged), the mediation line (`User (Home Assistant account): "<name>"`) and the send sender name. Voice-only turns are unchanged. Trigger: live trace 6c9ce78dc644401a ("Wer bin ich?" unanswered on a Companion App turn).
- Cache: mediated speech is never stored. New action-cache rows write the original agent speech into `response_text` and `original_response_text`; a replay with the rewrite disabled or failing speaks `original_response_text` (legacy rows without it fall back to `response_text`). The `speech_has_turn_additions` / `reminder_applied` plumbing is removed. Agents with `_receives_speaker_context` (registry lookup: `AgentRegistry` / `CachedAgentRegistry.receives_speaker_context`, plugin and custom agents included) never write an action-cache row, with or without a known name; their routing row is kept. Schema, export and import are unchanged.
- Behavior change (no action needed): without a working rewrite, a replayed answer in a non-English turn is the original agent speech (possibly an English executor template) instead of the localized reply stored before (#132 fallback dropped).
- Orchestrator: the speaker and requester lookups are cancelled on every prelude exit path (memory setup, event publish, classification, memory join, speaker join).
- Trace: the root span records `requester_person` and `requester_name`; the trace detail page shows the name next to the user id.
- Calendar: `UserIdentityResolver` uses the shared person matcher (`find_person_by_user_id`); behavior unchanged.
- Verification: `scripts/ci.py` full gate passed: 4494 container tests passed (1 skipped, 9 xfailed, 3 xpassed, coverage 85.28%), 213 integration tests passed, Ruff, bandit, pip-audit, Docker build and smoke test, Trivy; an independent review's findings (named speech reaching the action cache, hardcoded agent list, lookup cancellation, stale person map, refresh task ownership) were fixed before release. Not yet verified live.

### 3.3.1 (PATCH) -- LLM provider resilience

(commits b6a6661, ff98f59, b500e18, 15809e3)

- LLM: transient provider errors (rate limit, overload, 5xx, dropped connection; status 429/500/502/503/504/529) are retried once after about 0.3-0.5 s on every LLM client path, including domain agents whose timeout retry stays disabled. litellm `APIConnectionError` counts only when caused by a real network error. Domain agents now pass a deadline from the remaining dispatch budget, which also clamps the provider timeout. A retry needs 1 s of deadline left after the backoff; without a deadline only a fast failure (under 1 s) is retried; `Retry-After` up to 2 s raises the backoff, a longer one skips the retry. Permanent errors fail at once, timeouts keep `retry_on_timeout`, streamed calls retry only before the first token. Logged as `Transient LLM provider error ...` (retry or `not retried: <reason>`); the `llm_provider_call` span records `retry_count` and `retried_error`, and its latency/TTFT/TPS and token usage describe the successful attempt. Trigger: live trace 4c94d170dd51471e (a Cerebras "high traffic" provider error ended the turn in `llm_error`). (b6a6661)
- Trace: a span that exits with an exception records `error_type`, `error_message` (redacted, single line, max 300 characters) and `error_status`; the trace detail page opens the Metadata section for error spans and highlights all `error_*` keys. Payload shape unchanged. Known gap: cache rewrite-failure spans carry no error detail yet. (ff98f59)
- Logs: WARNING+ log-buffer entries (container and shipped HA records) are persisted to `$LOG_DIR/warnings.jsonl` (rotating 5 MB x 3) by a background writer, and the newest 2000 are restored at startup with `"restored": true`, so `GET /api/admin/logs` and the Logs page show pre-restart warnings and errors. No new setting. (b500e18)
- Docs: architecture (retry rules), troubleshooting, configuration, API reference, backup/restore and user guide updated. (15809e3)
- Behavior change (no action needed): a domain agent's LLM call (including its retry) is now bounded by the remaining dispatch budget, so the provider timeout can be shorter than the agent `timeout` when `agent.dispatch_timeout.<agent_id>` is lower; `/data/logs/warnings.jsonl*` (up to about 15 MB) is a new runtime file on the data volume, safe to delete.
- Verification: `scripts/ci.py` full gate passed: 4430 container tests passed (1 skipped, 9 xfailed, 3 xpassed, coverage 85.04%), 213 integration tests passed, Ruff, bandit, pip-audit, Docker build and smoke test, Trivy. An independent review's findings (retry not bounded by the dispatch budget, litellm catch-all connection error, long `Retry-After`, metrics including the failed attempt, teardown flush) were fixed before release. Not yet verified live.

### 3.3.0 (MINOR) -- voice personalization

(PR #155: commits 5165c0e, e821ef1)

- Voice: personalization identity for voice turns (`app/agents/personalization.py`): the request's `user_id`, else the Home Assistant user linked to an identified speaker. Never used for visibility, authorization or audit; `TaskContext.user_id` and `conversations.user_id` stay the request user. (5165c0e)
- Memory: session-memory search and indexing use the personalization identity. An anonymous voice turn with a pending speaker lookup starts the memory search once the lookup resolves (bounded by `voice.speaker_id.wait_ms`); other turns are unchanged. `store_turn` takes `memory_user_id`. (5165c0e)
- Calendar: the calendar agent and reminder injection resolve the calendar user mapping from the personalization identity, so a recognized speaker gets their default calendars and reminders. (5165c0e)
- Send agent: the recognized speaker is the sender: `{sender_name}` in `prompts/send.txt` (message written from the sender's perspective, TTS names the sender) and the notify title "Message from <name>" (localized; `HA-AgentHub` when unknown). (5165c0e)
- Mediation: personality mediation (blocking and streamed) and the multi-agent merge add an unverified speaker line so replies may address the speaker by name. (5165c0e)
- Trace: the root span and the `memory_retrieval` span record `identity_source` (`ha` | `voice` | `none`). (5165c0e)
- Fix(memory): continuation turns copied from the top memory match are filtered by `memory.scope`, so a shared conversation id (satellite) never leaks another person's or anonymous turns into the prompt. (5165c0e)
- Calendar: for a voice identity, a spoken self-identification ("this is X") wins over the voice match; a request user keeps the previous order. (5165c0e)
- Voice: an identified speaker linked to a different HA user than the request user is ignored (no name, sender, prompt or mediation line); personalization follows the request user. (5165c0e)
- Docs: risk of linking a voice profile to an HA user (misidentified or replayed voice gets that person's memory and calendar data), non-personalized action-cache replays, and `best_effort` memory loss on anonymous voice turns. (e821ef1)
- Verification: 4372 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 213 integration tests passed; Ruff lint and format passed; an independent review's findings (continuation-memory leak across people, calendar resolution order, conflicting HA user, privacy docs, test gaps) were fixed before release. Not yet verified live against Home Assistant.
- Behavior change (no action needed): on satellites, a recognized speaker whose voice profile is linked to an HA user now gets that user's memory and calendar. Leave a profile unlinked to keep the previous behavior.

### 3.2.1 (PATCH) -- speaker timing and late-result fix

(PR #154: commits e3a8f67, f342220)

- Voice: speaker identification measures its timing. `compute_ms` (embedding plus profile matching) and `latency_ms` (from `audio_end` until the result is available to the conversation; enrollment turns end at analysis, not at the sample commit) are reported in the `/ws/voice` result frame, the stored result, the `recent` entries of `GET /api/admin/voice/status`, the `speaker_id` trace span and the "Voice turn processed" log line; both are `null` when no embedding was computed. (e3a8f67)
- Dashboard: the Voice Profiles recent results show **Compute** and **Latency** columns. (e3a8f67)
- Fix(voice): a changed `voice.speaker_id.num_threads` no longer reloads the speaker model inside a voice turn; the loaded extractor keeps serving while a background reload (also started by the settings write) swaps in the new one, and a failed reload keeps the old one. (e3a8f67)
- Fix(voice): the speaker lookup no longer gives up after `wait_ms` counted from its start while classification is still running; it waits in the background until dispatch, where the turn blocks at most the rest of the `wait_ms` budget. A result that arrives before dispatch is always attached (live trace 3e6238c0a4804f8d: `timeout` although the result arrived about 100 ms before dispatch). The `speaker_id` span adds `lookup_ms`; `waited_ms` is the time blocked at dispatch. (e3a8f67)
- Agents: the `Speaker: "<name>" (recognized by voice, unverified)` prompt line is opt-in per agent class (`_receives_speaker_context`); only the general and timer agents get it. Device/domain agents (security included), lists, calendar and custom/plugin agents no longer see it, so a voice match never reads like authorization. `TaskContext.speaker` stays attached for every agent. (e3a8f67, f342220)
- Verification: 4325 container tests passed (1 skipped, 9 xfailed, 3 xpassed); the voice, orchestrator, dashboard, trace UI and agent suites passed (786); Ruff lint and format passed. One full-suite run hit a flaky `test_filler.py::test_seq_send_filler_span_recorded` that passed on rerun and in isolation.
- Behavior change (no action needed): device, security, lists, calendar and plugin agents no longer see the recognized speaker; the general and timer agents still do.

### 3.2.0 (MINOR) -- speaker identification for voice turns

(PR #151: commits 9788f88, d0c4f1f, bdb0032, e6d3e00)

- Voice: optional speaker identification for Assist voice turns, disabled by default (`voice.speaker_id.*` settings: `enabled`, `threshold` 0.55, `margin` 0.05, `min_duration_s` 1.5, `min_enroll_duration_s` 2.0, `wait_ms` 500, `num_threads` 2; numeric ranges enforced by the settings API). sherpa-onnx CAM++ embeddings run in a worker thread and are cosine-matched against per-profile centroids. (bdb0032)
- Integration: new STT platform ("HA-AgentHub STT") wrapping the STT entity chosen in the new option `stt_entity_id`; audio and transcript pass through unchanged, and a best-effort audio copy is teed to the container keyed by the HA chat-session id. STT never depends on the container. Manifest adds the `stt` dependency. (d0c4f1f)
- API: `WS /ws/voice` (one socket per voice turn, max 8 per IP, one `result` frame) and admin endpoints `/api/admin/voice/status`, `/profiles` CRUD, `/profiles/{id}/samples`, `/profiles/{id}/enroll`, `/enroll`. (bdb0032)
- Orchestrator: an `identified` result is attached as `TaskContext.speaker` (bounded wait, concurrent with memory search and classification) and agents see `Speaker: "<name>" (recognized by voice, unverified)`; never changes `user_id`, entity visibility or authorization. New `speaker_id` trace span; `/ws/voice` writes no connection-level trace. (bdb0032)
- Cache: a turn with an identified speaker writes no action-cache or routing-cache row, so a personalized reply is never replayed for another person (bdb0032).
- Database: migration 49 adds `voice_profiles` and `voice_samples` (embeddings tagged with the model id). (bdb0032)
- Dashboard: "Voice Profiles" page (Domain Data) for settings, profiles, enrollment and recent results. (9788f88)
- Dependencies and image: new `sherpa-onnx==1.13.8`; the Docker image pre-downloads the CAM++ model to `/opt/models/speaker/` with a SHA-256 check, with a verified runtime fallback download to `<db dir>/models/speaker/`. (bdb0032)
- Docs: configuration, api-reference, architecture, user guide (Voice Profiles setup and privacy), deployment, troubleshooting, project definition, README, TODO. (e6d3e00)
- Verification: 4304 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 213 integration tests passed; Ruff lint and format passed; a local `scripts/ci.py --no-trivy` run (bandit, pip-audit, coverage gate 84.50%, docker build, smoke test, in-image sherpa_onnx and model check) passed before the final review fixes, which did not touch the Dockerfile or dependencies; PR #151 CI (quality, security) passed. Not yet verified live against Home Assistant.
- Behavior change (no action needed): nothing changes until the feature is enabled and the STT wrapper is selected in an Assist pipeline; the bridge must be updated through HACS to use it. Migration 49 runs automatically.

### 3.1.0 (MINOR) -- agents answer in the user's language

(PR #148: commits 8587c05, 3a5cb41, 92d9824, 915886c)

- Agents: device-agent action blocks carry an optional `confirmation` sentence (user language, completed state plus requested values). It replaces the English executor template only when the action's verification reached the target state, the action is not a toggle, and every number matches the action parameters, entity or device name (digits-only comparison); sensitive parameter values reject it. Otherwise the template or hedge stays. Prompts for light, climate, cover, vacuum, security, media, music, automation and scene document the field and drop the discarded prose after the JSON block (3a5cb41).
- Traces: `metadata.speech_source` (`confirmation` / `template` / `mixed` / `llm`) and the `ha_action` / `return` spans record which text was spoken; `ha_action` also records the redacted `confirmation` and `confirmation_rejected_reason` (3a5cb41).
- Orchestrator: template or mixed speech in a non-English turn without personality mediation is localized via `localize_message`; streaming holds the single final chunk back and sends the localized text in the terminal frame. English, confirmation and LLM speech relay unchanged (3a5cb41).
- Cache: the rewrite user message ends with `Rephrase in <language>:`, `rewrite.txt` puts the output-language rule first, and the rewrite span records the requested `language`; cache entries now store the confirmation, so replays rephrase instead of translate (live trace 8a2d684b41ed4ebc) (8587c05, 3a5cb41).
- Dashboard API: `GET/PUT /api/admin/rewrite/config` read and write the rewrite-agent's per-agent LLM config (same shape; GET returns 404 if that agent row is missing). Removed: the never-read `rewrite.model` / `rewrite.temperature` settings (no longer seeded; migration 47 deletes them) (8587c05).
- Rewrite agent: default temperature lowered from 0.8 to 0.5 (seed; migration 48 updates rows still on 0.8, an explicit admin choice is kept) (92d9824, 915886c).
- Docs: architecture (confirmation contract, template localization), api-reference and configuration (rewrite config source), `new-agent` skill (`confirmation` field) (8587c05, 3a5cb41).
- Verification: 4170 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 163 integration tests passed; Ruff lint and format, bandit, pip-audit and the coverage gate (84.33%) passed in a local `scripts/ci.py --no-trivy` run; the local docker build did not run (Docker daemon not available), so docker build, smoke test and Trivy are covered by the release pipeline.
- Behavior change (no action needed): non-English users hear device replies in their language even without a personality; migrations 47 and 48 run automatically.

### 3.0.1 (PATCH) -- entity-free actions and timer/calendar parsing

(PRs #144 and #145: commits 5dda2f1, 83aeeca, 10d6021)

- Agents: `@agent` declares whether an agent's actions need a recalled entity candidate (`entity_candidates_required`, #144) and, per action, which ones do (`entity_actions` / `entity_free_actions`, #145), derived from each executor's dispatch tables (`ENTITY_ACTIONS` / `ENTITY_FREE_ACTIONS`); a parity test pins agent declarations, executor dispatch, the parser set and the prompt few-shot actions (5dda2f1, 83aeeca).
- Agents: the empty-recall prompt block is scoped per action. Device agents keep their list and weather reads (`list_lights`, `query_weather`, `list_covers` and others) when no device word matches, and only device actions ask; automation keeps create/list; timer, lists and calendar get no block, so the "Do NOT output a JSON action block" instruction no longer contradicts the timer prompt. The candidate gate, visibility checks and deterministic-first resolution are unchanged (5dda2f1, 83aeeca).
- Parser: an empty `entity` is accepted wherever the executor resolves it: every timer action (unnamed `start_timer` / `cancel_timer` / `query_timer` and others), every lists action, every calendar action, and `list_covers` / `list_vacuums`. Calendar requests without a named calendar parse again; the calendar prompt's own few-shot examples previously failed with "I could not understand the calendar command" (83aeeca).
- Timer, lists, calendar: an LLM clarifying question reaches the user with a voice follow-up instead of `PARSE_ERROR`; a rejected action object asks "which device" only for entity actions, otherwise to rephrase (83aeeca).
- Timers: `timer.txt` treats `entity` as optional for every action and asks for missing durations and targets instead of inventing them; `delayed_action` without `target_entity`, `sleep_timer` without `media_player` and an ambiguous unnamed timer reference ("Multiple timers are running") ask a question that keeps the conversation open (10d6021).
- Docs: architecture (Entity Matching: empty recall, empty `entity` in the parser) and the `new-agent` skill describe the per-action declaration and the parity test (5dda2f1, 83aeeca).
- Verification: 4069 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 163 integration tests passed; Ruff lint and format passed; bandit, pip-audit, coverage gate (84.23%), docker build and smoke test passed in a local `scripts/ci.py --no-trivy` run (Trivy runs in the release pipeline).
- Behavior change (no action needed): automation enable/disable/trigger/update/delete ask which automation is meant when keyword recall finds no candidate, while create/list run. No features or public APIs removed; no user action required.

### 3.0.0 (MAJOR) -- pipeline review hardening

(pipeline review #132: PRs #133-#141 and #143; embedding init PR #131; dependency PRs #126-#130)

- Action required:
  - Alarms kept in HA helpers (only if you use them): AgentHub's own timers and alarms (voice, chat, Timers page) run in the container and are not affected. If you keep wake-up times in HA `input_datetime` helpers for AgentHub to announce, label those helpers `agenthub_alarm` (new setting `alarm_monitor.label`; empty turns the monitor off); unlabeled helpers no longer ring and a warning is logged once. They must be visible to `timer-agent`, which migration 46 restores on default installs (ebb0034, af7bf50).
  - Custom `timer-agent` visibility rules: alarm helpers and announcement targets (satellites, media players) must be visible to `timer-agent`; invisible targets are skipped. If you restricted the `timer-agent` rules, keep `input_datetime` and `assist_satellite` allowed (and `media_player` for TTS fallback). Migration 46 does not add a domain you excluded with `domain_exclude` (1a68f3c, 07bbf14, af7bf50).
  - Automations: voice create/update/delete now asks for confirmation and writes only after a yes. Every referenced entity must be visible to `automation-agent`, whose default rules include only the `automation` domain, so add include rules for every device domain your automations reference (for example `light`); otherwise the change is rejected (fail closed) (905966f).
  - Open WebUI: requests without the `X-OpenWebUI-Chat-Id` header get a fresh conversation per turn, so chats no longer share history. Set `ENABLE_FORWARD_USER_INFO_HEADERS=true` on Open WebUI (0.6.17 or later) to keep multi-turn context (9a2cd39).
  - Restart recovery: delayed device actions and sleep timers more than 5 minutes overdue after a restart are dropped and logged; timers and alarms more than 60 s overdue are reported once as missed instead of ringing late; a missed recurring alarm still schedules its next occurrence (9378894).
  - Plugins and custom agents: `dispatcher.dispatch()` (A2A `message/send`) raises `A2ADispatchError` (a `RuntimeError` with a JSON-RPC `code`) on a bad method or params instead of returning an error envelope; callers must catch it. `agent/discover` and `agent/list` are unchanged (6b09dc8).
- Behavior changes (no action needed): ambiguous entity names (same name, alias, area or containment match, or hybrid scores within 0.02) trigger a clarification instead of a pick; a device that does not confirm its new state within the verify window gets a hedged reply ("I sent the command to X, but it has not confirmed the new state yet.") and is not cached, while known fault states and contradicting states are reported as failures naming the state; tool names must match exactly; a cancel inside a mixed utterance wins and nothing runs; more than 5 intents per turn are reported, not executed; agent tool loops run `max_iterations` rounds (default 3, was 5) (895e026, fcb3dec, c2d82d8, 64a00b0, 803ab25, 45321d0, 72e640f).
- Conversation/Bridge: the bridge services its idle shared WebSocket, retries a turn the container never received over REST, applies one response timeout (`ws_receive_timeout`, now labeled "Response timeout") to WS and REST, answers requests over 500 characters locally instead of truncating, maps 422/429 to specific messages and uses `chat_log.conversation_id`. Every container WS/SSE/OpenAI turn ends in exactly one terminal frame and dispatcher streams are closed; numbered-list stripping keeps dates, in lockstep with the bridge (923d0ad, c904ce3, 82fce18, fb7549d).
- Orchestrator: clarification answers are pinned to the asking agent through an `[ANSWER]` classifier marker; streaming errors and timeouts recover through the fallback agent and are finalized like any turn; a per-request HA-action marker, set on every HA write, stops re-dispatch after a timeout ("sent, could not confirm"); canned lines are localized through mediation and error turns are mediated; sequential send runs content legs concurrently and sends nothing when one fails; `langdetect` runs off the event loop; wake-briefing (background) turns no longer enter history, session memory or the caches (45321d0, 3657fe7, ac65d4c).
- Cache: follow-up and anaphoric turns are never cached (persisted `context_dependent` flag); the origin check applies in both directions; replay requires the entity in the index and a registered agent (fail closed); a semantic misroute suppresses the neighbour instead of deleting it; validator writes are compare-and-swap and run off the loop; invalidation is per key; routing vectors are tagged with their embedding model and foreign vectors are re-embedded; a routing-cache turn ending in the agent's own question no longer invalidates the entry (c814b93, ac65d4c).
- Embedding: the engine is published only after a successful init, loads the model off the event loop at most once, shares one init task and backs off 30 s after a failed init (a093883, 025b0c6).
- Agents and LLM: device verification classifies reached, in progress, unverified and mismatch against the pre-call state, with plausible intermediate states treated as unverified; rejected action objects get a clarification; LLM calls and tool loops honor the dispatch deadline; action blocks beyond the per-turn cap of 8 are reported (`metadata.actions_dropped`); streaming final chunks carry `error` (84e3576, 5031f01, 64a00b0, 72e640f, 803ab25, 9df535b).
- Device executors: parameterized and group actions are never skipped as no-ops; agent domain sets are aligned (climate gains `fan`/`humidifier`, security gains `camera`/`sensor`) and climate uses per-domain services; prompts decline conditional requests; lights fan out one action per entity and ask above 8; every executor returns `executed_command`; media and music use the shared resolver; supported-features checks; relative changes (`brightness_step_pct`, `temperature_delta`, `volume_up`/`volume_down`, `volume_delta`); bare mute sends `is_volume_muted: true` (608897f, f37f5c8, 07bbf14).
- Entity and HA client: user/DB aliases resolve; failed registry lookups are not cached; area/device renames clear the registry cache; the index resyncs after a WS reconnect and keeps newer incremental updates; one shared `fold_text`; the exact `entity_id` stage honors allowed domains; history speech includes the unit; a REST service call falls back to WS only on connect errors (any HTTP response, including 5xx, propagates); WS liveness uses the aiohttp heartbeat; `home.timezone`/`home.location_name` overrides win over HA (895e026, 3adf02b, cf9c844, e87cc8c).
- Timers and alarms: date and time combine in the HA timezone (`today`, `tomorrow`, `+N`, weekday codes, DST-safe) and weekly intervals use an anchor week; lookups search the origin room first, then all rooms, and ask when ambiguous; timer actions never touch alarms; real pause/resume (`paused` survives restarts); snooze cancels only the matching timer; deferred actions follow a per-domain service allow-list and the owning agent's visibility (unlock and disarm are not schedulable); follow-up listening starts only after something was spoken; fallback texts are English and translated by the rewrite agent (0a20566, 9378894, 1a68f3c, b80261a).
- Timer-agent default visibility (#143): migration 46 and the seed add `domain_include` rules for `input_datetime` and `assist_satellite` to `timer-agent`, only where `timer-agent` already has include rules and the domain is not excluded, so labeled alarm helpers ring and satellite announcements and explicit satellite targeting work on default installs; `input_datetime` is removed from `TimerAgent.allowed_domains`, so the timer agent's LLM recall never lists helpers (af7bf50).
- Calendar, lists, automation: calendar reminders fire (closest offset, once per event, all-day aware); update/delete use the HA WS `calendar/event/*` commands with uids and are verified by re-reading; reads merge all visible default calendars; create defaults to one hour and supports all-day events; the `update_event` contract uses `new_*` keys; writes ask when several calendars or lists match; list item matching is unambiguous; automation changes are validated (entity visibility, service allow-list) and updates patch the existing HA config; calendar, list and automation-config results are never cached (c573d4a, 5b18ad2, 905966f).
- Dashboard/API: `POST /api/admin/entity-index/refresh` runs a diff sync and returns added/updated/removed/unchanged counts; `DELETE /api/admin/calendar/events` uses the WS delete command and accepts `recurrence_id`, and `GET` returns `uid`/`recurrence_id`; admin chat errors use fixed text; cache stats run off the loop; home-context overrides apply immediately (5cfcb3c, da145df).
- Security hardening: `TRUSTED_PROXIES` accepts CIDR networks; the per-IP WS limit is checked before the handshake; raw internal error strings are never spoken; a central redaction helper covers action params, LLM responses and tool-argument logs; untrusted prompt data is bounded and wrapped; MCP tool results are truncated and entity ids in MCP arguments are visibility-checked; notify and timer push content cannot render as HA templates (fbc50a1, c904ce3, 72e640f, 0013ae0, c1f76b6).
- Integration: `hacs.json` requires Home Assistant 2025.4.0, matching the manifest (9fca8e0).
- Removed: the `ORCHESTRATOR_LEGACY_PIPELINE` switch (no effect anymore); the non-functional `SNOOZE_5`/`DISMISS` push buttons; the HA WS idle-timeout reconnect (replaced by the heartbeat); fuzzy and prefix tool-name remapping; `extract_explicit_satellite_target` and its German phrase table; the `OrchestratorAgent` `entity_matcher` and `DispatchManager` `call_llm`/`load_prompt_async`/`wrap_user_input`/`mediation_*` constructor parameters (45321d0, ac65d4c, 1a68f3c, e87cc8c, 803ab25, 07bbf14).
- Dependencies: fastapi 0.142.2, mcp 2.3.0, litellm >=1.104.0, aiohttp >=3.14.4, mypy >=2.4.0 (dev) (a385efe, 65f75cc, 53e6899, c473de9, ead48cd).
- Tests: per-theme regression suites; deterministic embedding stub for scenario runs; deterministic filler timing and WS rate-limit tests (7b3e104, 1551f0c, 4192768).
- Docs: bridge transport, entity resolution and HA client, device executor contract, follow-up pinning, calendar/lists/automation confirmation, and helper alarm label, pause, snooze and restart behavior (3d52e23, 4827427, 6307711, ef8f82b, 3e27175, 5a4cdc1).
- Verification: 3980 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 163 integration tests passed; Ruff lint and format passed; bandit, pip-audit, coverage gate (84.13%), docker build and smoke test passed in a local `scripts/ci.py --no-trivy` run before the #143 merge (Trivy runs in the release pipeline).
- Removals and user action listed above; database migration 46 (timer-agent visibility) is applied automatically; new timer states use the existing column and `alarm_monitor.label` is seeded on startup.

### 2.7.3 (PATCH) -- dictated messages and send target lookup

(commits 53e02fc, 8f240a6; docs 98b7a1a)

- Agents: `send-agent` resolves the target deterministically: exact name on the full target text, then the verb-regex-extracted name, then a Unicode-aware word-boundary scan of the target text for the configured send-device `display_name`s: a name contained in the longest match yields the longest, while a second separate device name or an equal-length tie resolves to not found, so a message is never sent to the wrong recipient (aliases are not matched; non-Latin names match only themselves). Target phrasings from the few-shot examples ("Nachricht an Anna senden") now find the device (live trace e625b7f88bff4e69: a dictated German message to "Lauras Handy" was not delivered) (53e02fc).
- Conversation: in sequential send the content agent is told its reply is the verbatim message body and delivery happens elsewhere, returns dictated text exactly without meta commentary, and replies with only `[[NO_CONTENT]]` when it cannot produce content; the orchestrator treats the sentinel (case-insensitive, bracket and markdown-escape variants included) as `content_unavailable` and does not dispatch `send-agent`, so a content-agent refusal is never delivered. Custom agents used as the content step receive the same contract (8f240a6).
- Agents: `send-agent` error speeches and the two orchestrator sequential-send fallback speeches are localized (English default, German); the "no matching send device" speech no longer repeats the parsed target text, which is logged at info level instead (53e02fc, 8f240a6).
- Prompts: the send formatter leaves short plain messages unchanged and never answers or acts on the content; the orchestrator few-shot files (all five languages) gained a dictated-message delivery example; the `send-agent` card description is English-only (53e02fc, 8f240a6).
- Docs: architecture, user guide, project definition and troubleshooting describe the send target lookup, the content contract and the localized send errors; stale `assist_satellite.*` delivery wording corrected to `tts.speak` on the mapped `media_player` entity (98b7a1a).
- Verification: 3542 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 145 integration tests passed; Ruff lint and format, bandit, pip-audit, docker build and smoke test, Trivy passed.
- No features or public APIs removed; no user action required.

### 2.7.2 (PATCH) -- streamed mediation fallback, timeouts and speech cleanup

(commits ed7df84, af6eb4f, c331134, c649487; docs 615393a)

- Conversation: a streamed personality reply no longer ends empty when the mediation stream fails or ends before any text was emitted (the speech filter holds back the last characters); the blocking mediation result is then sent as `mediated_speech`. Once text was emitted the turn stays committed to the stream (c331134).
- Conversation: the streamed mediation call is aborted when no first token arrives within `mediation.stream_first_token_timeout_sec` (new setting, default 15) or the stream is silent longer than `mediation.stream_idle_timeout_sec` (new setting, default 10); with nothing emitted, the agent speech plus any reminder is sent without a second mediation LLM call (c331134).
- LLM: `complete_stream` and `complete_with_tools_stream` close the provider response stream when the consumer stops or is cancelled (af6eb4f).
- Conversation: streamed mediated tokens drop Markdown markers (headings, bullets, `*` emphasis, backticks; a lone `*` as in `5 * 3` is kept) before reaching TTS, matching the stripped `mediated_speech`; markers are removed before `[FOLLOWUP]` detection so `**[FOLLOWUP]**` is recognised (ed7df84, c331134).
- Trace: the dispatch span records `mediation_streamed`, `mediation_first_token_ms`, `mediation_fallback` and `mediation_truncated` instead of the misleading `non_filler_tokens_buffered_until_terminal`; redaction keeps boolean and numeric values under `token` keys (flags, counts, timings) while string secrets stay redacted (c331134, c649487).
- Docs: corrected the 2.7.1 note that claimed personality replies arrive in one piece (mediation output already streams); configuration and architecture docs describe the streaming default and fallback rule (615393a).
- Verification: 3488 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 145 integration tests passed; Ruff lint and format passed.
- No features or public APIs removed; no user action required (the two new settings are seeded on startup).

### 2.7.1 (PATCH) -- Open WebUI chat polish and trace user id

(commits 6f80bc1, 4948a15; docs b847cf2)

- Conversation: the OpenAI-compatible `/v1` ingress (source `openai`) no longer generates filler phrases, so no filler LLM call runs and the first agent token is not delayed by the filler threshold (6f80bc1).
- Conversation: `openai` turns never request a voice follow-up (`voice_followup` false in the result and the trace); the pending clarifying question is still kept for the typed answer (6f80bc1).
- Conversation: `/v1/chat/completions` drops leading whitespace in streamed content and strips non-stream content, so answers no longer start with blank lines in Open WebUI (6f80bc1).
- Trace: every orchestrator turn records the request `user_id` on the root span (kept verbatim by redaction only for opaque ids); trace detail shows it as "User", so the Open WebUI to Home Assistant user mapping is verifiable from a trace (4948a15).
- Verification: 3463 container tests passed (1 skipped, 9 xfailed, 3 xpassed); Ruff lint and format passed.
- No features or public APIs removed; no user action required.

### 2.7.0 (MINOR) -- Open WebUI connection and external user mapping

(commits a39bca9, b2fbc0c; docs 8052d4b)

- API: OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions` (container API key, conversation rate limit) so Open WebUI can chat with and control the house. The last user message becomes one orchestrator turn (trace source `openai`); conversation ids come from `X-OpenWebUI-Chat-Id` (fallback: hash of user and first message); language follows the `language` setting like the dashboard chat; streaming maps internal frames to `chat.completion.chunk` events (b2fbc0c).
- API: Open WebUI background tasks (`X-OpenWebUI-Task` header or `### Task:` prompt prefix) get title/tags/follow-up/query stubs, never reach the orchestrator (so they cannot execute Home Assistant actions) and do not consume the conversation rate limit (b2fbc0c).
- Dashboard: the Persons page lists Open WebUI users and maps each to a Home Assistant user (`/api/admin/external-users`); mapped users run with that `user_id`, so calendar and memory match voice requests. New table `external_user_mappings` (migration 45, applied automatically) (a39bca9).
- Docs: `docs/deployment.md` "Open WebUI" covers the connection, `ENABLE_FORWARD_USER_INFO_HEADERS=true`, a separate task model (recommended) and the `X-OpenWebUI-Task` header as safety net (8052d4b).
- Verification: 3447 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 145 integration tests passed; Ruff lint and format passed.
- No features or public APIs removed; no user action required. Open WebUI setup is optional.

### 2.6.0 (MINOR) -- visible rewrite failures and reasoning effort "none"

(commits 3262043, aaa0fe0)

- Cache: a failed rewrite on an action-cache hit is now reported as failed -- the `rewrite` span gets status `error`, `success: false` and `fallback: "cached_response"`, analytics count a failure, and the trace view shows "Rewrite failed; cached response returned". Previously the rewrite agent returned its input on any LLM error and the failure was recorded as a success; on live, a provider 404 (`model_not_found`) went unnoticed from 2026-09-26 (trace `17804c2714e641ee`) (3262043).
- Cache: when the rewrite fails or is disabled, the reply is the stored mediated response (the speech heard when the entry was cached) instead of the raw English agent template ("Done, X is now on.") (3262043).
- Agents: per-agent and cache-validator reasoning effort accept `none` (sends `reasoning_effort="none"`), distinct from Default (parameter not sent). `rewrite-agent` defaults to `none`; migration 44 applies it to existing installs only where no value was chosen (aaa0fe0).
- Docs: the rewrite runs on every action-cache hit (not only with a personality prompt); its model, timeout, temperature, max tokens and reasoning effort come from the `rewrite-agent` agent configuration. The settings `rewrite.model` / `rewrite.temperature` are stored only and have no runtime effect.
- Note: some reasoning models reject `none` (likely Groq `gpt-oss`, OpenAI `gpt-5`); set Reasoning Effort to Low for those. A rejected call is now visible as a failed rewrite.
- Verification: 3393 container tests passed (1 skipped, 9 xfailed, 3 xpassed); Ruff lint and format passed.
- No features or public APIs removed; no user action required beyond choosing a working rewrite-agent model if the current one is unavailable.

### 2.5.4 (PATCH) -- review fixes for timers, alarms, cache and HA WebSocket

(commits 5f5e87d, 925ecdf, e5e1986, 09d5fff, 01b124e; docs 7520247)

- Timers: a rescheduled timer whose old task was cancelled no longer drops tracking of its replacement, so a rescheduled-then-cancelled alarm no longer fires; a failed recovery fire is marked fired instead of repeating at every restart; a dispatch failure no longer ends a recurring alarm series (5f5e87d).
- Alarms: `AlarmMonitor` evaluates `input_datetime` alarms in the HA timezone instead of the container clock (UTC) and fires only within 60 s after the alarm time, never early (925ecdf).
- Cache: `SqliteCacheStore.upsert` writes every entry of a batch; cache import previously stored one row per 500-entry batch (e5e1986). Multi-action turns are never action-cached, also when all blocks target one entity or the turn partially failed, via the new internal `ActionExecuted.multi_action` flag (09d5fff).
- HA client: WebSocket reconnect no longer opens a second session per reconnect, and handshake errors (CLOSE frame, invalid JSON) no longer kill the WebSocket task (01b124e).
- Docs: Prime Directive 13 now allows per-language few-shot assets with English as default and fallback, matching the language-aware routing catalogs introduced in f201778 (7520247).
- Release: the GitHub Release body is now taken from the matching `VERSION.md` section, followed by auto-generated notes.
- Includes the 2.5.3 dependency updates, which were bumped but never tagged.
- Verification: 3377 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 145 integration tests passed; Ruff lint and format passed.
- No features or public APIs removed; no user action required.

### 2.5.3 (PATCH) -- dependency updates

(commits eca3959, 9687b48, e2267ea, cca9156, d6bbccd, c072e08)

- Runtime: `uvicorn[standard]` 0.53.0 -> 0.54.0 (#116), `litellm` floor raised to `>=1.103.1,<2.0.0` (#114), `sentence-transformers` 6.0.0 -> 6.1.0 (#110; the multimodal input-ordering change does not affect text-only embeddings).
- Dev tooling: `ruff` 0.16.7 -> 0.16.9 (#117), `pytest-mock` floor raised to `>=3.16.0` (#115).
- CI: `github/codeql-action` 4.38.0 -> 4.38.2 (#118).
- Verification: 3354 container tests passed (1 skipped, 9 xfailed, 3 xpassed), 145 integration tests passed; Ruff lint and format passed.
- No code changes, no features or public APIs removed; no user action required.

### 2.5.2 (PATCH) -- multi-action commands execute every emitted action

- Agents: domain agents now execute every fenced JSON action block the LLM emits, in utterance order -- previously `parse_action` returned after the first valid block, so "Ambiente Wohnen und Innenhofueberdachung ausschalten" silently dropped the second action (live trace `1f01c7feff2e411e`). Each action gets its own `ha_action` span; a raised action degrades to a per-action error without aborting the remaining actions, and only an all-failed multi turn attaches a turn-level error (matching single-action `ACTION_FAILED` semantics).
- Parser: new `parse_actions()` collects, deduplicates and validates all fenced/raw JSON actions (cap 8); `parse_action()` remains as a first-element wrapper.
- Models: `ActionExecuted` gains `entity_ids` (all acted-on ids; `entity_id` keeps the primary target) and `TaskResult` gains `actions_executed` (full per-action results, set only on multi-action turns); the public `ActionResult` shape is unchanged.
- Cache: turns that executed more than one entity store a routing entry only and never an action-cache row -- a single `CachedAction` cannot replay N service calls; routing-cache storage still requires verified execution.
- Conversation memory: every successfully executed entity becomes a recency hint for anaphora, not just the first.
- Prompts: all nine domain prompts now state the contract explicitly -- one fenced JSON code block per action.
- Verification: full container suite passed including new multi-action regressions (two-block parsing, ordering, per-action results, partial/all failures, executor exceptions, cache skip, recency extraction); Ruff lint and format passed.
- No features or public APIs removed; no new dependencies; no user action required.

### 2.5.1 (PATCH) -- code review fixes: HA service responses, WebSocket deadlocks, streaming

(commits 1a6ba8f, fe331ce, fbf3962, d8afbb7)

- Dashboard: restored toast notifications and command-palette keyboard selection (commit 1a6ba8f).
- HA client: REST `call_service(return_response=True)` now unwraps HA's `service_response` envelope like the WebSocket path; calendar events (calendar agent, wake briefing, reminders, admin calendar) and todo list reads returned nothing or wrong items over REST before. The executor-local unwrap in the climate forecast path was removed.
- HA WebSocket: handshake/auth failures no longer self-deadlock on the connection lock (reconnect loop stayed stuck forever after an invalid token or half-open socket); closing the session now fails pending command futures immediately.
- Entity index: registry-update handlers run as serialized background tasks instead of blocking the WS receive loop (previously a 10 s stall per event that also wiped hidden-entity filtering); a failed hidden-entity fetch keeps the last known set and is never cached.
- Admin `POST /api/admin/entity-index/refresh` runs the rebuild off the event loop and applies the same lookups and hidden-entity filtering as the periodic sync.
- LLM streaming: `complete_stream` no longer aborts on the usage-only trailer chunk it requests; token usage is now read from the trailer in both streaming paths (previously never recorded).
- Streamed mediation: a shared `StreamedSpeechFilter` keeps parenthetical asides and `[FOLLOWUP]` fragments (including a tag followed by whitespace/newline) out of the spoken token stream, matching the stored text.
- A2A: invalid task payloads return a JSON-RPC invalid-params error instead of raising; calendar and lists agents run in the internal HA-call scope (no false direct-write warnings).
- Visibility rules cache: a fetch racing an invalidation can no longer write stale rules back.
- Admin API: `GET /api/admin/logs?since=<invalid>` returns 400 instead of 500; allowed WebSocket origins are recomputed after an HA connection change.
- Docs: API reference corrected (`/api/health` requires the API key and has no `version` field, `/healthz`/`/readyz` probes documented, WS `?token=` documented as removed, MCP agent-tool routes use the `/api/admin/mcp-servers` prefix); deployment, backup and troubleshooting guides point healthchecks at `/healthz`.
- Verification: 3330 container tests passed (1 skipped, 9 xfailed, 3 xpassed); Ruff lint and format passed.
- No features or public APIs removed; no new dependencies; no user action required.

### 2.5.0 (MINOR) -- noise route for silent false-trigger suppression

(commit f4c7b91)

- Orchestrator: new `noise` pipeline directive -- the classifier routes contextless fragments and background chatter (TV/radio bleed-through from accidental wake-word activations) to a silent route that exits before dispatch: no agent call, no TTS, no conversation turn, no cache writes. The turn is still traced with `routing_agent=noise` so suppression stays measurable.
- Pending clarifying questions are re-armed when a noise turn consumed them; a legitimately answered question can no longer be resurrected by a later noise turn.
- `cancel-interaction` keeps its dismiss-the-turn semantics; the classification prompt gained RULE 4b plus noise examples in all five languages (de/en/fr/it/es).
- Defensive exclusions keep `noise` out of routing/action caches, mediation, dispatch, and the admin domain-agent map.
- 8 new regression tests cover silent REST/streaming responses, no-dispatch guarantees, pending-question restore, and sanitize behavior. Container suite: all tests pass except 6 pre-existing MCP server tests failing on an unrelated local `mcp` package version mismatch (`ServerRequestContext` import).
- Docs/process: adopted the AGENTS.md operating standard (brain/, skills, knowledge library); no runtime behavior change (commit 1ec6d13).
- No features or public APIs removed; no new dependencies.

### 2.4.2 (PATCH) -- cache replay, bridge lifecycle and timeout fixes

(commit eeada60)

- Cache replay: bind origin-dependent action rows to their ingress area/device, force a fully live turn after provenance rejection, preserve executor-confirmed climate commands and payloads, and individually relearn malformed or legacy action rows.
- HA integration: migrate available legacy connection values safely, keep coalesced bridge requests alive for remaining waiters, cancel unobserved work on last-waiter cancellation or unload, and enforce finite positive bridge timeouts.
- Custom agents: persist optional per-agent timeouts at creation and validate create/update values consistently; create omission or `null` uses the loader default, while update omission preserves an override and `null` clears it.

- Climate cache replay retains the actual executed service for fan aliases and normalized humidity, temperature-range, and single-bound payloads.
- Legacy HA connection options take precedence over stale data; unrelated options survive migration and duplicate identities are rejected before mutation.
- Legacy action rows without valid provenance are relearned on access; incompatible imported rows are skipped. No user action is required.
- Regression verification: 3287 container tests and 145 integration tests passed; coverage 82.28%; Ruff lint and format passed. Report-only mypy diagnostics are unchanged from the baseline.
- No features or public APIs removed; no new dependencies.

### 2.4.1 (PATCH) -- provider preservation and trace filter fixes

(commit 6bb3bb3)

- Custom providers: preserve API keys on omitted or empty input and preserve headers unless replacement is explicitly selected. An explicit empty header map clears stored headers; nonempty maps replace them without exposing existing secrets.
- Traces: search both user input and conversation ID consistently across list, count, and CSV export using shared filter predicates.
- Date filters: include the entire selected UTC end date using an exclusive next-day boundary; invalid exact calendar dates return HTTP 422. Existing timestamp-style filter comparisons remain unchanged.
- Added regression coverage for provider editing, UI payloads, conversation search, pagination, CSV parity, and calendar boundaries; updated API and user documentation.
- No features or APIs removed; no new dependencies or data migrations.

### 2.4.0 (MINOR) -- dashboard and trace inspection rework

(commit d0bca35)

- Dashboard: coherent responsive spacing, readable controls, dedicated settings navigation, request/latency/cache metric hierarchy, and horizontal/stacked overview comparisons.
- Agents and Chat: local agent filtering and editable sample prompts that fill the composer without sending or replacing a draft.
- Traces: request-led rows, grouped filters/reset, retained-result refresh states, bottom paging, and responsive layouts. Trace detail now pairs an elapsed-time hierarchy timeline with a grouped inspector while retaining diagnostic payloads and metadata.
- Dashboard correctness: guarded overview loading expressions and corrected the trace session link; executable UI behavior tests and isolated browser checks cover the changed workflows.
- Layout: timeline and inspector share the same desktop height; shared grid cards align without extra sibling margins.
- Removed the old trace-detail timeline presentation and duplicate latency display; raw trace/span records remain available.


### 2.3.6 (PATCH) -- dependency updates

(commits cdfdb5b, a08db34, b7c36cf, 41e4b3d, 01a01b4, da934bc)

- chore(deps): github/codeql-action 4.38.0 (from 4.37.9) (#103, commit cdfdb5b)
- chore(deps): cryptography 50.0.1 (from 50.0.0) in /container (#102, commit a08db34)
- chore(deps-dev): ruff 0.16.6 (from 0.16.5) in /container (#101, commit b7c36cf)
- chore(deps): mcp 2.2.0 (from 2.1.1) in /container (#100, commit 41e4b3d)
- chore(deps): litellm >=1.100.0,<2.0.0 (from >=1.99.0) in /container (#99, commit 01a01b4)
- chore(deps): ddgs >=9.16.0,<10.0.0 (from >=9.15.0) in /container (#98, commit da934bc)
- CI green on all merge runs (quality + security)

### 2.3.5 (PATCH) -- dependency updates

(commits d84772a, 52026d1, c2f9aca, 094fe5c, 839207b)

- chore(deps): litellm >=1.99.0,<2.0.0 (from >=1.98.0) in /container (#93, commit d84772a)
- chore(deps): uvicorn 0.52.4 (from 0.52.3) in /container (#94, commit 52026d1)
- chore(deps-dev): ruff 0.16.5 (from 0.16.4) in /container (#95, commit c2f9aca)
- chore(deps): python-dotenv >=1.2.3 (from >=1.2.2) in /container (#96, commit 094fe5c)
- chore(deps): pydantic 2.13.5 (from 2.13.4) in /container (#97, commit 839207b)
- CI green on all merge runs (quality + security)

### 2.3.4 (PATCH) -- exact-name bonus in recall scoring

(commit 60ab198)

- fix(agents): live verification of 2.3.3 showed the field-class scoring alone did not close the "Kueche ausschalten" clarification loop -- prefix-named siblings ("Kueche Steckdose 1", "Satellite Kueche ..." switches) contain the name token "kuche", so all candidates still tied and the ambiguity annotation kept firing. The name class now gets a +1 exact-name bonus when every token of the friendly name (or an alias) appears verbatim in the query; identical names both receive the bonus and stay tied (commit 60ab198)
- verified end-to-end on the local deployment: "Kueche ausschalten" executes light.kuche immediately; a genuine tie (two "Sonos Move" media players) asks once, and the answer "Sonos Move 3" executes via the follow-up choose-and-act path with routing/action caches bypassed
- targeted recall/actionable suites 222 passed; ruff check + format clean

### 2.3.3 (PATCH) -- clarification loop termination and follow-up awareness

(commit 85b6b1b)

- fix(agents): keyword recall now scores entity tokens per field class (name/identity/area) instead of a flat set -- same-area siblings no longer tie with the exact name match, so the ambiguity annotation ("ask, don't guess") stopped firing on every turn of a clarification loop (commit 85b6b1b)
- fix(agents): follow-up turns are now explicit: a pending-question map (300s TTL, single-shot) marks the answering turn via TaskContext is_followup/pending_question; the orchestrator classify gets a merge hint to fold the answer into one condensed task, action-cache replay and routing cache are bypassed while a question is pending, and the agent's candidate block inverts "do not guess" into choose-and-act (commit 85b6b1b)
- diagnosed from live trace 30d2424343304672 ("Kueche ausschalten" asked three clarifying questions instead of acting)
- full container suite 3212 passed (coverage 82.10%, gate 80%); HA integration suite 110 passed; ruff check + format clean

### 2.3.2 (PATCH) -- filler-agent registration fix and cancel-ack token budget

(commits 9bd07f4, b525150, 9773a1b)

- fix(agents): restore filler-agent and send-agent registration via package imports -- both modules were never imported after the decorator refactor, so install_all_agents silently skipped them and every filler dispatch failed with "Agent not found: filler-agent"; includes a regression test covering all 17 built-in agent ids (commit 9bd07f4)
- fix(agents): cancel-ack no longer overrides max_tokens=30 (reasoning models exhausted it on thinking tokens, producing empty acks); the agent_configs value applies instead (1024, admin-adjustable); fresh installs no longer preconfigure a filler-agent model (commit b525150)
- docs(skills): new agenthub-csrf skill documents the CSRF login flow; admin-api skills reference it (commit 9773a1b)
- full container suite 3203 passed; ruff check + format clean

### 2.3.1 (PATCH) -- adaptive max_tokens retry

(commit eeda7f3)

- fix(llm): empty completion with finish_reason=length (reasoning models exhausting max_tokens on thinking tokens) now retries once with a doubled token budget (cap 32768) instead of the same budget that failed deterministically; the error message names the retry budget (commit eeda7f3)
- chore(db): higher seed default max_tokens for fresh installs: orchestrator 1024->4096, twelve agents 1024->2048; send/rewrite/filler unchanged (commit eeda7f3)
- verified end-to-end on the local deployment: a forced finish_reason=length fires the doubled-budget retry and degrades gracefully; full container suite 3202 passed

### 2.3.0 (MINOR) -- language-aware orchestrator prompt rework

(commit f201778)

- fix(orchestrator): misrouting when entity names imply the wrong domain (e.g. the light "Ambiente-Wohnen" routed to scene-agent): the routing prompt now puts a hard output contract first, uses prioritized routing rules (action verb beats entity name; scene-agent only on explicit scene wording), and bans invented domain words in condensed tasks (commit f201778)
- feat(orchestrator): few-shot agent catalog externalized into per-language files `orchestrator_examples_<lang>.txt` (de, en default/fallback, es, fr, it) with language normalization and English fallback -- a new language is a new prompt file, no code change (commit f201778)
- refactor(orchestrator): removed the phantom `[SEQ]` classification marker; sequential delivery order is enforced by the sanitizer (commit f201778)
- fix(orchestrator): `strip_seq_rule` markers never matched the prompt, so sequential delivery rules were never stripped when send-agent is unavailable (commit f201778)
- verified end-to-end against the local deployment (qwen-3.8-27b): 17/17 routing battery incl. the "Ambiente Wohnen" misrouting class; full container suite 3199 passed

### 2.2.1 (PATCH) -- options dialog "expected str" fix

(commit e16adcd)

- fix(integration): the options dialog could not be saved ("expected str") -- the WebSocket receive timeout TextSelector carried a numeric default (stored options hold floats, the fallback constant an int), which the HA frontend selector validation rejects for text fields; the default is now formatted as a string (commit e16adcd)

### 2.2.0 (MINOR) -- HA integration log shipping + voice-path fixes

(commits 117d502, 98d80b2, d7742da)

- feat(logs): the HA integration can ship its log records to the container -- opt-in options toggle + level selector (default off), batched POST /api/logs/ingest (every 5 s, queue 500 / batch 100, drop-and-count with backoff); entries appear with source "ha" in the container log stream/dashboard (commit 117d502)
- feat(logs): trace correlation -- the container returns trace_id on WS/SSE done frames (StreamToken.trace_id; X-Trace-Id header already existed on REST), and shipped integration logs carry trace_id/conversation_id (commit 117d502)
- fix(integration): ESP intent-failed on every REST fallback turn -- the integration awaited the sync ChatLog.async_add_assistant_content_without_tools (TypeError); confirmed on HA 2026.8.3 (commit d7742da)
- fix(integration): WS_IDLE_THRESHOLD 60 -> 25 s so dead-socket probes happen before uvicorn's 40 s idle kill (ws-ping-interval 30 + ws-ping-timeout 10) -- spaced-out voice commands use WS again instead of always falling back to REST (commit d7742da)
- fix(container): routing-cache re-poisoning loop closed -- a poisoned served routing entry is invalidated BEFORE store_after_dispatch and no new routing row is stored for that turn (commit d7742da)
- fix(integration): ConversationResult carries the HA-side conversation_id on all paths (container id no longer forwarded; HA regenerates unknown-but-valid ULIDs, which silently broke follow-up session continuity) (commit 98d80b2)
- fix(container): routing store guard normalized -- action_executed None/non-dict (nothing executed) never stores routing. Behavior change: pure small talk is no longer routing-cached and re-classifies via LLM each turn (commit 98d80b2)

### 2.1.0 (MINOR) -- cache validator audit trail

(commit 0bdb344)

- feat(cache): the action-cache validator now writes a per-entry audit trail (`cache_validator_audit`, migration 43): run_id linkage, entry identity (entry_id, query_text, language, service, entity_id), verdict, raw LLM verdict, old/new response_text and original_response_text, deleted flag -- corrected and deleted entries are fully reconstructable (commit 0bdb344)
- feat(api): paginated endpoint `GET /api/admin/cache/validate/history/{run_id}/entries` (commit 0bdb344)
- feat(dashboard): validator history rows are clickable, drill-down detail panel with old/new texts and pagination (commit 0bdb344)
- feat(config): new setting `cache.validator.audit_retention_days` (default 90) with automatic pruning after each scan (commit 0bdb344)

### 2.0.2 (PATCH) -- dependency updates

(commits cad112d, 5b9e4bf, 9e35465, 28a2184, f0e5397, 7bc7e96)

- chore(deps): mcp 2.0.0 -> 2.1.1 -- low-level stdio servers are unaffected by the MCPServer outputSchema change (commit 5b9e4bf)
- chore(deps): litellm >=1.97.0 -> >=1.98.0 -- proxy/UI/provider fixes only, no library API changes (commit 28a2184)
- chore(deps-dev): mypy >=2.3.1, ruff 0.16.4, pre-commit 4.6.2 (commits 7bc7e96, 9e35465, cad112d)
- chore(deps): github/codeql-action 4.37.7 -> 4.37.9 (commit f0e5397)

### 2.0.1 (PATCH) -- no-op executions never enter the action cache

(commit 5583d06)

- fix(cache): executor no-op short-circuits (entity already in the target state) are now marked `noop=True`, propagated via `ActionExecuted`, and skipped at action-cache storage -- previously the state-dependent response text ("already off") was cached and would be factually wrong when replayed later (commit 5583d06)

### 2.0.0 (MAJOR) -- HA floor 2025.4, official chat-log/TTS streaming replaces push machinery

(commits 3d51899 + release commit)

BREAKING: the minimum Home Assistant version is now 2025.4.0 (`continue_conversation` on `ConversationResult` and the `ConversationEntity.async_process` default wrapper are required). For spoken streaming, HA >= 2025.7/2025.8 + a streaming TTS engine (wyoming-piper 1.6+) + ESPHome firmware >= 2025.6.2 is recommended.

- feat(integration): official chat-log delta streaming -- `_attr_supports_streaming = True` and responses are streamed via `chat_log.async_add_delta_content_stream`, so HA >= 2025.7 pipelines feed tokens to streaming TTS while the turn is still running
- feat(integration): the container filler becomes an in-stream preamble (first content of the assistant message) instead of an out-of-band early return; the final result speech is filler prefix + answer, so chat-log content and spoken text agree
- fix(integration): every response path (WS token stream, mediated done, single-burst done, REST, canned errors) now returns `ConversationResult(continue_conversation=...)` in the same turn
- refactor(integration): push machinery removed -- filler-first handoff, `_post_filler_push`, `_sentence_stream_task`, satellite idle gating, `assist_satellite.announce`/`start_conversation` fallbacks, and the pending-follow-up correlation map are gone; REST turns and the canned connection-drop message are added to the chat log explicitly
- fix(container): every clarifying-question path now sets `voice_followup` -- not-found LLM clarification and deterministic `_ambiguous` disambiguation for all domains (previously light-only), and parse-miss questions follow the spoken-question heuristic (trailing `?`) instead of the recall-ambiguity gate
- fix(integration): follow-up questions return `ConversationResult(continue_conversation=True)` in the same turn on every path where the flag is knowable -- single-burst done frames no longer take the sentence-stream handoff, so HA keeps the chat session (same `conversation_id`) and ESPHome satellites re-listen natively
- fix(integration): the filler-first `assist_satellite.start_conversation` fallback (which always opens a fresh HA chat session) now records a pending-follow-up entry keyed by device/user (TTL 300 s) so the answer turn is re-correlated to the original `conversation_id` container-side

### 1.51.0 (MINOR) -- entity resolution rework: agent-side keyword recall, closed entity_id contract

(commits 505ad36, 9ed39d5, c1f85e8)

- feat(entity-resolution): orchestrator pre-resolution removed (no ingress matcher pass, no candidate envelope); the orchestrator routes only (commit 505ad36)
- feat(entity-resolution): agents recall entities themselves -- keyword-only over agent-visible entities (name/alias/area tokens, compound containment), whole list for small domains, top-12 otherwise; embeddings removed from entity matching entirely (embedding infra stays for routing cache and memory) (commit 505ad36)
- feat(entity-resolution): closed contract -- the agent LLM selects an entity_id verbatim from the injected candidate list; the executor validates fail-closed (hallucinated ids rejected, no matcher re-run) instead of resolving a free-form name string (commit 505ad36)
- fix(entity): compound words without spaces now match (space-insensitive exact friendly-name compare; compound-aware span admission with the existing floor rule), e.g. "Innenhofüberdachung" -> light.innenhof_uberdachung (commit 505ad36)
- fix(cache): routing cache hygiene -- only verified routing decisions are cached (schema v6, v5 entries purged at startup), and a served routing entry is invalidated when the cached agent's turn fails (no more wrong-agent cache lock-in) (commit 505ad36)
- refactor(traces): dead ingress span rendering removed (commit 9ed39d5)
- feat(traces): entity_resolution span carries recall metadata (candidate pool with hit counts); new entity_validate span surfaces accepted vs rejected LLM entity picks in the timeline (commit c1f85e8)

### 1.50.1 (PATCH) -- entity matcher underscore/plural tolerance, voice follow-up idle gating

(commits a05ae48, 40aa91b, 6dcaa6e)

- fix(entity): normalize underscores to spaces in tokenization and deterministic lookup so underscore-joined queries and cached snake_case query expansions match (e.g. jalousie_mitte -> cover.jalousie_mitte via exact_friendly_name) (commit a05ae48)
- fix(entity): length-guarded near-miss token coverage (Levenshtein >= 0.85) in the span loop so close singular/plural name variants resolve (Jalousien Mitte -> Jalousie mitte, previously no_match); postings, embeddings and thresholds unchanged (commit a05ae48)
- fix(integration): sentence-stream voice follow-up now waits for the satellite to return to idle (max 8 s) before assist_satellite.start_conversation and skips on a newer turn — fixes satellites stuck in processing when the response arrived in a single end-of-turn burst; shared _SatelliteIdleTracker with _post_filler_push, explicit HomeAssistantError handling (commit 40aa91b)
- docs(troubleshooting): document matcher tolerance and follow-up idle gating (commit 6dcaa6e)

### 1.50.0 (MINOR) -- routing cache tier 2: entity bindings, tier visibility in dashboard

(commits 4bb1178, e3745bb)

- feat(cache): routing-cache exact hits now persist and consume resolved entity candidates (entity_id, friendly_name, score), skipping the ingress matcher pass and the agent-side deterministic re-resolution (Tier 2); agent LLM and HA execution still run live (commit 4bb1178)
- feat(cache): routing cache schema bumped to v5 (startup purges v4 entries; action cache unchanged); `cache_lookup` span metadata `cache_tier` migrated from strings to numeric 0-3 (commit 4bb1178)
- feat(cache): semantic hits, empty candidate payloads and failed visibility rechecks fall back to Tier 1 (drift guard: entity bindings are consumed on exact hits only) (commit 4bb1178)
- feat(dashboard): trace detail span panel shows cache tier badge (Tier 0-3), hit type, and skipped/source for cache-skipped spans; cache page routing entry detail shows entity candidates (commit e3745bb)

### 1.49.2 (PATCH) -- sentence-transformers 6.0, dependency updates

(commits 257bcac, 7beaa15, ab47ed1, 907c85d, f87b243, 1e235ef, e03a595; PRs #81-#86)

- chore(deps): bump sentence-transformers 5.6.1 -> 6.0.0 (#85) -- major upgrade verified via full Docker build + runtime smoke test (transformers 5.15.1, huggingface-hub 1.28.0, torch 2.13.0+cpu; e5-base encode returns correct 768d embeddings)
- fix(dashboard): make login footer span full width (commit 257bcac)
- chore(deps): bump uvicorn 0.51.0 -> 0.52.3 (#81), ddgs >=9.15.0 (#82), litellm >=1.97.0 (#83), pydantic-settings 2.14.2 -> 2.15.0 (#84), github/codeql-action 4.37.6 -> 4.37.7 (#86)

### 1.49.1 (PATCH) -- mcp 2.0 migration, dependency updates

(commits 1832fa1, 3dba00d, b83fba3, 51f64ea, 8444f49, 39a83b6; PRs #75-#80)

- chore(deps): migrate to mcp 2.0.0 (#78) — low-level MCP servers (wikipedia, duckduckgo) rewritten to the v2 constructor-handler API with explicit ListToolsResult/CallToolResult and is_error error paths; MCP clients switched to snake_case tool attributes; external MCP servers unaffected (protocol negotiation)
- chore(deps): bump aiohttp >=3.14.3 (#79), litellm >=1.95.0 (#77), fastapi 0.141.1 (#76), github/codeql-action 4.37.6 (#80)
- chore(deps-dev): bump ruff 0.16.1 (#75)

### 1.49.0 (MINOR) -- Semantic session memory, e5-base embeddings, trace span fixes

(commits 40f0ede, 079b748, 25a7182)

- feat(memory): add semantic session memory with recall injection — past-session turns embedded (session_memory.db) and matched into the orchestrator context; blocking/best-effort wait modes, per-user scoping (commit 40f0ede)
- feat(trace): add memory_retrieval and fix ingress_resolution timeline spans — ingress/memory overlap with classify now visible in the trace timeline (commit 079b748)
- feat(embedding): switch default local model to multilingual-e5-base (384d -> 768d); auto-rebuild of entity index, routing cache and session memory on model change; Dockerfile bakes model weights; export/import embedding_model header fixed; measured thresholds unchanged (commit 25a7182)
- refactor: rename display identifiers from agent-assist to ha-agenthub (commit 1a59acd)
- chore(release): bump version to 1.49.0

### 1.48.2 (PATCH) -- Alpine template fix, cryptography CVE bump, brand assets

(commits 8e08442, fd7c657, cd53ff1 + dependency bumps #66-#74)

- fix(dashboard): correct Alpine `x-for` typo in device class agent mapping (commit fd7c657) — device-class agent mapping list rendered incorrectly
- fix(deps): bump cryptography 49.0.0 -> 50.0.0, fixes CVE-2026-69247 (commit cd53ff1)
- chore(brand): restyle favicon and brand assets to the warm amber dashboard theme (commit 8e08442)
- chore(deps): bump fastapi 0.139.0 -> 0.140.0 (#73), sentence-transformers (#70)
- chore(deps-dev): bump ruff 0.15.21 -> 0.16.0 (#71), pre-commit 4.6.0 -> 4.6.1 (#72), mypy (#66)
- chore(deps): bump actions/setup-python 6 -> 7 (#69), github/codeql-action 4 -> 4.37.3 (#74)
- chore(release): bump version to 1.48.2

### 1.48.1 (PATCH) -- Follow-up TTS leak, weather forecast envelope, entity-resolution reuse

(LIVE_ISSUES work; commit 29c08b9)

- fix(agents): `[FOLLOWUP]` marker no longer reaches TTS on streamed voice turns — streaming mediation now holds back a trailing 10-char window and flushes only the stripped remainder (`orchestrator.py` emission site; HA consumers see clean frames)
- fix(agents): `query_weather_forecast` unwraps the REST `service_response` envelope from `weather.get_forecasts` (tolerant for both response shapes); adds a WARNING log in the previously silent empty-forecast branch
- perf(agents): dispatched agents reuse the orchestrator's visibility-filtered ingress candidates (`DispatchTask.candidates`) when unambiguous instead of re-resolving serially (~400 ms saved per turn); ambiguity gap, visibility snapshot and ContextVar publication preserved
- chore(release): bump version to 1.48.1

### 1.48.0 (MINOR) -- Entity resolution redesign + token preselection

(TOKEN_PRESELECTION + ENTITY_RES_REDESIGN + ENTITY_RES_FOLLOWUP work)

- feat(entity): token-based candidate preselection with IDF ranking and df-ratio cap (TOKEN_PRESELECTION + Addenda A/B)
- feat(entity): ingress entity resolution parallel to classification with two-phase visibility (unfiltered pool -> per-agent filter, K=5 on `DispatchTask.candidates`)
- feat(entity): span-based scoring with IDF coverage + Floor-Regel (0.65 floor for verbatim full-name spans); containment/reverse-containment/token-overlap bonuses removed
- feat(agents): agent LLM may emit `entity_id` from the candidate list for state-changing actions; deterministic-first validation extended with fail-closed existence check and per-action domain gates
- feat(agents): `last_entities` anaphora hints; ambiguity annotation on close top-1/top-2 score gaps
- refactor(entity): verbatim_terms retired end-to-end (stage a+b); Directive 4 rewritten to deterministic-exact-first
- fix(agents): prose clarifying questions on the parse-miss path now request voice follow-up
- chore(release): bump version to 1.48.0

### 1.47.2 (PATCH) -- Routing-cache empty-cache guard + embedding keep-alive

(CACHE_EMBED_WARMUP work)

- fix(cache): skip semantic routing-cache tier (embedding encode + k-NN) when the routing cache has 0 entries; fixes a multi-second cache_lookup stall on the first turn after long idle when the cache is empty
- feat(cache): add periodic embedding keep-alive (`run_embedding_keepalive`) that keeps the local SentenceTransformer model warm; new setting `embedding.keepalive_interval_minutes` (default 15, 0 = disabled, no-op for external embedding providers)
- test(cache): cover empty-cache semantic skip and keep-alive loop (local/external/disabled)
- chore(release): bump version to 1.47.2

### 1.47.1 (PATCH) -- Filler threshold slider allows 0 ms

(commit 87159aa)

- fix(dashboard): filler threshold range slider minimum 500 -> 0 ms in personality settings; 0 = send filler as soon as it is generated (filler generation itself already starts at dispatch time since 1.46.0)
- fix(dashboard): correct stale hint text and JS fallback default (2000 -> 1000 ms, matching the backend seed default)
- chore(release): bump version to 1.47.1

### 1.47.0 (MINOR) -- Dashboard redesign: warm amber theme

(FRONTEND_REDESIGN work; commit fd64004)

- feat(dashboard): full reskin to warm amber-on-near-black theme (accent #e2a84b); token values swapped in `tokens.css`, all CSS var names kept so `chartColors()` keeps working
- feat(dashboard): self-hosted Inter (UI) + JetBrains Mono (code) fonts replace DM Sans/Outfit
- feat(dashboard): top bar removed; page title/subtitle/actions move to an in-content page-header pattern; sidebar active link = 3px accent bar
- feat(dashboard): components recolored (buttons, badges, toasts, cards, login, command palette, chat, vis-timeline Gantt); hardcoded JS hex maps (agent/span colors) and Chart.js literals updated in lockstep
- fix(dashboard): range slider thumb 44px -> 18px, add Firefox `::-moz-range-thumb`
- fix(dashboard): remove MCP/Plugins stub categories from settings (managed on their own pages)
- chore(release): bump version to 1.47.0

### 1.46.0 (MINOR) -- Pipeline review: first-frame latency, semantic routing cache, hot-path fixes

(PIPELINE_REVIEW work, Phases 1-5 + user corrections; commits 8118586, 43457fe)

- perf: first-frame latency -- streaming mediation default on, token relay when mediation inactive, `GeneralAgent.handle_task_stream` (incl. MCP tool-loop streaming via `complete_with_tools_stream`), `first_frame_ms` + done-frame timings
- perf: filler starts at t=0 with cancellation; WS-lock in HA bridge narrowed (parallel satellite turns); fire-and-forget analytics on hot paths
- perf: resolver lazy listing + shared per-turn visibility snapshot; memoized secrets/agent-config/provider params (invalidate-on-write); action-cache invalidation sidecar index (cache.db `user_version` 2)
- feat: semantic routing-cache tier (sqlite-vec, cache.db `user_version` 2 / vec sidecar), fail-closed validated; settings `cache.routing.semantic_enabled` (default true) + `cache.routing.semantic_threshold` (0.92)
- fix: non-streaming LLM metric renamed `ttft_ms`/`tps` -> `latency_ms` -- RELEASE NOTE: dashboard/analytics consumers must switch to `latency_ms`; `ttft_ms`/`tps` are now streaming-only
- fix: `filler.py` `_config` AttributeError; dead `entity_matching.oversample_factor` removed -- RELEASE NOTE: setting removed, default behavior unchanged
- behavior: personality applies to all responses again (mediation gate personality-or-reminder, streaming); not-found clarification LLM-generated with deterministic de/en fallback; `mediation.max_tokens` stays 2048; done frame omits `mediated_speech` when tokens were relayed
- chore(release): bump version to 1.46.0

### 1.45.0 (MINOR) -- Container health and readiness probes

- feat(container): add `GET /healthz` liveness endpoint and `GET /readyz` readiness endpoint
- feat(container): allow `/healthz` and `/readyz` to bypass setup redirect and authentication
- feat(container): switch Docker and Docker Compose healthchecks from `/api/health` to `/healthz`
- test(container): add `TestProbeEndpoints` coverage for liveness, readiness, and 503 cases
- chore(release): bump version to 1.45.0

### 1.44.2 (PATCH) -- Orchestrator language constraint cleanup

- fix(prompts): remove hardcoded German example from orchestrator language constraint; keep NEVER-translate rule language-agnostic and example-free

### 1.44.1 (PATCH) -- Entity resolution latency hotfix

- fix(prompts): harden orchestrator prompt so entity/room/device names in `@entities` and condensed task are NEVER translated; preserve the user's language verbatim
- fix(entity): cache query embeddings in `EmbeddingEngine` so repeated matcher calls for the same text (pre-LLM resolve, candidate injection, post-LLM entity match) reuse the same embedding vector
- test(cache): add unit tests for embedding cache hit, eviction, TTL, and provider/model isolation

### 1.44.0 (MINOR) -- Query Top-3 Entity Matcher Candidate Injection

- feat(entity): serialize top-N entity matcher candidates into `resolution.metadata["candidate_entities"]` in hybrid matcher path
- feat(agents): inject candidate entity list into ActionableAgent system prompt for read-only `query_*` / `list_*` actions
- feat(agents): accept direct `entity_id` in query actions across light, climate, cover, security, vacuum, media, music, scene, and automation executors
- feat(prompts): update domain prompts to allow `entity_id` output for read-only queries while keeping `entity` required for state-changing actions
- test(agents): add resolver metadata, direct entity_id parsing, candidate injection, and per-domain query executor tests

### 1.43.0 (MINOR) -- System-wide prompt review and deferred hardening

- feat(prompts): merge path now detects `[FOLLOWUP]` tag and feeds `voice_followup` flag (MEDIUM-10)
- feat(prompts): centralize `[FOLLOWUP]` parsing in `_strip_followup_tag` helper, removing duplicated inline parsing
- fix(prompts): remove parser-breaking numbered `[SEQ]` example from orchestrator prompt (HIGH-6)
- fix(prompts): remove unrendered `{language}` placeholder from climate/cover prompts (HIGH-3)
- fix(prompts): remove unsupported conditional examples from non-light agents; fix light condition example (HIGH-4/5)
- fix(prompts): add `entity` field to action examples missing it (MEDIUM-4)
- fix(prompts): standardize output-format wording across domain agents (MEDIUM-5)
- fix(prompts): rewrite lists.txt German examples to English per Directive 13 (HIGH-7)
- fix(prompts): add TTS-safety and injection-resistance clauses to merge/mediate/rewrite/filler/entity_not_found/calendar_reminder/wake_briefing (MEDIUM-1/2)
- fix(prompts): fix timer.txt contradictions: duplicate few-shot, resume capability, "Negative examples" header, non-ISO date (HIGH-10/MEDIUM-15)
- fix(agents): make ActionableAgent injected output-rules block agent-family-aware; reconcile plain-text fallback for calendar/lists (HIGH-8/MEDIUM-5/MEDIUM-12)
- fix(agents): gate condition instructions on light-only support (HIGH-4)
- fix(agents): standardize `{language}` substitution to human-readable names via `language_code_to_name` helper (MEDIUM-3)
- fix(agents): wrap user-derived content in entity_not_found and calendar_reminder with input delimiters (MEDIUM-2)
- fix(agents): render send.py prompt with single-pass `_render_prompt_template` instead of order-dependent `.replace()` chain (LOW-18)
- fix(agents): preserve deterministic disambiguation speech by gating LLM not-found overwrite on `*_ambiguous` resolution_path (LOW-15)
- fix(agents): load wake_briefing.txt as canonical default composer prompt; delete dead followup_detection.txt (HIGH-1/2)
- refactor(prompts): rename `SECURITY:` guardrail heading to `SAFETY:` in 14 prompts to avoid domain collision (LOW-14)
- tests: add/extend tests for merge followup detection, send injection resistance, and ambiguous resolution preservation

### 1.42.3 (PATCH) -- Trace visibility for cached turns

- fix(traces): action-cache replay hit now reaches `create_trace_summary` (was passing 10 positional args to a 9-positional `_create_trace` signature; the resulting `TypeError` was swallowed by a bare `except`, so no `trace_summary` row was written and cached turns were invisible in the trace list / 404 in detail)
- fix(traces): annotate the action-replay fire-and-forget `except` with an explicit warning message
- feat(traces): add `cache_hit_type` column to `trace_summary` (migration v39) populated from the existing `cache_lookup` span metadata; surfaced in the traces list (`SELECT *`), CSV export, and detail endpoint so cache-hit turns are badgeable in the list view
- chore(deps): bump fastapi 0.138.1 -> 0.139.0, mcp 1.27.2 -> 1.28.1, python-multipart 0.0.31 -> 0.0.32, Pillow >= 12.3.0

### 1.42.2 (PATCH) -- Dependency updates

- chore(deps): bump fastapi from 0.135.3 to 0.138.1 in /container (10f06a2)
- chore(deps): bump cryptography from 48.0.1 to 49.0.0 in /container (e26fb15)
- chore(deps): bump sentence-transformers from 5.5.1 to 5.6.0 in /container (ed11d78)
- chore(deps-dev): update pytest requirement from >=9.0.3 to >=9.1.1 in /container (55e3dd5)
- chore(deps-dev): bump ruff from 0.15.15 to 0.15.20 in /container (da279e0)

### 1.42.1 (PATCH) -- Security dependency updates

- chore(deps): bump cryptography 48.0.0 -> 48.0.1 (GHSA-537c-gmf6-5ccf)
- chore(deps): bump python-multipart 0.0.29 -> 0.0.31 (CVE-2026-53539, CVE-2026-53540)
- chore(deps): bump pydantic-settings 2.14.1 -> 2.14.2 (GHSA-4xgf-cpjx-pc3j)
- chore(ci): add CVE-2026-45829 to pip-audit ignore list (chromadb 1.5.9, no upstream fix yet)

### 1.42.0 (MINOR) -- Architectural audit: visibility, security, bridge reliability, and quality

- fix(visibility): enforce per-agent visibility in light_executor, lists_executor, and action_executor condition resolution
- fix(visibility): apply visibility filtering before hybrid scoring in EntityMatcher
- fix(cache): recheck visibility of all cached entity IDs on action-cache replay
- fix(cache): add validity check on routing-cache hits for agent registration and entity visibility
- fix(security): harden WebSocket client-IP extraction against spoofed X-Forwarded-For
- fix(security): make WebSocket per-IP connection counter thread-safe and self-healing
- fix(security): return 401 instead of 500 when API-key retrieval fails
- fix(async): re-raise CancelledError explicitly and narrow broad except Exception blocks
- fix(async): stop suppressing Exception alongside CancelledError in cleanup paths
- fix(sse): fix racy queue drop in SSE publisher
- feat(bridge): log WebSocket origin rejections with descriptive close reasons
- feat(bridge): make integration WebSocket receive timeout configurable
- feat(bridge): debounce integration reconnect scheduling
- fix(setup): prevent setup wizard completion when runtime init fails
- fix(prompts): render prompt templates safely when values contain braces
- fix(config): unify HA config entry source of truth for URL and API key
- refactor(quality): centralize duplicated agent-id constants
- refactor(quality): remove dead module-level _get_personality_cached helper
- refactor(quality): extract shared home-context population helper
- refactor(cache): remove dead resolve_entity parameter from action-cache replay
- test: add WebSocket origin/connection-limit tests and sanitizer parity test
- docs: update project-definition, VERSION, and TODO to reflect current state

### 1.41.2 (PATCH) -- Dependency updates

- chore(deps): bump actions/checkout from 6 to 7 (#52)
- chore(deps): update aiohttp requirement from >=3.13.3 to >=3.14.1 in /container (#51)
- chore(deps): bump uvicorn from 0.48.0 to 0.49.0 in /container (#50)
- chore(deps-dev): update pip-audit requirement from >=2.10.0 to >=2.10.1 in /container (#49)
- chore(deps-dev): update tzdata requirement from >=2024.1 to >=2026.2 in /container (#48)
- chore(deps-dev): bump bandit from 1.7.9 to 1.9.4 in /container (#47)

### 1.41.1 (PATCH) -- Dependency updates and test infrastructure expansion

- chore(deps-dev): update pytest-asyncio requirement to >=1.4.0 (#46)
- chore(deps): bump pydantic from 2.12.5 to 2.13.4 (#45)
- chore(deps): bump mcp from 1.27.1 to 1.27.2 (#43)
- chore(deps-dev): update pytest-timeout requirement to >=2.4.0 (#44)
- chore(deps): update ddgs requirement to >=9.14.4,<10.0.0 (#42)
- test: add 133 tests and improve test infrastructure across calendar executor, timer executor, admin routes, analytics API, cache API, HA client helpers, MCP client, and more

### 1.41.0 (MINOR) -- TTFT and TPS tracking for LLM provider calls

- feat(llm): instrument `complete()`, `complete_stream()`, and `complete_with_tools()` with `time.perf_counter()` to measure TTFT (time-to-first-token) and TPS (tokens-per-second)
- feat(analytics): extend `track_token_usage()` to accept `ttft_ms` and `tps` parameters
- feat(analytics): whitelist `ttft_ms` and `tps` in tracer `_SAFE_METADATA_KEYS`
- feat(analytics): aggregate TTFT/TPS averages in `/api/admin/analytics/tokens` endpoint
- feat(traces): add `llm_provider_call` to Agent Executions table in trace detail API
- feat(dashboard): add TTFT and TPS columns to Agent Executions table in trace detail UI
- fix(dashboard): use unique Alpine.js keys (`execIdx`) when multiple `llm_provider_call` spans exist for the same agent
- test(llm): add tests for non-streaming and streaming span metadata with TTFT/TPS

### 1.40.5 (PATCH) -- Prevent duplicate TTS when mediation tokens are streamed

- fix(orchestrator): when `mediation_streaming_enabled=True`, the final `done` chunk no longer includes `mediated_speech` if mediated tokens were already streamed to the client. This prevents the HA integration from announcing the same text twice — once via the streamed tokens and once via the `mediated_speech` fallback in the `done` frame.

### 1.40.4 (PATCH) -- Tool-call sanitization and trace UI fix

- feat(llm): add `_sanitize_tool_name()` helper in `client.py` to repair malformed tool call names from LLMs that hallucinate special tokens (e.g. `web_search<|channel|>commentary` → `web_search`). Uses exact match, prefix extraction, and fuzzy matching.
- feat(llm): `complete_with_tools()` now validates every tool call name before it enters conversation history. Invalid names are sanitized or replaced with a fallback, and a clear error message is returned to the LLM so it can retry.
- feat(llm): handle "all tool calls invalid" edge case gracefully — appends a synthetic assistant message and continues the conversation instead of crashing.
- test(llm): add 6 unit tests for `_sanitize_tool_name` and 5 integration tests for `complete_with_tools` sanitization behavior.
- fix(traces): serialize tool call arguments as JSON string in trace detail API to prevent `[object Object]` display in the dashboard UI.

### 1.40.3 (PATCH) -- Fix routing cache storage for actions without entity_id, semantic threshold coercion

- fix(cache): `store_after_dispatch` no longer returns early for successful non-readonly actions without `entity_id` (timers, reminders, alarms). These now fall through to routing cache storage instead of producing no cache entry at all.
- fix(cache): `load_config()` in `RoutingCache` and `ActionCache` now interprets `semantic_threshold` as a float value instead of coercing it through `_coerce_bool`. `_exact_match_only` is derived from `threshold >= 1.0`.
- test(cache): add 2 tests for routing cache storage with missing entity_id/action_name. Add 6 tests for `load_config` with float/bool threshold values. Update 3 existing assertions for corrected float threshold behavior.

### 1.40.2 (PATCH) -- Complete trace entities display and double TTS fix

- fix(orchestrator): preserve `verbatim_terms` through streaming single-agent finalization. Previously `_handle_task_stream_impl` reconstructed `classifications` with hardcoded `[]`, dropping extracted entities from the trace. (1897, 1919, 1437)
- fix(orchestrator): record `verbatim_terms` in classify span metadata for single-agent routes. Previously only multi-agent routes with `extended_metadata=True` captured it. (964)
- fix(integration): prevent double TTS when streaming tokens already announced all complete sentences. The v1.40.1 guard only protected non-empty buffers; empty buffers still caused `mediated_speech` (full text) to be re-announced. Added `announced_any` flag to `_sentence_stream_task` and `_post_filler_push_task`. (conversation.py)

### 1.40.1 (PATCH) -- Trace entities display and double TTS fix

- feat(traces): Persist `verbatim_terms` in `trace_summary` table with DB migration v38. Display extracted entities as badges in the Routing Decision card on the trace detail page.
- fix(integration): Prevent double TTS announcement when `mediated_speech` arrives in the `done` frame while streaming tokens have already been announced. `mediated_speech` now only populates the buffer when it is empty.

### 1.40.0 (MINOR) -- Orchestrator-driven entity extraction

- feat(orchestrator): Classification LLM now extracts entity names and outputs them on `@entities:` lines after each classification line. This gives agents clean, deterministic entity names for exact-match resolution instead of relying on hardcoded regex heuristics.
- feat(classification): Extend classification tuple from 3 to 4 elements `(agent_id, condensed_task, confidence, entities_list)`. Parser handles `@entities:` lines, orphan lines, and dedup merging.
- feat(dispatch): Thread `verbatim_terms` through the entire orchestrator pipeline (`PipelinePreludeResult`, `DefaultDispatchStrategy`, `dispatch_manager`, `AgentTask`).
- feat(agent): `ActionableAgent._resolve_relevant_entities()` now consumes `task.verbatim_terms` for deterministic resolution. Falls back to `task.description` when `verbatim_terms` is empty.
- refactor(agent): Remove `_extract_entity_mentions()` and all associated regex constants (`_DOUBLE_QUOTED_RE`, `_SINGLE_QUOTED_RE`, `_DELIMITER_RE`, `_STRIP_PREFIX_RE`). Entity extraction is now fully LLM-driven.
- test(orchestrator): Add 3 new parser tests covering `@entities` extraction, multi-entity terms, and orphan handling.
- test(actionable): Remove `TestExtractEntityMentions` class. Update `TestResolveRelevantEntities` for `verbatim_terms` with fallback test.
- fix(tests): Update 4 test files for new 4-tuple classification shape.

### 1.39.2 (PATCH) -- Complete personality cache fix

- fix(orchestrator): remove eager `_personality_cache_ts = 0.0` initialization in `__init__`. The previous fix (1.39.1) changed `getattr` default to `None`, but `__init__` was still setting the attribute to `0.0`, so the cache was still treated as valid on fresh systems.

### 1.39.1 (PATCH) -- Personality cache fix

- fix(orchestrator): `_get_personality_cached` no longer treats uninitialized `0.0` cache timestamp as a valid hit. On fresh containers or CI runners where `time.monotonic() < 300`, this bug caused personality to be read as empty, breaking mediation entirely.

### 1.39.0 (MINOR) -- Mediation streaming for earlier TTS startup

- feat(streaming): add `complete_stream()` to LLM client for token-by-token streaming via litellm
- feat(agents): add `_call_llm_stream()` to BaseAgent for agent-configured streaming
- feat(orchestrator): add `_mediate_response_stream()` for streaming mediated tokens to client
- feat(settings): add `orchestrator.mediation_streaming_enabled` default setting (default false)
- feat(dashboard): add UI toggle for mediation streaming in settings page
- feat(integration): add sentence buffering and `_spawn_sentence_stream` for streamed TTS announce
- fix(orchestrator): `_mediate_response_stream` no longer drops `reminder_text` when personality is empty
- fix(integration): remove dead unreachable `else` branch in `_process_via_ws`
- test: add `test_llm_client_stream.py` covering `complete_stream` behavior
- test: add 3 orchestrator tests covering `mediation_streaming_enabled=True` paths

### 1.38.0 (MINOR) -- Orchestrator pipeline fixes and test coverage

- fix(dispatch): RuntimeError fallback now returns general error speech instead of timeout speech.
- fix(config): timeout value "0" is no longer silently overridden to 5s.
- fix(registry): agent card cache invalidated on custom agent reload.
- fix(registry): per-agent timeout cache now has 60s TTL.
- feat(registry): O(1) agent card lookup via `_agent_cards_by_id` dict.
- fix(registry): expanded `get_known_agents()` fallback to include all domain agents.
- fix(registry): unified `BUILT_IN_AGENT_IDS` single source of truth.
- fix(notification): consolidated `notification_dispatcher.py` into `background_actions.py` shim.
- fix(streaming): cancel underlying stream generator on reader task cancellation.
- fix(orchestrator): eliminated in-place mutation of `early_exit` dict.
- fix(orchestrator): instance-level personality cache instead of module globals.
- fix(orchestrator): `StreamingContext.collected_speech` uses `default_factory=list`.
- fix(classification): do not cache repaired classifications.
- fix(classification): regex word boundaries prevent agent ID over-matching.
- fix(transport): preserve original exception traceback in `InProcessTransport`.
- feat(custom-agent): per-custom-agent `timeout_sec` configuration in DB and API.
- fix(dispatch): warn with agent ID on unknown result types in `normalize_agent_result`.
- fix(dispatch): pass `SettingsRepository` instance instead of class reference.
- fix(orchestrator): correct `cache_stored_response` span metadata.
- fix(cache): removed redundant `cacheable` check in `store_after_dispatch`.
- fix(docker): cap setuptools to `<82` to resolve torch dependency conflict.
- test: added comprehensive test coverage for orchestrator, dispatch, registry, and scenarios.

### 1.37.5 (PATCH) -- Cerebras provider support

- feat(llm): add Cerebras provider mapping (cerebras_api_key).

### 1.37.4 (PATCH) -- LiteLLM env var, Timeout retry

- fix(llm): use LITELLM_LOG env var instead of deprecated set_verbose.
- fix(llm): add single retry on litellm.exceptions.Timeout with 2s backoff for intermittent Groq connection refusals.

### 1.37.3 (PATCH) -- LiteLLM debug logging, rate limit increase, dependency fix

- chore(litellm): enable verbose logging for Groq timeout debugging.
- chore(rate-limit): increase admin API rate limit from 60 to 300 req/min for log retrieval.
- fix(deps): revert litellm minimum to >=1.83.7 (1.83.11 does not exist on PyPI).

### 1.37.2 (PATCH) -- Improved LLM error logging, restructured orchestrator prompt

- fix(llm): capture APIError status_code and message in LiteLLM error logging for faster provider debugging.
- refactor(prompt): restructured orchestrator prompt with clear section hierarchy, expanded routing rules, 11 format examples, and safety rules.

### 1.37.1 (PATCH) -- Restore classification prompt examples, improve logging

- fix(classify): restore 5 minimal English-only format examples to orchestrator prompt. Examples removed in v1.36.2 caused parse failures on complex German inputs ("schalte das licht im keller ein" → general-agent fallback).
- chore(logging): change classification LLM response log from debug to info for production visibility.

### 1.37.0 (MINOR) -- SQLite cache backend, dispatch delay logging

- feat(cache): replace ChromaDB with SQLite for routing and action caches. New `SqliteCacheStore` using Python's `sqlite3` with WAL mode. Eliminates ChromaDB embedding overhead, `_lru_index` dict, `heapq`, and cold-start page scan. LRU eviction via `DELETE ... ORDER BY last_accessed LIMIT N`. EntityIndex stays on ChromaDB.
- feat(observability): add `perf_counter()` checkpoints with `logger.info()` in dispatch pipeline (actionable.py, dispatch_manager.py, orchestrator.py streaming path) to measure per-phase latency.

### 1.36.4 (PATCH) -- Cache write performance, follow-up cleanup

- perf(cache): skip ChromaDB embedding generation for exact-match-only caches. Pass zero embedding vector to `VectorStore.upsert()` instead of triggering `SentenceTransformer.encode()` (~500ms). Affects both routing and action cache writes.
- refactor(mediator): remove hardcoded organic follow-up suffix ("Darf es noch etwas sein?") and redundant `_detect_followup_needed_llm` LLM call. Mediation now handles follow-up question generation in a single LLM call via `[FOLLOWUP]` marker + `{organic_followup_hint}` prompt hint. Probability settings (`orchestrator.organic_followup_enabled` / `orchestrator.organic_followup_probability`) still respected.

### 1.36.3 (PATCH) -- Pipeline performance instrumentation

- feat(observability): add sub-span timing to classification pipeline. 6 new sub-spans (`classify.agents`, `classify.cache_lookup`, `classify.prompt_and_descriptions`, `classify.conversation_turns`, `classify.parse_and_sanitize`, `classify.cache_store`) with ms timing logs break down the ~2500ms classify overhead beyond the LLM call.
- feat(observability): add `perf_counter()` checkpoints to HA action executor (`_do_execute`) covering dynamic imports, executor prep, and service calls with aggregate timing log.

### 1.36.2 (PATCH) -- Action cache streaming fix, orchestrator prompt restructure, span timeline repair

- fix(cache): serialize Pydantic models in streaming action cache store. Streaming dispatch path now calls `model_dump()` on `ActionExecuted` instances before the `isinstance(dict)` guard, fixing silently skipped cache writes. (a81b2bd)
- fix(orchestrator): restructure classification prompt with clean section hierarchy. Removed redundant Examples section, grammar-stripping rules (entity resolver territory), and German-input examples violating Prime Directive #13. Added dedicated Condensed Task Rules section. Prompt reduced from 141 to 81 lines. (ae9ce00)
- fix(dashboard): repair span timeline Gantt chart rendering. Fixed `this.dashAgentClass` → `window.dashAgentClass` (Alpine.js scope TypeError) and `span.span_id` → `span.metadata?.span_id` (span_id stored in metadata JSON, not top-level column). (e24d1c0)

### 1.36.1 (PATCH) -- Fix mediation test failures caused by personality cache TTL

- fix(mediation): expire personality cache TS in test fixtures instead of changing cache logic. (e949d6d)
- chore(ci): use python3 in pre-commit config (python3.12 not on PATH). (6091dbc)

### 1.36.0 (MINOR) -- Cache miss tracking, error metrics, expanded trace detail, UI polish

- feat(analytics): add cache miss tracking in cache_orchestrator and cache_manager (routing, action, and both-miss tiers with enabled checks preventing tracking when cache is disabled).
- feat(analytics): add `track_error()` collector and `/api/admin/analytics/errors` endpoint returning per-agent and per-error-type counts.
- feat(analytics): add `/api/admin/analytics/cache/tiers` endpoint returning routing/action/miss time-series breakdown.
- feat(analytics): add global latency percentiles (p50/p95/p99) to analytics overview response.
- feat(dashboard): add error rate chart and cache tier breakdown (stacked bar) to analytics page.
- feat(dashboard): add latency percentile display (p50/p95/p99) to overview page with graceful fallback.
- feat(dashboard): add FOLLOW-UP badge on overview recent traces and voice_followup field to extended overview response.
- feat(dashboard): add task queue health component (pending_count, max_workers) to system health page.
- feat(traces): add voice_followup to trace detail API response (was stored but not returned).
- feat(traces): add created_at to span detail response and gantt chart tooltip.
- feat(traces): expand span detail panel with 19 new metadata keys (device, area, domain, entity, language, model, tool, error, delivery type, etc.).
- feat(traces): make conversation_id clickable in trace detail linking to filtered traces list.
- feat(traces): add Source, Confidence, Device columns to traces list page.
- feat(traces): add view links from overview recent traces to trace detail pages.
- feat(traces): expand CSV export from 10 to 15 columns (Agents, Device, Area, Voice Followup, Conversation Turns).
- feat(dashboard): vendor Google Fonts locally (DM Sans, JetBrains Mono, Outfit as woff2) replacing Google CDN import.
- feat(dashboard): modularize components.js into utils.js + api.js + components.js (Alpine component factories only).
- fix(css): define missing --bg-abyss CSS token in tokens.css.
- fix(css): consolidate duplicate responsive grid overrides from components.css into layout.css.
- fix(css): replace 8 inline cursor:pointer styles with .cursor-pointer utility class.
- fix(css): remove gantt container inline style, move to trace_detail.css class.
- fix(docs): remove non-existent utilities.css reference from style guide.

### 1.35.2 (PATCH) -- Dependency updates, DuckDuckGo package migration

- chore(deps): bump uvicorn from 0.47.0 to 0.48.0 -- SSL cipher defaults and proxy header fix. (042e830)
- chore(deps): bump sentence-transformers from 5.4.0 to 5.5.1 -- EmbedDistillLoss, ADRMSELoss, processing_kwargs override. (f050c14)
- chore(deps): update python-dotenv minimum pin from >=1.0.0 to >=1.2.2 -- Python 3.14 support. (51faeb0)
- chore(deps): migrate duckduckgo-search to ddgs package -- renamed in v8.1.0, PyPI starts at v9.0.0. Update import paths, requirements pin, and test importorskip. (d88c3f7, b41ff16)
- chore(deps-dev): bump ruff from 0.15.14 to 0.15.15. (b710343)

### 1.35.1 (PATCH) -- Dashboard JS consolidation, A2A cleanup, runtime bootstrap decomposition

- refactor(dashboard): consolidate JS utilities into shared `components.js` -- move `formatTimestamp`, `formatTimeAgo`, `agentClass`, `parseJsonSafe`, `chartOptions`, `getStatusClass`/`getBadgeClass` out of template inline scripts. Add `dashboardApi.safeJson()` eliminating ~200 lines of repetitive try/catch boilerplate. (20bbe8b)
- fix(dashboard): `dashLiveStream._fallback()` now fetches real data instead of calling `onMessage(undefined)`. Command palette results now render correctly (add missing `x-for`). (20bbe8b)
- fix(dashboard): merge duplicate `tokens.css`/`base.css` `:root` blocks, add missing `--text-silver` CSS variable. (20bbe8b)
- perf(dashboard): conditionally load Chart.js and vis-timeline only on pages that use them (~600KB saved on most pages). Add JSON diffing to polling pages to avoid unnecessary Alpine re-renders. (20bbe8b)
- fix(dashboard): add visible error states to 9 pages that previously only console.error'd. Replace `alert()` with `toast()` in cache page. (20bbe8b)
- refactor(dashboard): remove duplicate `alpine.min.js`, dead `dashSettingsSearch`, simplify Alpine.js fallback. Add `aria-hidden` to decorative SVG icons. (20bbe8b)
- refactor: A2A cleanup -- extract `Repository` protocol, split repositories from 2190-line module into 20 domain-specific modules. Simplify `InProcessTransport`. Remove `orchestrator_gateway.py`. (05e3ab4)
- refactor: decompose 959-line `runtime_setup.py` into 10 bootstrap modules (`_agents.py`, `_cache.py`, `_entity.py`, `_ha_client.py`, `_llm.py`, `_mcp.py`, `_monitors.py`, `_entity_matcher.py`). (05e3ab4)
- fix(runtime): guard HA action MCP settings read against missing DB table during startup. (ff54177)

### 1.35.0 (MINOR) -- Orchestrator refactoring, config-driven agents, MCP HA server

- feat(mcp): add built-in HA action MCP server with `ha_call_service`, `ha_get_states`, `ha_get_services` tools assigned to general-agent. Server runs as stdio subprocess with independent HA REST API access via `HA_URL`/`HA_TOKEN` env vars. (261bde4)
- feat(agents): add `@agent` decorator for declarative agent registration. Replaces ~480-line `DOMAIN_AGENTS` dict and `create_domain_agent()` factory with co-located metadata on agent classes. `install_all_agents()` bootstrap replaces scattered `registry.register()` calls. Plugin agents auto-discover via decorator. (c68467b)
- refactor(agents): replace 9 boilerplate domain-agent class files with config-driven `_ConfigurableDomainAgent` factory stored in `actionable.py`. (7dd875d)
- refactor(agents): decompose 2966-line `OrchestratorAgent` into `ClassificationEngine`, `CacheOrchestrator`, `DispatchManager`, `ConversationManager` (each <500 lines). (272b6e6)
- refactor(agents): add `PipelineDirector` standalone class replacing `TaskPipeline` mixin — eliminates all 17 `# type: ignore[attr-defined]` duck-typing annotations via 15-parameter constructor injection. (272b6e6)
- refactor(agents): add pipeline strategy pattern with 4 pluggable ABCs (`CacheReplayStrategy`, `ClassificationStrategy`, `DispatchStrategy`, `FinalizationStrategy`) and default implementations. Plugins can swap strategies via `PluginContext.set_pipeline_strategy()`. (272b6e6)
- refactor(agents): unify streaming and non-streaming dispatch paths via shared `_run_pipeline_prelude` method, eliminating 67 lines of structural duplication. (272b6e6)
- refactor(a2a): simplify `InProcessTransport` — remove JSON-RPC wrapping for in-process calls. `send()` returns `TaskResult` directly, `stream()` yields dict chunks, errors raise exceptions. Net -80 lines. (7f2db65)
- fix(security): `COOKIE_SECURE` default `true` in production `docker-compose.yml`. (7dd875d)
- fix(cache): rename `_semantic_threshold` to `_exact_match_only` — logic uses SHA-256 hash exact-match, not embedding similarity. (7dd875d)
- fix(core): remove duplicate `_periodic_entity_sync` from `main.py`, consolidate settings defaults into `schema.py`. (7dd875d)
- fix(security): plugin lifecycle isolation (per-plugin try/except), body size limits (1MB forms, 10MB admin), CSRF token bound to session. (7dd875d)
- fix(mcp): SSE URL validation blocking private/reserved IP ranges for MCP transport. (7dd875d)
- fix(db): add missing `conversation_id` index on `trace_summary` table. (7dd875d)
- fix(integration): narrow `except Exception` in filler push handler, add missing `"already_configured"` error string. (7dd875d)
- test(executors): add 45 unit tests for climate, cover, vacuum, scene, security executors and `resolve_and_validate_entity` base class. (87f822d)
- test(agents): add 12 unit tests for `ActionableAgent.handle_task` covering all execution paths, LLM error scenarios, and edge cases. (0f5a497)
- test(integration): expand HA integration test coverage from 2 to 44 tests. (7dd875d)

### 1.34.1 (PATCH) -- Deterministic state-check in executors, remove state-aware prompt logic

- fix(agents): remove state-aware skipping instructions and examples from light-agent prompt and ActionableAgent injected output rules.
- fix(executors): add `_state_matches` helper and `_REDUNDANT_IF_STATE` map to `executor_state_check.py`. All domain executors now check current entity state before calling HA. If already in the desired state, the service call is skipped and an "already X" message is returned.
- fix(orchestrator): skip results are treated as successful action executions for cache storage, no orchestrator changes needed.
- test(executors): add skip tests for light, climate, cover, media, security, and vacuum executors. Add edge-case test for get_state failure during skip check.

### 1.34.0 (MINOR) -- Persistent cache validator run history

- feat(cache): persist cache validator run history to SQLite `cache_validator_runs` table instead of in-memory deque
- feat(cache): validator history now survives container restart
- feat(cache): `get_history()` returns runs sorted newest-first (`ORDER BY started_at DESC`)
- feat(db): add migration v35 for `cache_validator_runs` table and index
- feat(db): add `CacheValidatorRepository` for CRUD operations on validator runs

### 1.33.3 (PATCH) -- Redesign state-injection prompt format

- fix(agents): replace prominent markdown state block with compact single-line format (`Context: Entity (id): state`). The multi-line `--- Relevant Entity States ---` block distracted the LLM into describing states instead of outputting JSON actions.
- fix(agents): move entity state injection to AFTER output rules in the prompt. The LLM now sees "ALWAYS output JSON" before the context, ensuring the rules take priority.
- fix(prompts): add concrete state-context examples to light-agent prompt showing correct JSON output when device is off (turn_on) vs already on (query_light_state).

### 1.33.2 (PATCH) -- Fix agent JSON output and add irrigation example

- fix(agents): simplify State-Aware instruction block in ActionableAgent. The previous complex instructions caused the LLM to output plain text instead of JSON when entity states were injected. New rules explicitly demand JSON output and clarify that injected states are context only.
- fix(prompts): add "Turn off the garden irrigation" example to light-agent prompt, showing correct turn_off action when device is on.

### 1.33.1 (PATCH) -- Fix state-aware prompt precision and add LLM-based follow-up detection

- fix(agents): tighten state-aware decision instructions in ActionableAgent prompt. Previously, vague wording caused agents to report state instead of executing requested actions (e.g., "Bewässerung ausschalten" -> query_light_state instead of turn_off).
- feat(orchestrator): hybrid LLM-based voice follow-up detection. When the final response contains a question requiring user input, voice follow-up is now triggered regardless of whether the agent performed an action or a query.
- feat(orchestrator): mediation-based follow-up detection (free when personality is active). The mediator appends `[FOLLOWUP]` tag when the rephrased response asks a question.
- feat(orchestrator): fallback LLM detection when mediation is inactive. A lightweight yes/no LLM call (4 tokens, temperature 0) decides if follow-up is needed.
- test(orchestrator): 9 new tests for follow-up detection (mediation tag extraction, LLM fallback, merge logic, no false positives).

### 1.33.0 (MINOR) -- Context-based task support

- feat(agents): selective entity-state injection into ActionableAgent prompts. Agents now see current states of relevant entities (target + condition) before the LLM call, enabling state-aware decision making.
- feat(agents): generic state-aware instruction block for all actionable agents. Agents skip redundant actions when the target device is already in the desired state.
- feat(agents): conditional action support. `ActionCondition` schema with `entity`, `state`, `attribute`, `operator` (eq/neq). Executor evaluates conditions deterministically before service calls.
- feat(orchestrator): implicit command recognition in classification prompt. State descriptions ("it's too dark") are now mapped to implied actions.
- feat(orchestrator): conditional command preservation. "if X, then Y" structures are preserved in the condensed task and passed to agents.
- feat(prompts): state-aware and conditional examples added to all agent prompts (light, climate, security, cover, vacuum, media, scene).
- feat(cache): conditional actions are marked `cacheable=False` and never enter the action cache, ensuring correctness over stale replays.
- feat(cache): cache validator documentation updated -- conditional actions are invisible to validation by design.
- test(agents): 47 unit tests for selective entity injection, state context building, and graceful degradation.
- test(executor): 12 unit tests for ActionCondition validation and `_evaluate_condition` behavior.
- test(executor): 3 integration tests for conditional action execution (passing, failing, regression).
- test(cache): 3 tests verifying conditional actions bypass action-cache storage and replay.

### 1.32.3 (PATCH) -- Debug cache validator LLM path

- fix(cache): add INFO-level logging to `_validate_entry` to debug why LLM validation is skipped

### 1.32.2 (PATCH) -- Fix TTS response delivery and add file-based logging

- fix(orchestrator): set `sanitized` flag in all REST and streaming response paths to prevent double markdown stripping by HA integration
- fix(orchestrator): remove duplicate voice followup mechanism (`_schedule_ha_voice_followup_if_requested`) to eliminate race condition where HA integration and orchestrator both attempted to reopen the microphone
- fix(tests): remove obsolete mock assignments for removed `_schedule_ha_voice_followup_if_requested` method
- feat(logging): add `RotatingFileHandler` writing to `/data/logs/app.log` (50 MB, 5 backups) for persistent container logs
- chore(docker): add `LOG_DIR` environment variable to docker-compose.yml

### 1.32.1 (PATCH) -- Fix cache validator LLM client initialization

- fix(runtime): initialize `app.state.llm_client` with `_LLMClientWrapper` so the cache validator can actually use the configured LLM model for consistency checks

### 1.32.0 (MINOR) -- LLM-first cache validation

- feat(cache): LLM-first validation for action-cache entries. When `cache.validator.model` is configured, the LLM now evaluates consistency across query, action, and response before falling back to deterministic checks.
- feat(cache): LLM validator can return `consistent`, `correct_response` (regenerates response), or `invalidate` (deletes entry).
- fix(orchestrator): preserve room names in condensed task and document verbatim_terms intent

### 1.31.0 (MINOR) -- Cache validator dashboard and skip logic

- feat(cache): add `validated_at` timestamp to ActionCacheEntry; validated entries are skipped on subsequent scans
- feat(cache): add in-memory scan history (last 50 runs) to ActionCacheValidator with `started_at`/`finished_at`
- feat(api): add `GET /api/admin/cache/validate/history` endpoint
- feat(dashboard): add "Cache Validator" tab to cache management page with run button and history table
- feat(dashboard): add "Validated" column to Action cache table
- feat(dashboard): replace plain text model field with agent-style Provider + Model selector in cache validator settings
- feat(ci): add cross-platform `scripts/ci.py` for local quality, security, and docker build/push

### 1.30.0 (MINOR) -- Action cache validator

- feat(cache): add ActionCacheValidator for periodic action-cache validation and stale entry cleanup
- feat(api): add POST /api/admin/cache/validate endpoint for on-demand cache validation scans
- feat(settings): add cache.validator.* settings (enabled, interval_minutes, model, temperature, reasoning_effort, max_tokens)
- feat(runtime): integrate cache validator into runtime setup with periodic background task

### 1.29.1 (PATCH) -- Integration-driven satellite voice follow-up

- fix(container/background_actions): remove container-side `assist_satellite.start_conversation` for satellites; follow-up is now handled by the HA integration
- fix(container/notification_dispatcher): same satellite follow-up removal
- fix(integration): extend `_post_filler_push` to trigger `assist_satellite.start_conversation` after `assist_satellite.announce` completes and satellite returns to idle
- fix(integration): capture `voice_followup` flag from done chunk in filler push background task
- test(notification_dispatcher): update test to assert no service call for satellite targets

### 1.29.0 (MINOR) -- Dynamic weather forecast types

- feat(climate): climate-agent now requests `hourly` or `daily` forecasts based on user query context
- feat(climate): `query_weather_forecast` action accepts `type` parameter (`hourly` or `daily`, defaults to `daily`)
- feat(prompts): update climate-agent prompt to instruct LLM to choose appropriate forecast type
- test(climate): add test verifying `hourly` forecast type is passed to HA service
- test(climate): update existing tests to assert correct default `daily` type

### 1.28.0 (MINOR) -- Automation CRUD operations

- feat(agents): add `create_automation`, `update_automation`, `delete_automation`, and `get_automation_config` actions to automation executor
- feat(agents): update `AutomationAgent` agent card to include CRUD skills
- test(agents): add executor unit tests for automation CRUD actions
- test(agents): add agent integration tests for automation CRUD actions
- test(scenarios): add 4 scenario YAML files for automation CRUD voice commands

### 1.27.3 (PATCH) -- Filler token limit and satellite voice follow-up fixes

- fix(schema): bump filler-agent default max_tokens from 50 to 1024; add migration 34 to update existing DB rows
- fix(filler): add detailed warning logs when filler generation produces empty response (includes model and max_tokens)
- fix(orchestrator): distinguish empty filler speech from true dispatch failures in logs
- fix(llm): enhance empty-after-retry logging to include agent_id, model, max_tokens, and finish_reason
- fix(background_actions): use `assist_satellite.start_conversation` for `assist_satellite.*` entities instead of `assist_pipeline.run` (fixes 400 Bad Request on voice follow-up)
- fix(notification_dispatcher): apply same satellite follow-up fix for timer/alarm notification paths
- test(notification_dispatcher): update satellite follow-up test to assert `assist_satellite.start_conversation` call

### 1.27.2 (PATCH) -- Traces table layout fix

- fix(dashboard): View button no longer pushed out of view at ~1280px viewport on the Request Traces page — applied `table-layout: fixed` with explicit column widths via `.traces-table` CSS class; User Input column now truncates with ellipsis instead of expanding to full text width

### 1.27.1 (PATCH) -- Mobile UI fixes

- fix(dashboard): page title no longer hidden behind hamburger button on all mobile pages (added `padding-left: 4rem` to `.top-bar` at ≤768px)
- fix(dashboard): eliminated horizontal overflow/scrollbar on all mobile pages (`overflow-x: hidden` on `.main-content`)
- fix(dashboard): resolve CSS cascade bug — responsive grid rules in `layout.css` were silently overridden by base definitions in `components.css` (which loads later); responsive overrides now appended at end of `components.css`
- fix(dashboard): stat-grid no longer overflows on 375px/320px viewports (`minmax(0, 1fr)` + `min-width: 0` on `.stat-card`)
- fix(dashboard): settings page grid-2 now correctly collapses to single column on mobile
- fix(dashboard): stat card labels wrap on narrow cards instead of forcing overflow

### 1.27.0 (MINOR) -- Follow-up routing hint

- feat(orchestrator): inject previous-agent hint into classification prompt to improve follow-up routing accuracy. The orchestrator now tells the LLM which agent handled the previous turn, reducing mis-routing of short ambiguous follow-ups to general-agent.

### 1.26.0 (MINOR) -- Cache dashboard detail panel

- feat(dashboard): add expandable detail panel to cache management page showing response text, cached action JSON, entity IDs, and metadata for both routing and action cache tiers

### 1.25.1 (PATCH) -- Sanitize parenthetical meta-commentary before TTS

- fix(sanitize): strip parenthetical meta-commentary from rewrite-agent and mediation paths before TTS output
- fix(prompts): add prompt-level prevention against parenthetical explanations in rewrite.txt and mediate.txt

### 1.25.0 (MINOR) -- Mobile dashboard compatibility

- feat(dashboard): full mobile responsiveness for admin/analytics dashboards
- feat(dashboard): touch-friendly controls with 44px+ touch targets (sidebar toggle, nav links, buttons, toggles, tabs, range sliders)
- feat(dashboard): viewport-aware sidebar with swipe gestures (open from left edge, close by swiping left)
- feat(dashboard): responsive padding reduction on mobile (page-content, top-bar, setup shell, login)
- feat(dashboard): collapsible grids (stat-grid-6, card-grid, stat-grid, stat-grid-3) with safe minmax values
- feat(dashboard): Chart.js legend switches to bottom on screens <=480px
- fix(dashboard): modal `min-width` uses `min(320px, 90vw)` to prevent overflow on small screens
- fix(dashboard): add `overflow-x: auto` back to `.table-container-flush`
- fix(dashboard): replace `100vh` with `100dvh` in chat container for dynamic browser toolbars
- fix(dashboard): wrap trace detail gantt chart in overflow container
- fix(dashboard): add `flex-wrap` to plugin cards, custom agent cards, trace communication rows
- fix(dashboard): reduce table cell max-widths on mobile (max-w-300/400 -> max-w-200)
- fix(dashboard): settings rail becomes horizontal scrollable tab bar on mobile
- fix(dashboard): provider rows and custom provider headers stack vertically on narrow screens
- refactor(dashboard): remove duplicate `utilities.css` and its template references
- chore(css): add Google Fonts `display=swap` parameter
- chore(css): add fluid `clamp()` font sizing for stat card values

### 1.24.2 (PATCH) -- HA REST client fixes and mypy error resolution

- fix(ha): validate response body in `HARestClient.test_connection()` -- now checks for `{"message": "API running."}` instead of only HTTP 200
- fix(ha): correct `get_services()` docstring from "service list" to "service dict"
- fix(ha): send `"true"` instead of `"1"` for boolean query params in `get_history_period()`
- feat(ha): add `no_attributes` parameter to `get_history_period()` (defaults to `True`)
- fix(types): resolve 282 mypy errors across 73 files
- chore(deps): bump chromadb, python-multipart, mypy, respx

### 1.24.0 (MINOR) -- WebSocket fallback for HA service calls

- feat(ha): add `HAWebSocketClient.call_service()` method for executing HA service calls via WebSocket API
- feat(ha): implement transparent WebSocket fallback in `HARestClient.call_service()` when REST API returns HTTP 500 or when `return_response=True` is requested
- fix(climate): resolve weather forecast failures caused by HA 2026.5.2 REST API service call bug by routing `weather.get_forecasts` through WebSocket fallback
- test(ha): add 5 WebSocket `call_service` tests (`TestHAWebSocketCallService`)
- test(ha): add 6 REST fallback tests covering 500 errors, `return_response=True`, WS unavailable, and no-fallback paths
- test(climate): add executor integration test verifying WS response shape handling for weather forecasts

### 1.23.1 (PATCH) -- CI pip-audit fix

- fix(ci): allow pip-audit to pass despite unfixed upstream vulnerabilities in transitive deps (torch, transformers, pyjwt, joblib). The security scan reports continue to be generated and uploaded as artifacts.

### 1.23.0 (MINOR) -- Security hardening, cache performance, and agent architecture refactoring

- fix(ws): reject all origins when allowed_ws_origins is empty
- fix(llm): add explicit timeout to all acompletion calls
- fix(auth): set cookie path to root; fix setup completion race
- fix(mcp): enforce timeout on tool calls
- fix(auth): thread-safe session serializer initialization
- fix(ha_ws): narrow exception handling in websocket connect
- feat(ws): add per-IP connection limit for WebSocket endpoint
- fix(cache): replace full-collection LRU scan with indexed eviction
- fix(db): narrow JSON exception handling in synonym cache
- fix(perf): cap legacy warning keys in base cache
- refactor(executor): deduplicate light resolver into deterministic_resolver
- feat(agents): extract CachedAgentRegistry with TTL-cached lookups
- feat(agents): extract shared TaskPipeline from orchestrator
- feat(db): extract settings repository from god module
- fix(perf): use set for dedup in orchestrator sanitize
- test(agents): split monolithic test_agents.py by domain
- test(timeout): implement per-agent timeout cascade tests
- test(auth): add edge-case tests for auth expiry, concurrency, brute-force
- docs(integration): document tolerated Prime Directive 1 exception for post-filler announce

### 1.22.6 (PATCH) -- Fix missing cancel-interaction span in trace timeline

- fix(orchestrator): add `dispatch` span for `cancel-interaction` fast-path in both streaming and non-streaming pipelines. Previously, the fast-path bypassed normal dispatch and created no execution span, leaving a visible gap between `classify` and `return` in trace timelines. `cancel-interaction` also did not appear in the trace `agents` list.

### 1.22.5 (PATCH) -- Cache invalidation fix

- fix(cache): only invalidate cache entries on registry events when relevant fields changed (name, area_id, device_id, hidden, disabled, aliases, labels, etc.)
- fix(cache): add INFO/DEBUG logging for successful cache invalidation with per-tier deletion counts

### 1.22.4 (PATCH) -- Entity resolution performance fixes

- fix(entity): cap embedding oversample at `max(20, top_n * 2)` to avoid excessive HNSW queries when filtering is active.
- fix(entity): skip EmbeddingSignal search when pre-filtered candidates are passed to the matcher; Levenshtein/JaroWinkler/Phonetic signals still run on the candidate set.
- fix(entity): avoid duplicate `_list_index_entries` calls in `_resolve_light_entity` by caching visible entries in deterministic resolver metadata and reusing them in the action executor.
- fix(entity): add HNSW index warm-up after entity index priming to eliminate cold-start latency on the first embedding search.

### 1.22.3 (PATCH) -- Voice follow-up satellite resolution for origin_device_id

- fix(background_actions): resolve `assist_satellite` entity from `origin_device_id` before triggering voice follow-up. Previously, when no `area_id` was present, the raw registry `device_id` was passed directly to `assist_pipeline/run`, causing a 400 Bad Request from Home Assistant.
- fix(background_actions): include HA response body in voice follow-up failure logs for easier debugging.

### 1.22.2 (PATCH) -- Suppress organic follow-up on cancel-interaction

- fix(orchestrator): suppress organic voice follow-up when the routed agent is `cancel-interaction`. Previously, the probabilistic follow-up offer ("Darf es noch etwas sein?" / "Is there anything else I can help with?") was incorrectly appended after a cancel intent.

### 1.22.1 (PATCH) -- Suppress organic follow-up on cancel-interaction

- fix(orchestrator): suppress organic voice follow-up when the routed agent is `cancel-interaction`. Previously, the probabilistic follow-up offer ("Darf es noch etwas sein?" / "Is there anything else I can help with?") was incorrectly appended after a cancel intent.

### 1.21.1 (PATCH) -- CI/CD pipeline and Docker security hardening

- fix(docker): remove `gosu` binary and all associated Go-stdlib CVEs; replace with `setpriv` from util-linux
