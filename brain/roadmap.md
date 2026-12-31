# Roadmap

Live pipeline in board format — headings are columns, cards are
`- title · priority: … · area: …` lines. The long-term idea backlog stays in
`TODO.md`; cards appear here only when work is scheduled or started.

## Backlog

- Satellites 6/7 — Native display integration · priority: P1 · area: integration
  DSP-03 is on hold until Echo Dot Assist releases [native cards](https://github.com/Gamer92000/echo-dot-assist/pull/177).
  Then check the released interface and whether AgentHub still needs an adapter.
  `a0e4f5d` keeps [forecast data](../docs/architecture.md#visual-responses)
  separate from speech (DSP-01/02/04/17). From `container`, run
  `python -m pytest tests/test_visual_response_pipeline.py -q`.
  Hardware check pending with two Shows. Only the requesting Show should
  display the forecast. Speech must survive display failure.

- Tech-debt and stability hardening · priority: P1 · area: core
  Outcome: daily-driver reliability protected; known debt burned down.
  Includes the legacy `agent-assist` identifier removal tracked in `TODO.md`.
  Audit 2026-10-16 candidates: split `_stream_turn` (1049 lines,
  `agents/orchestrator.py:2321`); unify the four retry paths in
  `llm/client.py`; merge the two background-task registries and drain both
  on shutdown (`util/tasks.py`, `bootstrap/_tasks.py`); typed protocols for
  entity_index/ha_client (drop sync fallbacks); single settings registry
  (undocumented keys e.g. `notification.profile`); public CacheManager API
  instead of `_routing_cache` access from routes; sync `getaddrinfo` in
  `mcp/client.py` SSRF check (Directive 9). Verify: full verification gate
  passes; no regression on the live instance.
- Decide Directive 4 vs. runtime entity resolution · priority: P1 · area: entity-resolution
  Outcome: the binding rule and the code agree. Directive 4 requires
  deterministic-first resolution; the primary runtime path is keyword recall
  plus LLM pick from a closed list (`docs/architecture.md:776-783`,
  `agents/actionable.py:337-440`). Next step: owner decides whether to
  re-ratify the directive or move the code back. Verify: prime-directives.md
  and architecture.md describe the same path.
- Evaluate Haru-4B full-duplex voice once HA supports bidirectional audio · priority: P3 · area: voice
  Outcome: a decision whether a full-duplex speech model can replace the
  STT -> LLM -> TTS chain for voice turns. Blocked: Home Assistant has no
  bidirectional (simultaneous speech in and out) audio pipeline yet; revisit
  when it does. Candidate: https://huggingface.co/higurashi-ai/Haru-4B
  (Apache-2.0, research base model; Qwen3.5-4B backbone with a 24 kHz audio
  codec, English/German/French and six more languages, persona via text
  character card, voice via reference clip; NVIDIA GPU with about 12 GB;
  PyTorch, MLX and vLLM-Omni; CPU-only support not stated). Open points:
  German quality, GPU requirement against the Docker CPU image, how it
  would coexist with the agent routing and action path (a duplex model
  speaks on its own, agents must stay the executor). Next step: none until
  the HA audio pipeline changes. Verify: a short spike on a GPU host with
  German voice input once HA exposes the stream.

## In Progress

- Voice follow-ups after 3.21.0 · priority: P0 · area: voice
  Resolve single-day forecasts in home time, bound optional calendar reminder
  generation, verify cover motion sooner and preserve explicit AI task length
  constraints. Check the original live cases again after deployment. Compare
  speaker scores and margins on repeated known-voice requests before considering
  threshold changes. Preserve request order and cache behavior.

- User and agent memory · priority: P2 · area: memory
  Review, correct and delete MEM-04 facts and MEM-06 playback and lighting
  preferences at `/dashboard/memory`. Check with a dedicated mapped login and
  an unmapped login. Only the former should see its personal entries. Change
  an entry by voice while editing it and verify that the stale edit fails.

- Satellites 1/7 — Satellite context and discovery · priority: P1 · area: voice
  Associate Assist satellites with devices, areas and available features.
  `327d6c3` (SAT-01/03 partial, SAT-06) links satellites and players to
  devices for timer delivery and separates concurrent requests by device.
  `72d744d` (SAT-02/04/05/09) adds capability checks, availability in
  `GET /api/admin/timers/satellites` and playback context for the LLM.
  SAT-07 isolates history, questions and approvals by device. Verify two
  Shows sharing a conversation ID can answer their own questions independently
  and offline targets are skipped. Hardware untested. SAT-03 links are now
  visible on `/dashboard/satellites`, including why a Music Assistant player
  stayed unlinked (`8a7cc43`, image `test-satellites`). SAT-08 started:
  `satellite_profiles` (migration 59) stores one JSON profile per device with
  `preferred_player` and `linked_player`. Next, add fields only with the
  code that reads them.
  [Scope and priorities for all seven packages](satellites.md)
- Satellites 2/7 — Voice performance and reliability · priority: P1 · area: voice
  VOI-05 adjusts the existing prompts to match detail to the request. On two
  Shows, ask for a brief answer and a detailed explanation of the same topic.
  Check a repeated command and a multi-agent request in `/dashboard/traces`.
  Verify the answers retain all outcomes and the model call order stays the
  same for each path. Live checks pending.
  PERF-01 (`1edd942`) compares seven-day AgentHub trace durations by device.
  PERF-02 (`0336681`) shows recent HA STT, intent and TTS stages on demand.
  PERF-03 (`2eb862c`) measures from HA's speech-end event to transcript,
  stream release and TTS end. Audible onset still requires device feedback.
  PERF-04/05 reuse device links and share overlapping HA registry reads.
  VOI-10 releases stable text earlier and removes waits for filler and spare
  socket cleanup. Verify on `/dashboard/satellites` with two Shows. Compare
  stream release with HA debug timestamps and check one spoken reply per
  request, including short actions after a room change. Hardware untested.
  PERF-07 simulates overlapping Shows with one conversation ID across
  bridge, WebSocket, dispatch, cache and approval tests. Late confirmations
  cannot execute a superseded request. On two Shows, say the same local light
  command at once, then try a short command during a long answer. Check each
  target and reply, and compare the two traces. Hardware verification pending.
  PERF-10 shows the requesting device, area and recorded action targets in
  `/dashboard/traces`. Open a local light request and a remote music request
  from the same Show. Check the origin stays the same and each target matches
  the actual entity. VOI-08/09 need a hardware check. After a clarification,
  verify the requesting Show listens once without another wake word and the
  other Shows stay idle. [Scope](satellites.md)
- Satellites 3/7 — Native timers and reminders · priority: P1 · area: timer
  [Native countdowns](satellites.md#3-native-timers-and-reminders) use one
  HA list per selected device. Schema 60 extends factory visibility only.
  DASH-09 adds [live countdowns](../docs/user-guide.md#native-satellite-countdowns)
  to **Check timers** at `/dashboard/satellites`. From `container`, run
  `python -m pytest tests/test_satellite_timer_ui.py -q`. On two Shows, check
  that remaining time ticks down, pauses sync within 30 seconds, returning to
  the tab refreshes the report and **Hide** stops requests. Hardware check pending.
  Verify same-name timers on two Shows, display, pause, resume,
  extend, cancel, one ring per expiry, local silence and unaffected reminders.
  TIM-06/07 support explicit room commands and household reads. Verify a
  bedroom query from the kitchen, a house-wide list with one Show offline,
  and a clarification when two Shows share a room. TIM-09 adds an optional
  second satellite reminder. In **Satellites → Settings**, choose another
  Show and five seconds. Stop one ring early and let another continue.
  Expect zero then one announcement at the destination. Hardware and live HA
  actions untested. Check the real registry links and sensor permissions next.
- Satellites 5/7 — Music Assistant and multiroom · priority: P1 · area: agents
  On `/dashboard/satellites`, expand **Multiroom** for each Music Assistant
  player. Compare group support, leader, members, queue and transfer status
  with Music Assistant and check the floor and area labels in Home Assistant.
  Verify that a refresh reflects membership changes without changing playback.
  The domain LLM selects playback and voice targets using [satellite context](../docs/architecture.md#satellite-device-context).
  Verify two Shows with music playing and stopped, separate voice volume,
  an explicit remote player and ambiguous local players. Hardware untested.
  Unlinked Sendspin and Music Assistant players are listed with a reason on
  `/dashboard/satellites`. A per-satellite preferred player is marked
  `preferred for music` in the candidate list when the agent may see it.
  Verify: set it on one Show to a player in another room, ask for music
  without a destination (plays there), then name a room (room wins).
  Live check 2026-12-20: each Show's own ESPHome player (visible again) is the
  listening device. Its Music Assistant player carries a Music Assistant
  universal player ID (`up…`), so it is never linked to that player and
  only counts by room (Kitchen area set by the owner). The profile field
  `linked_player` now links it manually (`65a64c3`, image
  `test-satellite-profiles`, set live for all three Shows). Verify: link each Show's Music
  Assistant player, play music, then say "lauter" without a destination (no
  question about which player). Voice test 2026-12-20 (Kitchen Show):
  "spielt Taylor Swift" played on the preferred player, "lauter" and "stopp"
  worked without a question; "spiel Musik" asked for an artist; a named room
  is still untested. The filler echoed the request; its prompt now forbids
  that (image `test-filler-prompt`). Verify: with `filler.threshold_ms` 0,
  the spoken filler names no request content and promises nothing.
  MUS-05 uses a native Music Assistant queue transfer. Hardware check pending:
  play a playlist in the kitchen, ask to move it to the idle living room,
  check that the kitchen stops and the destination continues the track and
  queue. With two active sources and no source named, expect a question.
  MUS-06/04 add rooms, create groups and remove followers through native
  Music Assistant players. Verify on compatible Shows: play in the kitchen,
  add the living room, add a third room, then keep only the kitchen. Check
  synchronization, uninterrupted source playback and actual membership after
  each step. Also try grouping two idle players and an incompatible pair.
  MUS-07 uses HA floors and labels on areas. Hardware checks pending:
  put two idle Shows on one floor and label two areas across floors. Ask for
  new music on the floor, then test the label separately. Verify membership,
  playback and that the third Show stays out of each requested set. Also try
  extending existing playback to a floor.
  MUS-09 reads the current title and artist. On a Show, ask what is playing,
  skip a track and ask who sings it. Verify the new artist, no unrelated
  player settings and no playback changes. Repeat with a named remote room,
  two independent sessions and a paused player. Hardware checks pending.
  MUS-10 keeps [native music display](../docs/user-guide.md#native-music-view-on-an-echo-show)
  on the Show. The music agent now sees idle remote links before playback.
  Hardware check pending: compare a direct Music Assistant start with a voice
  request from a different Show targeting that same idle speaker. Confirm
  artwork, track changes and return to the music page after a question on
  the playing Show. Check the actual target in the trace if they differ.
- Satellites 7/7 — Satellite dashboard and user memory · priority: P1 · area: dashboard
  MEM-04 adds [personal and household facts](../docs/user-guide.md#personal-and-household-facts).
  From `container`, run `python -m pytest tests/test_fact_tool.py tests/test_fact_repository.py tests/test_fact_routing_examples.py -q`.
  Live check pending. Save a shared battery location, ask on a second Show
  as another linked user and as a guest. Check an update and deletion across
  accounts. Confirm a dated visit goes only to the intended shared calendar.
  MEM-07 adds an on-demand [speaker comparison](../docs/user-guide.md#compare-speaker-identification-across-devices)
  to `/dashboard/satellites`. Synthetic tests cover two microphones, an
  ambiguous match and a short turn. Hardware check pending. Speak the same
  sentences on two Shows, verify the names in Voice Profiles, then compare
  unknown and short turns for each device. Repeat with a guest.
  MEM-06 adds [personal lighting and playback defaults](../docs/user-guide.md#personal-lighting-and-playback-defaults).
  From `container`, run `python -m pytest tests/test_preference_scope.py tests/test_voice_orchestrator.py -q`.
  Hardware check pending. As a linked speaker, save a station and a kitchen
  player, then request radio without a target. Check a named override, a
  second Show, another user, an unknown guest and deletion after restart.
  MEM-05 isolates [conversation history](../docs/architecture.md#conversation-history-scope)
  by account and speaker. From `container`, run
  `python -m pytest tests/test_conversation_identity.py tests/test_conversation_identity_pipeline.py tests/test_memory_identity_scope.py -q`.
  Hardware check pending. On one Show, ask a private question as a recognized
  speaker. Try a follow-up as another speaker and as an unknown guest. Neither
  should receive the first speaker's answer or pending question. Repeat after restart.
  MEM-03 resumes a recent informational topic in a new, empty session on the
  same Show. From `container`, run `python -m pytest tests/test_speaker_topics.py tests/test_voice_orchestrator.py -q`.
  Hardware check pending. Ask about weather in a named city, let Assist close
  the session, then ask about tomorrow within five minutes. Check the city
  and different conversation IDs in the trace. Repeat as a different speaker.
  MEM-01/02/08 in progress. Test [topic continuity](../docs/architecture.md#cross-device-topics)
  on three Shows. Ask about weather in a named city, change the day in the
  second room, then ask about rain in the third. Check the city and new day
  survive even if the second answer omits them. Repeat with another speaker
  and after five minutes of inactivity. Verify no topic transfer in either
  case. Hardware untested. DASH-01/02/03 built, not yet checked by
  the owner: open `/dashboard/satellites` and confirm each Show appears with
  its room, availability, capabilities, players, agent visibility and recent
  requests. DASH-04/05 started: each card edits the preferred music player
  and the linked player and warns when the media or music agent cannot see
  them; profiles of removed
  devices can be deleted. Not yet checked by the owner or in a browser.

## Testing

- Spoken choices in follow-up routing · priority: P1 · area: voice
  The existing classifier gets device names retained in the spoken question.
  After deployment, ask a Show to open the living room shades and answer with
  the group name after a hesitation. In `/dashboard/traces`, check
  `classify.conversation_turns.offered_choice_count` and the selected cover.
  Repeat with an explicit request to play music. Verify the topic changes.
  Local tests mock classification. Live STT and model behavior need review.

- New command after a clarifying question · priority: P1 · area: orchestrator
  Outcome: while a question is open, a complete new command goes to its own
  agent and keeps its own verb. Live on 12-28, "schließe bitte die Kuppeln im
  Schlafzimmer" after a light question became "ausschalten" for light-agent; on
  12-16 "Licht Küche ausschalten" stayed with general-agent. Change:
  `_NEW_REQUEST_FIRST_HINT` and the previous-agent hint in
  classification_engine.py. Commit fa36a52; v3.21.5.
  Evidence: 57 recorded follow-up turns and 12 made-up ones replayed against the live
  model, classification only. The bedroom sentence went from 0 of 3 to 3 of 3,
  "Licht Küche ausschalten" now reaches light-agent, no recorded turn got
  worse. Container suite 7529 passed, bridge 348 passed, ruff clean.
  Known limit: after the user said "schließe alle Lampen" and the assistant then
  misread a cover command as a light, a repeat of that command can still go to
  light-agent.
  Needs user check on 3.21.5: let a light question open, then say
  "schließe bitte die Kuppeln im Schlafzimmer"; the covers close. Short answers
  such as "Ja" or "Girlande" still reach the asking agent.

- Mediation must not invent follow-ups or success claims (#237) · priority: P1 · area: orchestrator
  Outcome: a mediated or merged `[FOLLOWUP]` counts only when an organic
  follow-up was rolled; prompts forbid added questions/offers, keep
  unconfirmed hedges, first person only; unconfirmed results are localized,
  not personality-mediated (`verify_unconfirmed`, return span
  `mediation_skipped`). Change: mediate.txt, merge.txt, mediation.py,
  orchestrator.py, pipeline_strategies.py, task_pipeline.py, actionable.py.
  Commit 34836f7; v3.20.0. Passed: new regression tests in
  test_orchestrator.py, test_orchestrator_streaming.py,
  test_orchestrator_followups.py (8 fail on old code); full gate
  `scripts/ci.py --skip-docker` (container 5892, coverage 87.10%, bridge
  337). Needs user check after deploying 3.20.0: "Timer auf zwölf Minuten" gets no
  question; "Pause" on a non-responding player is not reported as done.
- Entity recall misses and pollution (#238) · priority: P1 · area: entity-resolution
  Outcome: previous user turn only while a question is pending (anaphora
  via `last_entities`); fuzzy name hits (>= 6 chars, ratio >= 0.85,
  rapidfuzz); config/diagnostic and outranked unavailable entities dropped;
  single-digit id tokens ignored; HA registry aliases ingested via
  `config/entity_registry/get_entries`; exact-name prompt hint (LLM still
  picks). Commit ab23926; v3.20.0. Passed: test_actionable_keyword_recall.py (31),
  tests/unit/ha_client/test_entity_registry_aliases.py; full gate as above.
  Follow-up 2026-12-31: on 12-30 "Gelande ausschalten" still failed live. The
  alias recalled the garland, but the candidate block showed only its friendly
  name. The block now lists up to 5 aliases per candidate. Commit
  fa36a52; v3.21.5. test_actionable_keyword_recall.py passes (37).
  Needs user check: "Estisch einschalten" right after an Ambiente command
  switches light.esstisch; after the deploy, "Gelande ausschalten" switches the
  garland via the HA alias and "Schlafzimmer ausschalten" does not pick it alone;
  "Wohnzimmer und Küche ausschalten" leaves the satellite LED ring alone;
  log shows `Fetched aliases for <n> of <m> registry entities`.
- State verification waits for unreachable states (#239) · priority: P2 · area: agents
  Outcome: pause/stop on an idle/off/standby player is sent without a wait
  ("Nothing is playing on X"); `idle` after a pause from `playing` counts as
  reached; unavailable lights are not called. Commit 8391de3; v3.20.0. Passed:
  test_state_verification_unavailable_idle.py (new); full gate as above.
  Needs user check: "Pause" on an idle Echo answers in under 2 s; trace
  `ha_action` shows no 2.5 s wait.
- ai_task never returns a clarifying question (#240) · priority: P2 · area: orchestrator
  Outcome: stateless-task classifier hint; a single-agent clarification is
  re-dispatched once to general-agent (span
  `stateless_clarification_redispatch`). Commit eecbb10; v3.20.0. Passed: 7 new tests
  in test_ai_task.py; full gate as above. Needs user check: the TV
  automation never speaks a question over the next days (trace filter
  source `ai_task`).
- Retry time visible in LLM provider spans (#241) · priority: P3 · area: llm
  Outcome: `attempts`, `backoff_ms`, `total_ms`, `usage_track_ms`, `error`
  on every `llm_provider_call`; OpenAI SDK retries off (`max_retries=0`).
  Commit ee1d683; v3.20.0. Passed: TestSpanTimingMetadata (9); full gate as above.
  Needs user check: next slow trace shows where `total_ms` minus
  `latency_ms` went.
- Wake-word-only turns, filler check, search cap (#242) · priority: P3 · area: orchestrator
  Outcome: bare configured wake word finalized as noise without LLM
  (`noise_reason: wake_word_only`); fillers over 15 words, multi-sentence or
  label-prefixed are dropped; general prompt caps web searches at two. Commit 55982c9; v3.20.0. Passed: test_wake_word.py, test_noise_route.py,
  test_filler*.py; full gate as above. Needs user check: "Alexa" alone
  shows no classify span; no "Kurze Antwort:" fillers.

- Speaker change and stale history must not steer routing (#236) · priority: P1 · area: orchestrator
  Outcome: a confidently identified speaker change hides the other
  speaker's turns, anaphora hints and pending question from routing and
  agents; the previous-agent hint only applies when the newest turn is at
  most 120 s old or a question is open; RULE 3 classifies a self-contained
  message on its own. Trigger: live trace a95c20519d4748b2. Change:
  `agents/turn_scope.py` (new), conversation_manager (`ts`,
  `speaker_profile_id` per turn), orchestrator `_scope_turns_to_speaker`,
  classification_engine, `PendingSpeakerLookup.peek_profile_id`,
  prompts/orchestrator.txt; docs architecture.md (Conversation History
  Scope). Commits f71ad58, 7731f57 (opentelemetry-api CVE); v3.19.3.
  Passed: tests/test_turn_scope.py (19), TestSpeakerChangeScope + peek
  tests in test_voice_orchestrator.py (2 of 3 scope tests fail with the
  filter disabled); full gate scripts/ci.py (container 5739, coverage
  87.00%, bridge 337, docker, trivy). Needs user verification after
  deploying 3.19.3: one person asks for the
  fan, the other says "Küche einschalten" on the same satellite within
  30 min -> light-agent, trace shows a `turn_scope` span with
  `dropped_turns`; same person after more than 2 min -> span
  `classify.conversation_turns` shows `history_fresh: false`.

- Cache voice turns with an identified speaker · priority: P1 · area: cache
  Outcome: identified-speaker turns write cache rows again (routing always,
  action row when the text names the entity). Trigger: live traces
  3c10ed6f3d514bb0 and 5c46b07225834b16 stored nothing (`cache_stored_*`
  false). Change in `agents/cache_orchestrator.py` (`_has_speaker`,
  `_text_names_entities`); docs architecture.md, troubleshooting.md.
  Commit d99fcc8; v3.19.2. Passed: `TestSpeakerTurns` in
  `tests/test_action_cache_context.py` (3 of 4 fail on the old code); full
  gate scripts/ci.py (container 5715, coverage 86.97%, bridge 337, docker,
  trivy). A first standalone suite run hung once in
  `test_voice_recordings.py`; it passes alone and on rerun.
  Needs user verification after deploying 3.19.2: say
  "Küche einschalten" twice as an enrolled speaker; the first trace's
  `return` span shows `cache_stored_action: true`, the second is an
  action-cache hit. "Mein Licht aus" must show only `cache_stored_routing`.

- Voice 3.19.0: ERes2Net speaker model, order-independent enrollment, enrollment recordings · priority: P1 · area: voice
  Outcome: the two enrolled speakers are told apart. Trigger: live analysis
  2026-11-13 (Patric identified as Laura; enrollment order effect). CAM++
  was the worst of 11 benchmarked models (pair EER 0.42); ERes2Net 0.000.
  Armed enrollment/assignment warn (`closer_to_other`) instead of rejecting;
  enrollment samples recorded as `enrolled` turns; re-embed at startup and
  `POST /api/admin/voice/reembed`; migration 57 sets 0.45/0.15/0.50;
  soupsieve CVE fix. Commits 6998a11, bbfc1e8, 7656aa0, e07d6d2; v3.19.0.
  Passed: full gate scripts/ci.py (container 5712, coverage 86.96%, bridge
  337, docker, trivy); real model in the image; drift checks of 5 docs.
  Live after deploy (2026-11-13, checked via admin API): startup re-embed
  20 re-embedded / 0 skipped / 0 failed; both profiles 10 samples; profile
  overlap 0.18 (CAM++: 0.84); migration 57 moved threshold 0.55->0.45 and
  enroll_min_similarity 0.6->0.5. Short user test with TV running: both
  correct (Patric 0.57 / margin 0.38, Laura 0.49 / margin 0.43).
  3.19.1 (8526974): replies no longer voice "name not verified" doubt;
  verify by asking "wer bin ich?" after deploying.
  Needs user verification: say the 10 test questions on the Echo Show 5, then in
  the kitchen and hall, noting time and person; each turn is identified
  correctly or `unknown`, never the other person.

- Strip leading wake word from voice transcripts · priority: P2 · area: conversation
  Outcome: setups that pass the whole utterance including the wake word to STT
  ("Alexa, schalte Küche ein") reach cache, classification and agents without
  it. Setting `voice.wake_words` (comma-separated, empty = off; Settings page,
  category Voice; migration 56), stripped in `_build_a2a_request`
  (`api/routes/conversation.py`) via `strip_leading_wake_word`
  (`security/user_input.py`): leading phrase only, word-boundary safe,
  punctuation-tolerant, longest match, original kept if nothing remains.
  Trace root carries `wake_word_stripped`. Passed: ruff, targeted tests (267),
  full container suite once (only failure fixed and re-run targeted).
  Needs the user's check: set the own wake word on the local or live
  instance, speak a command with it; the trace shows `wake_word_stripped` and
  the stripped text, the action runs on the right entity.

- Timer and alarm reliability package · priority: P1 · area: timer
  Outcome: a timer or alarm due while HA is unreachable is retried every 15 s
  and rings up to 5 min late, else is marked missed with one notice once HA is
  back (audit FIX-22); unnamed timers are labelled by duration, never collide
  on cancel/snooze, and ambiguous references ask; "Fünf-Minuten-Timer",
  date-only and relative alarm cancel, time question for date-only alarms,
  every-other-week first ring fixed (FIX-11, PKG-10); missed notices, Timers
  page and memory labels use the HA time zone (FIX-12, PKG-11); flaky
  scheduler tests wait on real time.
  Review target: commit a8883cf, released as v3.17.2. Passed: ruff, full container suite 5623 passed / 0 failed, drift
  checks of user-guide, troubleshooting, api-reference and architecture
  (no contradictions; gaps filled). Not run: real HA outage, voice turns.
  Needs user verification after deploy: "Timer 5 Minuten" twice, then "Timer
  abbrechen" asks which one; "Wecker für morgen" asks for the time; Timers page
  shows home time. Follow-ups: paused timers missing on the Timers page,
  extend on a paused timer fails, edit dialog uses browser time.

- Blind slats open/close on position-only covers · priority: P2 · area: agents
  Outcome: `open_cover_tilt` / `close_cover_tilt` on a cover without
  OPEN_TILT/CLOSE_TILT but with SET_TILT_POSITION (free@home blinds,
  supported_features 143) run as `set_cover_tilt_position` 100 / 0 instead of
  "does not support tilting". Found in live trace 7be721310bb1456c.
  Review target: commit 5d3b35d, released as v3.17.2. Passed: 4 new executor tests, full suite. Needs user verification after
  deploy: "Lamellen von Jalousie Mitte schließen" moves the slats.

- Own reasoning settings for mediation and merge · priority: P1 · area: llm
  Outcome: `mediation.reasoning_effort` (mediation, localization) and
  `mediation.merge_reasoning_effort` (multi-agent merge), seeded empty =
  inherit the orchestrator (no change until set), allowed none/low/medium/
  high, hot reload, effective value as `reasoning_effort` on every
  `llm_provider_call` span; two dropdowns on the Personality page, which no
  longer saves before it has loaded. Audit plan PERF-02 (merge split per owner).
  Review target: branch `feat/mediation-reasoning` in worktree
  `F:\Github\ha-agenthub-wt-mediation` (uncommitted). Passed: ruff, 32 new
  tests, container suite 5458 passed / 0 failed; configuration.md drift check
  found no issue in the new keys. Not run: real provider with `none`,
  Personality page in a browser.
  Needs user verification: set Mediation reasoning to none on the Personality
  page, the next mediated voice turn shows `reasoning_effort` none on its
  provider span without a restart, and the reply quality is unchanged.

- Presence queries (who is home) · priority: P2 · area: agents
  Outcome: read-only `presence-agent` answers "Wer ist zu Hause?", "Wie viele
  sind im Haus?", "Ist Laura zu Hause?", "Wo ist Patric?" from `person.*`
  (and `device_tracker.*`); seeded disabled (migration 54), opt-in on the
  Agents page. Trigger: live traces bde6053f8481421f, 64b3634a5ab5433e.
  Branch `feat/presence-queries` (bfaee21), merged with the three other
  trace-review branches on `integration/trace-review-2026-11`; not pushed.
  Passed: `scripts/ci.py` full gate on the integration branch (container
  5387, bridge 337, ruff, bandit, pip-audit, docker build/smoke, trivy).
  Not run: real HA, real LLM.
  Needs user verification: enable the agent and check its model; ask the two
  trace questions plus "Wo ist Patric?" (a non-home zone); trace shows
  `target_agent=presence-agent`; motion questions still go to the
  security-agent; "Patric" alone resolves to "Patric Mainzer".

- Media agent: camera and streams on a screen · priority: P2 · area: agents
  Outcome: "Zeig die Klingelkamera auf dem Fernseher" calls
  `camera.play_stream` (HLS) on a compatible player, powers the TV on first
  (4 s cap), and `play_media` takes URLs and `media-source://` items; an
  incompatible or unavailable target gets a specific reason instead of "play
  media failed". Trigger: traces 4c09c7bb8a454c38, 4b51ce5b47c44d55. Branch
  `feat/media-camera-streams` (0468da3), merged on
  `integration/trace-review-2026-11`; migration 55 (presence owns 54); not
  pushed.
  Passed: `scripts/ci.py` full gate on the integration branch (see the
  presence card). Not run: real TV via the agent.
  Live check 2026-11-01 (HA service call, not via the agent): on the TV box
  only the Google Cast entity (`media_player.box_r_4k_plus`) plays the
  stream as video (2.1 s); the Android TV Remote entity (`..._8`, class
  `tv`) rejects it ("Invalid media type"), a Music Assistant player (`..._5`)
  plays only audio and blocked 11.3 s (over the 10 s dispatch budget). The
  two doorbell cameras had no stream feature; the Eingang camera
  (`camera.eingang_entry_high_resolution_channel`) does.
  Next step: alias the Cast entity as the TV and hide the other box entities
  from the media agent for streams (user config), then run the voice request.
  Needs user verification: "Zeig die Eingangskamera auf dem Fernseher"
  shows the picture; the 4 s power-on wait is enough; routing stays on
  media-agent; an Echo Show is untested.

- Calendar: week queries and kept clarifications · priority: P1 · area: agents
  Outcome: "Termine diese Woche" yields a `list_events` instead of "could not
  understand". Cause: the injected calendar candidate block told the LLM to
  ask which calendar, and its question was dropped because it did not end in
  `?`. Fix: optional candidate block for agents without entity actions,
  weekday in every agent's time context, week rules and few-shots, narrowed
  question rule. Trigger: traces 169b477c82814280, de3ebb58c0f146f5. Branch
  `fix/calendar-list-parse` (d9123fc), merged on
  `integration/trace-review-2026-11`; not pushed.
  Passed: `scripts/ci.py` full gate on the integration branch (see the
  presence card). Not run: real LLM.
  Needs user verification: "Welche Termine habe ich diese Woche noch",
  "Termine nächste Woche", "Termine am Freitag", an English variant; trace
  shows `list_events` over all calendars; timer and list turns unchanged.

- ai_task: one-shot prompts no longer refused · priority: P1 · area: agents
  Outcome: the recurring TV quip prompt is answered, not refused (3 of 12
  refused before). Cause (from traces, no LLM replay): the classifier turned
  "immer nur einen Spruch" into a standing-behavior instruction. Fix:
  ai_task addendum for the general-agent, no session-memory search for
  stateless task turns (`memory_retrieval` span shows skipped). Branch
  `fix/ai-task-refusals` (c972b85), merged on
  `integration/trace-review-2026-11`; not pushed.
  Passed: `scripts/ci.py` full gate on the integration branch (see the
  presence card).
  Known: `test_ai_task.py::test_formatter_falls_back_without_json_mode`
  fails when `test_memory_pipeline.py` runs before it on a serial run, also
  on pristine main; it passed in the parallel full run.
  Needs user verification: fire the TV automation about 10 times and count
  refusals; trace shows the skipped memory span.

- Voice Profiles: assign recorded voice turns to a profile · priority: P1 · area: voice
  Outcome: with opt-in `voice.speaker_id.keep_audio`, every confirmed voice
  turn with an embedding is kept 30 days (WAV + embedding + result, linked to
  its trace; also with zero profiles); `/dashboard/voice-profiles` lists them
  with transcript, player and "assign to profile" (guard warns, admin may
  override); profile delete can remove its recordings. Also hardens
  `get_db_write` against abandoned transactions. PR #212 (deps: #211);
  shipped in v3.15.0.
  Passed: `scripts/ci.py` full gate on release/3.15.0 (container 5255,
  bridge 337, ruff, lock, bandit, pip-audit, docker build/smoke, trivy).
  Needs user verification on the local instance: enable "Keep audio", speak
  on a satellite, play the turn on the page, assign it (sample count grows,
  a guard warning offers "Assign anyway"); a false wake without transcript
  leaves no recording; delete a profile with "also delete recordings".

- Activity Orb as Home Assistant Lovelace card · priority: P2 · area: integration
  Outcome: the `<agenthub-activity-orb>` widget runs on a Home Assistant
  dashboard. Chosen route: a custom Lovelace card shipped as a JS resource by
  the HACS bridge, with the activity events relayed through HA so HA's own
  login covers it (the dashboard session cookie does not reach a HA page, and
  the `?token=` query fallback was removed on purpose, SEC-2).
  Implemented and released in v3.12.0, not yet deployed. Passed: full gate,
  hassfest and HACS validation, real local container (endpoints, relay
  harness incl. restart, dashboard). Not run in a real Home Assistant.
  Redesign (3.13.0): picker entry with preview, UI editor, size/title/
  transparent options, tilted orbit, Firefox load-order fix (3.12.0 had a
  race with HA's scoped-registry polyfill).
  Needs user verification: install the release, restart HA, add the card via
  'Add card' > Agent Activity Orb (or
  `type: custom:agenthub-activity-orb-card`) in Firefox and Chrome; the card shows
  live dispatch pulses without an AgentHub dashboard login; works after a HA
  restart and a container restart.

- Overview: live Agent Activity Orb widget · priority: P1 · area: dashboard
  Outcome: the System Overview shows in real time what the orchestrator is
  doing: a central wireframe orb plus the seven most recently used agent satellites, pulses on
  dispatch and return, gentle breathing when idle; embeddable as the
  `<agenthub-activity-orb>` custom element on any dashboard page; the
  Requests, Latency and Cache hit rate cards sit to its right (stacked
  below it on mobile).
  Implemented and released in v3.12.0, not yet deployed.
  Passed: full gate, widget checks in headless Chrome (layout 320-1280 px,
  reduced motion, reconnect), and a real local container run (live events,
  LRU rotation, restart). Not yet run on a real phone.
  Needs user verification: open `/dashboard/`, send a chat or voice request
  and watch the dispatch pulse reach the agent; idle orb breathes gently;
  cards sit right of the widget on desktop, below it on phones; add the
  `demo` attribute to preview without traffic.

- Quiet enrollment turns (OK reply, no trace, no cache) · priority: P1 · area: voice
  Outcome: while an enrollment is armed, tee'd voice turns are marked at
  `/ws/voice` begin and short-circuited in the orchestrator prelude: "OK"
  for an accepted sample, "Nicht gespeichert"/"Not saved" for a rejected
  one; no agents, cache, memory, trace summary or spans. Reject log line
  carries guard scores. Typed turns keep normal handling.
  Full gate green (container 5104 passed, integration 269 passed, ci.py
  exit 0); shipped in v3.11.0, not yet deployed.
  Needs user verification after deploy: enroll 10 samples on a satellite in
  quick succession; each turn answers "OK" within about a second, a
  rejected sample says "Nicht gespeichert"; Traces page and cache stats
  unchanged; a typed chat turn during enrollment is answered normally.

- Live run review 2026-10-18: fix findings · priority: P1 · area: core
  Outcome: noise route silences background speech; satellite area resolved
  from device_id; no aiohttp session leak; explicitly named entities cacheable
  in on/off pairs; complete cache trace fields; no hidden-entity window at
  startup. Skipped: voice samples (deleted on purpose), latency (user
  observes), false wakes (new wake word).
  Passed: `scripts/ci.py` full gate (container 5074, bridge 269, ruff, lock,
  bandit, pip-audit, docker build/smoke, trivy). Shipped in v3.10.1.
  Needs user verification after deploy: a satellite trace shows `area_id`;
  "Licht an" on a satellite targets its room; "Keller einschalten" then
  "Keller ausschalten" both store a row (`return` span shows the store);
  a `noise` classification yields no answer; startup log has no +N/-N hidden
  entity churn; no "Unclosed client session" within 24 h.

- Action cache: global rows, robust keys, durable entries · priority: P1 · area: cache
  Outcome: cached action runs actually fire for repeated voice commands.
  Trigger: live traces a9342d4628394800 / e1b762a7fd3a4231 missed (no row:
  STT punctuation variants, device-bound rows, light rows vanishing).
  Scope: rows global (area-bound only when origin resolved the entity);
  punctuation-insensitive keys; explicit miss reasons in traces; root-cause
  and fix of vanishing light rows; validator keeps the row language.
  Passed: ruff; container 5037, bridge 269; `scripts/ci.py` full gate
  (incl. docker build/smoke, trivy) on the second run; the first run hit
  Windows SQLite "disk I/O error" flakes in unrelated tests.
  Shipped in v3.10.0; deploy purges all schema-5 rows once.
  Needs user verification: say "Kueche ausschalten." twice from satellite A,
  then once from satellite B -> the third trace shows `action_hit`; vary the
  commas -> still a hit; "Licht an" replays only in the learning room.

- Live provider model catalog and key test without hardcoded models · priority: P1 · area: llm
  Outcome: the provider key test (admin + setup wizard) lists models (no
  tokens, never HTTP 500); agent and cache-validator model pickers show the
  provider's live models with static fallback; stale configured models are
  flagged. Trigger: live Anthropic test 500 on 2026-10-17 (retired
  `claude-3-haiku-20240307`, `litellm.NotFoundError` not caught). Also:
  setup wizard now saves the custom OpenAI provider (field-name mismatch).
  Shipped in v3.9.0. Passed: container 4944, bridge 269, `scripts/ci.py`
  full gate (incl. docker build/smoke, trivy) before the wizard save fix;
  after it ruff + 308 targeted tests, full suite via PR CI. Live 2026-10-17:
  3.9.0 running, all five configured providers list models.
  User feedback: model field was a datalist, not a dropdown. Branch
  `fix/model-dropdown`: real `<select>` with live models + "Custom model..."
  on Agents, Cache validator and Custom Agents model override. Passed:
  headless Edge harness on the real templates, `scripts/ci.py` full gate
  (container 4956, bridge 269).
  Dropdown fix shipped in v3.9.1.
  Needs user verification: deploy; Settings > LLM > Anthropic Test shows
  "Connection OK, N models available."; agent Model dropdown lists Claude
  models; Refresh list works; stale model stays selected and flagged.

- HA bridge quality: reauth, setup check, diagnostics · priority: P2 · area: integration
  Outcome: setup probes `/api/health` with the key (401/403 -> Re-authenticate,
  unreachable -> HA retries); reauth_confirm + Reconfigure (URL/key moved out
  of options); runtime 401/403 (REST, WS handshake, AI Task, STT tee) starts
  reauth once; diagnostics with redacted key/URL; `entry.runtime_data`;
  shared aiohttp session. Shipped in v3.8.0.
  Passed: bridge 269, container 4904 (incl. updated bridge tests), ruff;
  HA symbols checked in 2025.8.0 and 2026.2.3 wheels. Not run: real HA.
  Needs user verification: deploy bridge; restart HA with the container
  stopped -> integration shows "retrying setup", recovers when it starts;
  rotate the container API key -> HA shows a Re-authenticate notification,
  entering the new key fixes it; Reconfigure changes URL/key; "Download
  diagnostics" shows no key or URL.
- CI and supply-chain hardening · priority: P2 · area: core
  Outcome: PR/main Docker build with runtime check; multi-arch release
  (amd64 + arm64) with SBOM/provenance; SHA-pinned actions; hassfest, HACS
  and CodeQL workflows; hashed lock file (+ separate torch pin 2.14.1),
  torchvision/torchaudio dropped, setuptools>=83; CONTAINER_PORT honored.
  Passed: actionlint 0 errors; lock in sync for x86_64 + aarch64; lock
  installs with --require-hashes and pip check; container suite 4904 with
  locked deps; sandbox image build (without torch/apt/model steps) healthy
  on amd64 and arm64 (QEMU), clean SIGTERM. Only GitHub Actions can prove:
  full build with torch CPU index + model downloads, arm64 build time vs
  90 min timeout, hassfest/HACS/CodeQL results.
  Actions so far: PR/main docker-build, validate and codeql green; full
  multi-arch tag build pushed within the timeout (run 38970506983). The
  arm64 smoke test then failed with "cannot overwrite digest" (same digest
  already pulled for amd64); fixed by removing the local image between the
  smoke tests; the v3.8.0 tag was moved to the fix.
  Needs user verification: push/PR -> docker-build, validate and codeql
  workflows green; disable CodeQL "default setup" in repo settings if
  enabled; next tag -> multi-arch manifest on ghcr.io.

- Code-enforced approval for sensitive actions · priority: P1 · area: agents
  Outcome: unlock/open locks, alarm arm and disarm, and opening garage/gate/
  door covers are held and asked ("Soll ich ...?"); a "ja" from the same
  channel and user within 60 s executes exactly the held calls under a
  scoped token. ai_task/background/OpenAI without chat id are refused unless
  the entity is in `approval.allowlist_entities`; `approval.enabled` switches
  it off. Fail-closed backstop in the HA REST/WS clients (cache replay,
  multi-action, delayed actions, plugins); sensitive results never cached;
  agent-created automations may only close access covers (arming the alarm
  stays allowed); delayed sensitive actions refused at schedule time; unknown
  cover device_class treated as sensitive. Decisions 2026-10-16. Not
  released (VERSION.md Recent Changes).
  Delayed alarm arming exempt (owner follow-up). Passed: container suite 4901, bridge 240, ruff, self-docs sync; security
  review (5 findings fixed, bypass probes now fail). Known gaps: scenes,
  scripts, automation.trigger and external MCP tools are not gated; no
  dashboard control for the two settings yet (PUT /api/admin/settings).
  Needs user verification: deploy; "Schliess die Haustuer auf" -> question,
  "ja" -> unlocks, "nein" -> nothing; garage open asks; blinds open without
  asking; "Schalte den Alarm in 10 Minuten scharf" -> arms after 10 min without asking; ai_task
  "Oeffne das Garagentor" -> refused text; trace shows the approval span.

- DB migration safety · priority: P1 · area: core
  Outcome: a failed or downgraded upgrade cannot lose data. Before pending
  migrations on an existing DB, `_prepare_migrations` writes a `VACUUM INTO`
  snapshot to `/data/backups/pre-migration-v<from>-to-v<to>-<UTC>.db` (newest
  3 kept); a failed snapshot aborts startup; `MIGRATION_BACKUP=false` skips
  it. A DB newer than the code's latest schema refuses to start with
  restore instructions. Shipped in v3.8.0.
  Passed: container suite 4778 in an isolated worktree, migration tests,
  ruff, self-docs sync. Not run: Docker build, live DB.
  Needs user verification: copy the live DB, start the new image against
  the copy -> log line "Pre-migration snapshot written" and a file in
  `/data/backups/`; start an older image on the migrated copy -> refuses
  with the downgrade message.

- AI Task entity for automations (ai_task generate_data) · priority: P1 · area: integration
  Outcome: `ai_task.generate_data` on the HA-AgentHub AI Task entity runs a
  normal orchestrator turn (devices may be switched) via `POST /api/ai_task`
  and returns typed JSON per `structure` (task-formatter + jsonschema, one
  repair) or text; up to 4 images are described by the vision-agent before
  routing. No filler, follow-up, mediation, pending question, cache, history
  or memory for task turns; error turns return 502. Migration 52 seeds both
  helper models (Agents page). Bridge min HA 2025.8.0. Decisions 2026-10-16.
  Shipped in v3.8.0; branch `ccr-76012fde-e5fd3y`.
  Passed: container suite 4768 (48 ai_task tests), bridge suite 240 (25
  ai_task tests, HA stubs; symbols cross-checked against HA 2025.8.0 and
  2026.2.3 wheels), ruff, self-docs sync; independent review, 7 findings
  fixed. Not run: Docker build, real HA, real LLM.
  Needs user verification: deploy container + bridge; check the vision-agent
  and task-formatter models on the Agents page (default
  openrouter/openai/gpt-4o-mini); in HA Developer Tools run
  `ai_task.generate_data` on `ai_task.ha_agenthub_ai_task` with
  instructions "Ist das Wohnzimmerlicht an?" and a structure field
  `licht_an` (boolean selector) -> typed result; with a camera attachment
  `media-source://camera/<entity>` and "Ist jemand zu sehen?" -> sensible
  answer; "Schalte das Wohnzimmerlicht ein" -> light switches; trace shows
  source ai_task with task_vision / task_format spans.


- Quick hardening batch 2026-10-16 (audit point 1) · priority: P1 · area: core
  Outcome: low-risk fixes from the 2026-10-16 audit. pip-audit findings fail
  the gate (no ignore list); 30 s timeouts on the admin and setup LLM
  test-connection calls; fetch-metadata CSRF guard for cookie-authenticated
  mutating requests; security headers (`FRAME_ANCESTORS`) and API docs off by
  default (`ENABLE_API_DOCS`); dead code removed (`mcp/client_legacy.py`,
  `agents/notification_dispatcher.py`); docs fixed (Fernet backup/restore,
  SECURITY.md, `.env.example`, compose comments, TODO.md, stray
  `validator_settings.json`). Shipped in v3.8.0. Branch `ccr-76012fde-e5fd3y`.
  Passed: container suite 4720 passed (4 skipped, 9 xfailed, 3 xpassed);
  ruff check/format on container/; self-docs sync; pip-audit clean with no
  ignores; 34 middleware tests incl. same-site cross-port POST -> 403 on the
  real app. Not run: Docker build, bridge suite (unchanged), live browser.
  Needs user verification: review the diff; deploy; dashboard saves
  settings, rotates the API key and runs a provider test in the browser
  (no 403); `curl -X POST` from another origin with the session cookie and
  `Origin: http://<host>:8123` returns 403; `/docs` returns 404.

- Filler generated in parallel with classification · priority: P1 · area: voice
  Outcome: the filler LLM call starts speculatively in the prelude (after the
  action-cache check, parallel to classify); it is still sent only when routing
  lands on a high-latency target, otherwise discarded (span with
  cancel_reason). New setting filler.speculative_start (default true,
  dashboard toggle on the personality page). filler_generate span shows the
  real task start and generation time. Trigger: trace 5a90a16acd2b40b2
  (filler started at dispatch, 803 ms; first frame 1085 ms). Decision
  2026-10-15. Shipped in v3.7.0
  (https://github.com/mainzerp/ha-agenthub/releases/tag/v3.7.0).
  Passed: ci.py full gate (container 4680, coverage 85.55%; bridge 215;
  self-docs sync; Docker build + smoke; Trivy).
  Needs user verification: review the diff; deploy; ask "Welche Faehigkeiten
  hast du?" -> filler_generate (speculative=true) starts near classify start,
  first frame close to dispatch start; a device command -> filler_generate
  span with cancel_reason=target_not_eligible, no filler spoken.

- General agent knows the system itself (self-info tool) · priority: P1 · area: agents
  Outcome: "Was kannst du?", "Was bist du?", "Wie fuege ich einen
  MCP-Server hinzu?" are answered from live registry data (local tool
  agenthub_self_info: overview + section search over bundled docs in
  container/app/knowledge/, synced by scripts/sync_self_docs.py, ci.py
  checks). Decisions 2026-10-15. Shipped in v3.6.0
  (https://github.com/mainzerp/ha-agenthub/releases/tag/v3.6.0).
  Passed: ci.py full gate (container 4646, coverage 85.50%; bridge 215;
  self-docs sync; Docker build + smoke, knowledge files in the image;
  Trivy).
  Known change: general-agent always runs the tool loop, so the plain
  path's one-shot retry on an empty reply no longer applies.
  Needs user verification: review the diff; deploy; ask the three
  questions in the chat test page -> answers name real agents/steps;
  trace shows an mcp_tool_call span with server_name "local".

- Voice 3.5.3: no voice follow-ups while enrolling · priority: P1 · area: voice
  Outcome: while an enrollment is armed no turn reopens the microphone
  (single decision point resolve_voice_followup; mediation gets no organic
  closing question; clarifications still spoken); trace shows
  followup_suppressed=enrollment. PR #164; shipped in v3.5.3
  (https://github.com/mainzerp/ha-agenthub/releases/tag/v3.5.3).
  Passed: ci.py full gate (container 4617, coverage 85.37%; bridge 215;
  Docker build + smoke; Trivy).
  Needs user verification: during enrollment no answer keeps the mic open
  and replies end without an invitation question; outside enrollment
  follow-ups work as before.

- Voice 3.5.2: enroll 10 samples, replace session outliers; filler spoken early · priority: P1 · area: voice
  Outcome: enrollment defaults 10 samples / 600 s; at the target, the worst
  sample of the session is replaced when its leave-one-out score is below
  enroll_min_similarity (max 3, older samples untouched); the filler is
  padded past HA's 60-character TTS streaming threshold (e92ba0d). PR #163;
  shipped in v3.5.2
  (https://github.com/mainzerp/ha-agenthub/releases/tag/v3.5.2).
  Passed: ci.py full gate (container 4595, coverage 85.35%; bridge 215;
  Docker build + smoke; Trivy).
  Needs user verification: deploy container + bridge; delete Patric's
  sample 24 by hand; Laura enrolls 10 samples; a replaced outlier shows in
  the banner; a slow answer speaks the filler before the reply.

- Filler spoken before the answer (HA 60-char TTS threshold) · priority: P1 · area: voice
  Outcome: the filler is spoken while the agent still works, not with the
  final answer. Cause: HA's assist pipeline starts streaming TTS only after
  >60 chars of assistant text; fillers are 14-55 chars. Fix: bridge pads
  the filler delta with trailing spaces (conversation.py
  `_TTS_STREAM_START_CHARS`); final speech unchanged. Bridge tests pass.
  Verify: voice turn on a slow agent (filler enabled) - filler audio starts
  before the answer; HA debug shows tts_start_streaming early.
- Voice 3.5.1: keep inner pauses, relax enrollment anchor · priority: P1 · area: voice
  Outcome: enrollment via headset works; same-speaker samples score
  consistently. Cause: 3.5.0 joined VAD spans and cut inner pauses (offline
  test: 14/72 errors vs 7/72 with outer trim + 0.2 s padding); the
  inconsistent-sample rule anchored on one unchecked first sample. Bridge
  hardening (audio_processing fallback, ws compress=0). STT latency checked:
  no bridge overhead (cloud direct 2.70 s vs bridge 2.64 s, equal sentences).
  PR #162; shipped in v3.5.1
  (https://github.com/mainzerp/ha-agenthub/releases/tag/v3.5.1).
  Passed: ci.py full gate (container 4583, coverage 85.33%; bridge 215;
  Docker build + smoke; Trivy); real Silero tests in the image.
  Needs user verification: deploy; reset both profiles; enroll each person
  alone (5 varied sentences); samples accepted; sample list shows high
  leave-one-out and low other-profile scores; recent results show a clear
  gap between Patric and Laura.
  Follow-up idea: benchmark alternative speaker models on real recordings.

- Voice speaker identification reliability (Patric/Laura confusion) · priority: P1 · area: voice
  Outcome: the two enrolled speakers are told apart or a turn reports
  unknown. Silero VAD (sherpa-onnx) trims enrollment and identification
  audio; minimums count speech seconds (1.0 / 1.5 s); enrollment guard
  rejects inconsistent, other-speaker and near-tie samples (counted only
  after end); per-sample list with leave-one-out score, pre-VAD flag and
  delete; all-profile scores, runner-up, speech_s and vad flag in
  diagnostics; default margin 0.12 (migration 51; live set to 0.15).
  Trigger: live analysis 2026-10-13 (other profile 0.57-0.75). PR #160;
  shipped in v3.5.0 (release PR #161,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v3.5.0).
  Passed: ruff clean; container suite 4576 passed, 3 skipped; bridge 213
  passed; real sherpa VAD integration test 2 passed (synthetic signal);
  independent review findings fixed. Not verified: Docker build (runs in
  real voices (VAD checked in the image on German TTS: 9.68 s in, 4.77 s
  speech out), dashboard in a browser.
  Needs user verification after deploying: reset both profiles and enroll
  each person alone with varied sentences; the sample list shows high
  leave-one-out and low other-profile scores; recent results show both
  profile scores with a clear gap; confusions stop or become unknown.

- Trace: identity block, loaded memories, user in trace list · priority: P1 · area: trace
  Outcome: trace detail header shows the identified name with its own
  source (HA account / voice), person, HA user id, personalization source
  (whose memory/calendar), voice speaker with score/margin/status and
  linked HA user, also for voice-only turns; memory_retrieval lists each
  loaded memory (session link, similarity, date, redacted snippet,
  continuation count, attached), scope and search user; "Memory" toggle
  renamed "Conversation history"; trace list shows/searches the user name
  (trace_summary user_name, user_name_source, identity_source; migration
  50); CSV export adds User. HA cache hits get the name from a warm person
  map without waiting; voice-only cache hits stay unnamed. PR #159;
  shipped in v3.5.0 (release PR #161,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v3.5.0).
  Passed: ruff check/format clean; container suite 4527 passed, 1 skipped;
  independent review findings (name vs source badge, cache-hit names,
  snippet redaction order, owui id redaction, attached flag) fixed.
  Not run: ci.py, bridge tests; pages not seen in a browser.
  Needs user verification: review the diff; deploy; a satellite turn and
  a Companion App turn each show the Identity group; a turn with memory
  hits lists them with working session links; trace list shows names.

- Text turns: resolve the HA user to a person name · priority: P1 · area: conversation
  Outcome: a typed Companion App turn ("Wer bin ich?") knows the person's
  name: request `user_id` -> `person.*` friendly name (cached, stale while
  revalidating, invalidated on person change/reconnect, 1.5 s join) feeds
  the requester prompt line (agents with `_receives_speaker_context`),
  mediation and send sender; HA user wins over a voice match. Cache:
  never stores mediated speech (failed/disabled rewrite replays the raw
  agent speech); agents with the prompt line write routing rows only.
  Trace: `requester_person`,
  `requester_name`. Trigger: live trace 6c9ce78dc644401a. PR #157,
  shipped in v3.4.0 (release PR #158,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v3.4.0).
  Passed: ruff check/format clean; tests/test_requester_person.py 65
  passed; cache tests 337 passed; container suite 4494 passed, 1 skipped;
  independent review findings fixed, then cache rule simplified per user
  decision (see Decisions 2026-10-13). Not run: ci.py,
  bridge tests (bridge untouched); trace detail page not seen in a browser.
  Needs user verification: review the diff; deploy; Companion App text
  "Wer bin ich?" -> your name; trace root shows requester_person/_name;
  ask the same as another HA user -> their name, never the previous one;
  a cached light command still answers in German (rewrite) and the cache
  row shows the raw agent speech.

- LLM provider resilience: transient retry, span error detail, persisted logs · priority: P1 · area: llm
  Outcome: a transient provider error (Cerebras "high traffic", 429/5xx,
  connection reset) is retried once before any action runs; failed spans
  carry error type/message/status; WARNING+ logs survive a container
  restart. Trigger: live trace 4c94d170dd51471e (light-agent LLM error,
  evidence lost on restart). PR #156; shipped in v3.3.1
  (https://github.com/mainzerp/ha-agenthub/releases/tag/v3.3.1).
  Passed: ci.py full gate green (container 4430 passed, coverage 85.04%;
  bridge 213 passed; ruff, bandit, pip-audit, docker build + smoke, Trivy);
  independent review findings fixed (retry bounded by dispatch budget, no
  retry without deadline after a >1 s failure, litellm APIConnectionError
  only with network cause, Retry-After > 2 s means no retry, metrics per
  successful attempt, teardown always flushes the log file).
  Needs user verification: review the diff; deploy; after a restart the
  Logs page shows earlier WARNING/ERROR entries marked restored; on the next
  provider error the failed span shows error_type/error_message/error_status
  and a retry shows retry_count on llm_provider_call.

- Voice personalization (3.3.0) · priority: P1 · area: voice
  Outcome: when HA sends no `user_id` (satellites), an identified speaker's
  linked HA user personalizes memory (search, indexing, scoped continuation
  turns), calendar user and reminders; send agent writes as the sender
  ("Message from <name>"); mediation may address the speaker. `user_id`,
  audit, visibility and authorization unchanged; a conflicting HA user wins.
  Speaker prompt line only for general and timer agents (3.2.1). Branch
  feat/voice-personalization.
  Passed: container suite 4372 passed, bridge 213 passed, ruff clean;
  independent review findings (continuation-memory leak, calendar order,
  conflict rule, privacy docs) fixed.
  Needs user verification after deploying: on a satellite ask "Kannst du mir
  sagen, wer gerade mit dir spricht?" -> name; "Was steht heute in meinem
  Kalender?" -> your calendar; "Merk dir, dass ich ..." then recall on the
  same satellite; trace root span `identity_source=voice`; Voice Profiles
  recent results show compute/latency.

- Voice speaker identification (3.2.0) · priority: P1 · area: voice
  Outcome: bridge STT entity "HA-AgentHub STT" (`stt.py`, `voice_tee.py`)
  wraps a user-selected STT entity and tees 16 kHz PCM over `/ws/voice`;
  container (`container/app/voice/`, CAM++ via sherpa-onnx 1.13.8, migration
  49) matches enrolled profiles and attaches `TaskContext.speaker` (context
  only; speaker turns skip the action/routing cache). Dashboard page
  `/dashboard/voice-profiles`. PR #151; shipped in v3.2.0 (release PR #152,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v3.2.0); timing,
  late-result fix and prompt allowlist in v3.2.1 (PR #154).
  Passed: ruff clean; container suite 4304 passed (after review fixes);
  PR and release pipeline (quality, security, docker, Trivy, release) green;
  bridge 213 passed; ci.py --no-trivy green incl. docker build + smoke and
  sherpa_onnx/model check in the image (run before the review fixes, which
  did not touch Dockerfile/requirements); independent review findings fixed.
  Needs user verification: review the diff; deploy container + HACS bridge;
  integration options -> select the STT entity to wrap; Assist pipeline ->
  speech-to-text "HA-AgentHub STT"; enable in Voice Profiles, enroll ~5
  samples per person per satellite; a voice turn >= 1.5 s shows the
  `speaker_id` span and the speaker in the trace; calibrate threshold with
  recent results. Open: CAM++ is English-VoxCeleb trained (German accuracy
  unmeasured); not yet seen in a browser.
  Later: own STT in the container (3.3.0), server-side wake word with custom
  satellite firmware (3.4.0).

- Agent confirmation sentence + template localization · priority: P1 · area: agents
  Outcome: device-agent action blocks carry an optional `confirmation`
  (user language, target state + values), spoken only when verification
  is `reached` (no toggle) and every number matches the parameters;
  otherwise the English template stays and is localized via
  `localize_message` when no personality mediation runs (streaming holds
  the final chunk). `speech_source` in agent metadata and spans. Prompts:
  light, climate, cover, vacuum, security, media, music, automation,
  scene; timer/lists/calendar unchanged. Branch fix/agent-speech-language,
  commit 3a5cb41, PR #148. Shipped in v3.1.0 (release PR #149,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v3.1.0).
  Passed: ruff check/format clean; container suite 4170 passed, bridge
  163 passed; ci.py --no-trivy green except local docker (no daemon);
  release pipeline (quality, security, docker, Trivy, release) green.
  Needs user verification after deploying: "Licht auf 50%" -> German
  sentence naming 50 %, `ha_action` span `speech_source=confirmation`;
  "Licht umschalten" -> template path (`toggle`); with personality the
  tone is unchanged; optional: without personality a failure/no-op reply
  is German.

- Cache-hit rewrite answers in English despite `de` · priority: P1 · area: cache
  Outcome: the rewrite span records `language`; the rewrite user message
  ends with `Rephrase in <language>:` and rewrite.txt puts the language rule
  first; `/api/admin/rewrite/config` reads/writes the rewrite-agent's agent
  config; dead `rewrite.model`/`rewrite.temperature` dropped (migration 47).
  Found in live trace 8a2d684b41ed4ebc. Branch fix/agent-speech-language,
  commit 8587c05, PR #148; default temperature 0.5 (migration 48).
  Shipped in v3.1.0 (release PR #149, https://github.com/mainzerp/ha-agenthub/releases/tag/v3.1.0).
  Passed: ruff check/format clean; container suite 4079 passed, 1 skipped.
  Needs user verification: review the diff; confirm PATCH classification
  for the settings removal; after deploying, German cache hits answer in
  German and the rewrite span shows `language`.
  Follow-ups not started: output-language check after rewrite; replay from
  mediated `response_text`; parameters (brightness, color) in executor
  speech.

- Pipeline review 2026-10-10: fix all findings (#132) · priority: P1 · area: core
  Outcome: every finding of the end-to-end pipeline review fixed or skipped
  with reason. PRs #133-#141 and #143 merged; issue #132 closed. Shipped in
  v3.0.0 (PR #142, https://github.com/mainzerp/ha-agenthub/releases/tag/v3.0.0).
  Passed: container suite 3980 passed (1 skipped), bridge 163 passed, ruff
  clean; release pipeline (quality, security, docker, Trivy, release) green;
  local scripts/ci.py --no-trivy green before #143.
  Needs user verification on live after deploying 3.0.0: (1) only if HA
  helper alarms are used: label them `agenthub_alarm`, set a helper time ->
  it rings (otherwise set `alarm_monitor.label` empty); (2) timer
  ends -> announcement on the origin satellite; (3) "Weck mich morgen um 7"
  -> alarm listed for tomorrow 07:00; (4) "Licht auf 50%" on a lit lamp ->
  brightness changes; (5) two same-named lamps -> clarification question,
  answer "die in der Kueche" -> correct lamp; (6) voice automation create ->
  confirmation question (automation-agent needs device-domain include rules);
  (7) a German error path speaks German.
  Follow-up shipped in v3.0.1 (PRs #144, #145, release #146,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v3.0.1): per-action
  `entity_actions`/`entity_free_actions` declarations; empty recall forbids
  only device actions; timer, lists and calendar accept an empty entity
  (calendar few-shots previously failed to parse); clarifying questions reach
  the user. Pre-existing since v1.51.0 (live trace ee04c7d717754dfe).
  Passed: container 4069, bridge 163, ci.py --no-trivy, release pipeline.
  Needs user verification on live: "Stell einen Timer auf 5 Minuten",
  "Timer abbrechen" (one running timer), "Was steht heute im Kalender",
  "Welche Lichter gibt es" -> all answer without "could not understand".

- Embedding engine init race + flaky scenario tests · priority: P1 · area: embedding
  Outcome: `get_embedding_engine` publishes the singleton only after a
  successful init; the local model loads off the event loop under a lock;
  scenario tests no longer load the real embedding model per xdist worker
  and stop timing out into the general-agent fallback. Branch
  fix/embedding-engine-init (no issue by decision), commit a093883, PR #131;
  not released yet.
  Passed: ruff clean; 6 new regression tests in tests/test_embedding.py
  (fail on old code); scenario file 3x `-n auto` green (309 passed each,
  ~40 s instead of ~2.5-3.5 min); container suite 3548 passed, 1 skipped.
  Needs user verification: review the diff; after deploying, the container
  log shows one "Loaded local embedding model" and voice stays responsive
  during startup/first memory turn.
- Sequential send: dictated messages and target parsing · priority: P1 · area: agents
  Outcome: "send the message X to device Y" delivers X verbatim; the
  send-agent finds the configured device inside any target phrasing
  (Unicode-aware; two separate device names = not found); content-agent
  refusals or the [[NO_CONTENT]] sentinel never reach the recipient; send
  errors are localized (en/de) and do not echo the parsed text. Found in
  live trace e625b7f88bff4e69. Shipped in v2.7.3 (PR #125,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v2.7.3).
  Passed: ruff clean; container suite 3542 passed, 1 skipped; independent
  review (findings fixed); scripts/ci.py full gate green on the release
  state (bridge 145 passed, Trivy OK); live device names resolve as expected.
  Needs user verification on live after deploying: dictate "Sende die
  Nachricht: Ich komme später auf Lauras Handy" -> push arrives with exactly
  that text; trace shows dispatch_content returning the dictated text and an
  ha_call span; a request for an unknown device answers in German without
  echoing the phrase.
- Mediation stream fallback and trace clarity (2.7.2) · priority: P1 · area: conversation
  Outcome: streamed mediation never returns an empty reply (fallback by
  emitted text); stall timeouts as settings (15 s first token, 10 s idle,
  no second LLM call); streamed tokens markdown-cleaned for TTS
  (`**[FOLLOWUP]**` recognised); trace flags mediation_streamed /
  _first_token_ms / _fallback / _truncated, bool/number flags no longer
  redacted. Passed: ruff clean; container suite 3488 passed, 1 skipped;
  bridge 145 passed; independent review findings fixed. Shipped in v2.7.2.
  Needs user verification on live after updating: a personality turn shows
  mediation_streamed true and readable flags in the trace; a voice reply
  reads no markdown; the settings page lists the two new mediation
  timeouts.
- Open WebUI chat polish (2.7.1) · priority: P1 · area: conversation
  Outcome: source "openai" gets no filler (no wasted LLM call, no filler
  wait), no voice follow-up flag, traces record user_id ("User" on trace
  detail), leading whitespace trimmed. Found in live trace 80b7d88a95e14136.
  Passed: ruff clean; container suite 3463 passed, 1 skipped; bridge 145
  passed; independent diff review, findings fixed. Shipped in v2.7.1.
  Needs user verification on live after updating the container: a new Open
  WebUI turn shows no filler_generate span, voice_followup false, the
  "User" field with the mapped HA user id, and no blank lines before the
  answer. Mediation output already streams (live trace: mediation span
  streamed true, ~1260 tok/s), so personality replies are not buffered.
- Open WebUI connection: OpenAI-compatible endpoint + external user mapping · priority: P1 · area: conversation
  Outcome: AgentHub can be added in Open WebUI as an OpenAI API connection
  (`/v1`, container API key) and controls the house; Open WebUI users are
  mapped to HA users on the Persons page (table external_user_mappings,
  migration 45). Decision 2026-10-06. Shipped in v2.7.0 (PR #122,
  https://github.com/mainzerp/ha-agenthub/releases/tag/v2.7.0).
  Passed: ruff lint + format clean; container suite 3447 passed, 1 skipped;
  independent diff review, findings fixed. Not yet run against a real Open
  WebUI; Persons page not opened in a browser.
  Needs user verification on live (setup per docs/deployment.md "Open
  WebUI"): (1) model ha-agenthub appears in Open WebUI; (2) "Kueche Licht an"
  switches once -- trace shows one orchestrator turn, source "openai", no
  second turn from title generation (task model set in Open WebUI
  2026-10-06; chat should get a real title); (3) a follow-up in the same chat keeps
  context; (4) the Open WebUI user appears on the Persons page, map it,
  next trace carries the HA user id; (5) answer streams in the chat.

- Rewrite agent: surface failures, mediated fallback, reasoning effort none · priority: P1 · area: cache
  Outcome: a failing rewrite LLM call shows as failed in trace/analytics
  (no more fake success); fallback is the stored mediated text instead of
  the raw English agent template; rewrite-agent runs with
  reasoning_effort "none" by default (new dropdown value, migration 44).
  Cause found 2026-10-05: live rewrite-agent model groq/llama-3.1-8b-instant
  returns 404 model_not_found since ~2026-09-26 (trace 17804c2714e641ee).
  Passed: ruff lint + format clean; container suite 3393 passed, 1 skipped.
  Commits 3262043, aaa0fe0; shipped in v2.6.0. Needs user verification on
  live: (1) with the broken model,
  a cached command ("Kueche ausschalten" twice) shows a red rewrite span with
  success false and speaks the German mediated text; (2) after switching to
  a working model the rewrite span shows success true with new wording;
  (3) rewrite-agent shows Reasoning Effort "None" in the dashboard.
  Caveat: gpt-oss (Groq) and gpt-5 (OpenAI) likely reject "none" with 400 --
  use "low" for those models.
  Follow-up: rewrite-agent `enabled` flag is ignored by the cache manager.

- Review 2026-10-04 package 1: high-severity correctness fixes · priority: P1 · area: core
  Outcome: rescheduled timers stay cancellable; cache import writes every
  entry; HA WS reconnect opens one session and survives handshake errors;
  same-entity multi-action turns are never action-cached; AlarmMonitor
  fires in HA local time and never early. Commits e5e1986, 5f5e87d,
  925ecdf, 09d5fff, 01b124e on branch claude/lucid-maxwell-m0bpwu.
  Passed: new regression tests; container suite 3377 passed, bridge 145
  passed; ruff lint + format clean.
  Needs user verification on live: (1) set an alarm, change its time,
  then cancel it -- it must not ring; (2) an input_datetime alarm rings
  at local time, not 1-2 h off; (3) dashboard cache export, then import
  in replace mode -- entry count matches; (4) restart HA -- container log
  shows one "Connected to HA WebSocket" per reconnect; (5) "Thermostat
  auf Heizen und 22 Grad" twice -- second turn must run both actions.
  Follow-ups: packages 2 (visibility/security), 3 (robustness), 4 (tech
  debt/CI) from the same review.
  Shipped in v2.5.4 (https://github.com/mainzerp/ha-agenthub/releases/tag/v2.5.4).
- Multi-action commands: execute every LLM action block · priority: P1 · area: agents
  Outcome: "X und Y ausschalten" executes both actions in one turn.
  Implemented 2026-09-29: parse_actions() collects all fenced blocks
  (dedupe, cap 8); ActionableAgent runs them sequentially with per-action
  ha_action spans; ActionExecuted.entity_ids + TaskResult.actions_executed;
  multi-action turns store routing only (never action cache); domain
  prompts now sanction one block per action. Suite: 3353 passed.
  Needs user verification on live: redeploy container, then say
  "Ambiente Wohnen und Innenhofüberdachung einschalten" / "ausschalten" —
  both entities must switch in ONE turn (trace should show 2 ha_action
  spans). Regression trace: 1f01c7feff2e411e. Lesson: Athenaeum
  ha-agenthub live-debugging/multi-action-dropped-by-single-action-contract-trace-2026-09-28.
- Review hotfix: REST service-response envelope, WS lock deadlocks, hidden-entity leak, blocking index refresh · priority: P1 · area: core
  Outcome: calendar/todo reads work over REST, WS client never self-deadlocks, registry events keep hidden entities filtered, admin index refresh runs off the loop.
  Passed: regression tests + full container suite (3310 passed). Needs user verification on the live instance: ask a calendar question ("what's on my calendar today"), read a todo list, hide an entity in HA and confirm hidden entities stay unmatchable, click "Refresh entity index" and confirm voice stays responsive.
  Phase 2 also done (full suite 3330 passed): streaming usage trailer, aside/[FOLLOWUP] stream filter, A2A invalid-params, visibility cache race, logs `since` 400, WS origins refresh. Live check: a personality-mediated reply with a follow-up question must not speak "(...)" or "FOLLOWUP"; token usage appears in analytics for streamed turns.
  Shipped in v2.5.1 (https://github.com/mainzerp/ha-agenthub/releases/tag/v2.5.1). Phase 3 (docs drift) done. Left as is by decision: MCP add-server returns 201 on failed connect.

## Done

- Own entity names under HA 2026.11 naming · priority: P1 · area: entity-resolution
  Outcome: an entity with an own name (registry `name`, else the integration's `original_name`, as HA's
  `entity_name()`) is matched, listed and spoken by it when HA's `friendly_name` is exactly "device name + own
  name"; a collision guard keeps HA's names when own names would clash in a domain; changed names delete the
  entity's cache rows (`entity_name_changed`). Audit plan DEV-19, stage 1 (Decisions 2026-11-06 N1, 2026-11-07).
  Shipped in v3.17.0 and v3.17.1 (e649469). Live match preview: 28 of 28 formerly device-prefixed entities
  resolve by their own name.
  Verified by user on the live instance (2026-11-07): names and voice replies without device prefix.

- Timers: history of finished timers in the dashboard · priority: P2 · area: timer
  Outcome: `/dashboard/timers` has a History section listing timers and alarms that rang, were missed or were
  cancelled within the last 30 days; older rows are purged at startup and at most every 6 h on scheduling.
  Backed by `GET /api/admin/timers/history`.
  Verified by user on the live instance (2026-11-01): History section on `/dashboard/timers` works.

- Timer and alarm ring sounds · priority: P2 · area: agents
  Outcome: timers play a three-chime sound (about 6 s) and alarms their own
  four-beep sound (about 7.5 s) before the spoken announcement, as the
  satellite's pre-announce sound (media-player fallback: chime). Files live in
  `dashboard/static/sounds/` (`scripts/gen_ring_sounds.py`). Active only with
  `sound_base_url` set in the notification profile; otherwise the satellite's
  own announce sound stays.
  Verified by user on the live instance (2026-11-01): timer and alarm sounds play on the Echo Show 8 and the message follows.

- Music: play_media deadline, media_stop, unavailable players · priority: P1 · area: agents
  Outcome: `music_assistant.play_media` is cut off after 6 s (it blocks while
  Music Assistant resolves a source); the executor then polls the player for
  2 s more and reports "still loading, not started yet, may still start"
  unless a different item is playing, instead of the dispatch timeout and a
  vague "sent" answer. Live finding (trace 944c22ece2214b62, "Spiel Taylor
  Swift"): the call took slightly over 6 s, the failure was spoken, the music
  started right after; hence the grace period and the neutral wording.
  music-agent is also declared `expected_latency="high"` so the interim
  filler is spoken while Music Assistant loads (trace 1531fb428c6c4acb: no
  filler was sent, the notice came after 9.7 s). Filler needs `filler.enabled`.
  Also: `media_stop` action (a "stop" request no longer ends in a pause
  offer) and a command to an `unavailable` player is refused with "is
  unavailable right now" instead of "sent" (trace e6e90987c0654e78).
  Trigger: trace 7ba480540f6944ae (Spotify rate limit / librespot audio key
  errors made every Spotify play fail after 60-80 s; RPR1 radio on the same
  Echo plays in 1.6 s).
  Verified by user on the live instance (2026-11-01): music starts without a false failure, the slow-start notice and the filler work. `media_stop` ("stop" while playing) was not tested separately.

## Idea Bank

- Distributed HTTP-based A2A transport · priority: P3 · area: a2a
- Supervisor add-on packaging with managed ingress · priority: P3 · area: packaging
- Plugin marketplace / discovery UI · priority: P3 · area: plugins
- Occupancy-aware routing for area-sensitive targeting · priority: P3 · area: routing
- AI-powered automation suggestions · priority: idea · area: agents
- Natural-language dashboard creation · priority: idea · area: dashboard
- Security-agent sentinel mode (deferred — needs trigger contract + UI) · priority: P3 · area: agents
- Camera/vision analysis (snapshot via ai_task attachments) · priority: idea · area: agents
- Proactive event-driven notifications via assist_satellite announce/start_conversation · priority: idea · area: agents
- Floors and labels as targets; direct script execution · priority: idea · area: entity
- Per-user permissions and undo for the last action · priority: idea · area: agents
- Stream agent deltas into HA's ChatLog (streaming TTS; less need for filler) · priority: idea · area: integration
- Intent-accuracy regression harness (home-assistant-datasets / synthetic-home) · priority: idea · area: core
- MCP Streamable HTTP transport (SSE only today) · priority: idea · area: mcp
- Dashboard backup/restore and scheduled backups · priority: idea · area: dashboard
- LLM cost and token tracking per agent/model · priority: idea · area: llm
- Dashboard JS/CSS linting via standalone Biome pre-commit hook · priority: idea · area: dashboard
  Scope: `container/app/dashboard/static/` minus `vendor/` (3 JS files ~750
  lines, 24 CSS files ~2,800 lines); no package.json, no agent rule files.
  Inline `<script>` in Jinja2 templates (~3,250 lines) stays uncovered.
  Must keep CSS variable names stable (docs/style-guide.md). Ultracite
  rejected 2026-10-10: Node toolchain + writes TS/React rules into AGENTS.md.
