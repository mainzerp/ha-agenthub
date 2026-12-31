# Architecture

## System Overview

HA-AgentHub is a two-component system for natural language smart home control:

1. **Docker Container** -- The AI backend running FastAPI with multi-agent orchestration, a two-tier cache, hybrid entity matching, MCP tool integration, and a plugin system.
2. **HA Custom Integration** -- A Home Assistant bridge (`custom_components/ha_agenthub/`) that forwards most turns to the container and streams responses back to Home Assistant's conversation system. Optionally it adds an STT wrapper entity that tees voice-turn audio to the container for speaker identification.

A second, optional ingress is the **OpenAI-compatible API** (`GET /v1/models`, `POST /v1/chat/completions`) for chat clients such as Open WebUI. It converts each chat turn into the same orchestrator A2A request as `POST /api/conversation` (trace source `openai`), answers Open WebUI background tasks with stubs without dispatching, and maps Open WebUI users to Home Assistant users via `external_user_mappings`.

All configuration, secrets, and state are stored in SQLite. sqlite-vec provides vector storage for entity embeddings; the routing and action caches are stored in SQLite with SHA-256 exact hash matching. No configuration files are used at runtime -- everything is managed through the setup wizard and admin dashboard.

## Component Diagram

```
+--------------------------------------------------+
|  Home Assistant                                   |
|  +--------------------------------------------+  |
|  |  ha_agenthub custom integration            |  |
|  |  (conversation agent -- HA bridge)         |  |
|  |                                            |  |
|  +---------------------+----------------------+  |
+-------------------------|-------------------------+
                          | REST / SSE / WebSocket
                          v
+--------------------------------------------------+
|  Docker Container (FastAPI)                       |
|                                                   |
|  +----------------------------------------------+ |
|  | Setup Wizard / Admin Dashboard               | |
|  +----------------------------------------------+ |
|  | API Layer (conversation, /v1 OpenAI, admin)  | |
|  +----------------------------------------------+ |
|  | Middleware (auth, tracing, CSRF, headers)     | |
|  +---+------------------------------------------+ |
|      |                                            |
|  +---v---+   +----------+   +-----------+        |
|  | Orch. |-->| A2A      |-->| Specialist|        |
|  | Agent  |  | Dispatch |   | Agents    |        |
|  +---+---+   +----------+   +-----------+        |
|      |                                            |
|  +---v-----------+   +----------+                 |
|  | Two-Tier Cache|   | Entity   |                 |
|  | (routing +    |   | Matcher  |                 |
|  |  action)      |   | (4 sig.) |                 |
|  +---------------+   +----------+                 |
|                                                   |
|  +---------------+   +----------+  +----------+  |
|  | MCP Tool Mgr  |   | Plugin   |  | LLM      |  |
|  | (stdio/SSE)   |   | System   |  | Client   |  |
|  +---------------+   +----------+  +----------+  |
|                                                   |
|  +----------------------------------------------+ |
|  | SQLite (config, secrets, history, analytics) | |
|  +----------------------------------------------+ |
|  | sqlite-vec (entity index embeddings)         | |
|  +----------------------------------------------+ |
+--------------------------------------------------+
```

## A2A Protocol

Agents communicate via an in-process Agent-to-Agent (A2A) message boundary:

- **Registry** -- Maintains agent cards describing each agent's ID, name, description, skills, and endpoint. The current implementation keeps the registry in `app/a2a/registry.py`, with agent cards and handler instances stored in-memory.
- **Dispatcher** -- Routes A2A task dispatches to agents by card and intent (`app/a2a/dispatcher.py`). `message/send` returns the raw agent result on success and raises a `RuntimeError` on failure: `A2ADispatchError` (with a JSON-RPC `code`) for an unknown method or invalid params, a transport `RuntimeError` for agent failures (an agent timeout in `InProcessTransport.send` re-raises `TimeoutError` unchanged). Error messages are generic; validation details are only logged. `message/stream` reports the same failures as a single `done` chunk with an `error` string. The `agent/discover` and `agent/list` management methods return JSON-RPC envelopes.
- **Transport** -- `InProcessTransport` invokes agent handlers directly with async function calls (`handler.handle_task`, `handler.handle_task_stream`) within the container (`app/a2a/transport.py`). The transport abstraction allows for future HTTP-based transport. Only handler classes in `_ALLOWED_INTERNAL_HA_SCOPE` run inside `allow_internal_ha_service_calls`, the scope that permits internal HA service calls.
- **Default stream wrapper** -- Agents without token streaming yield one final chunk from `handle_task()`. It carries `speech`, `action_executed`, `voice_followup`, `directive`/`reason`, and, when set, `error` (the error code string, as in the non-streaming response), `metadata` and `actions_executed` (list of dicts).

Each agent publishes an **Agent Card** containing its ID, capabilities, and supported intents. The orchestrator uses these cards to make routing decisions.

### Agent Inventory

Fourteen specialized domain agents are reachable from intent classification:
`light`, `climate`, `media`, `music`, `cover`, `vacuum`, `scene`, `timer`,
`automation`, `security`, `presence`, `calendar`, `lists`, and `send` (delivery
to phones, satellites, and notify targets). A `general-agent` fallback handles
general questions and unroutable requests.

The general agent also answers questions about HA-AgentHub itself. It always
runs the LLM tool loop (`call_llm_with_mcp_tools[_stream]`), even with no MCP
tools assigned, because it carries a built-in in-process tool,
`agenthub_self_info` (`app/agents/self_info.py`):

- topic `overview` -- product summary, version, registered agents (agent card
  id, name, description, skills; internal-only agents skipped), loaded plugins
  (name, version, description), and MCP server names with connection state.
  No entities, settings values, URLs, commands, or credentials.
- topic `docs` -- lexical (BM25 plus heading bonus) search over the user docs
  bundled at `app/knowledge/` (copies of `docs/user-guide.md`,
  `docs/configuration.md`, `docs/troubleshooting.md`, `README.md`, written by
  `scripts/sync_self_docs.py`; `--check` runs in `scripts/ci.py`). Results are
  labeled `file > heading path` and capped at about 6000 characters.

Local tools are passed as `local_tools` to the shared executor in
`app/agents/tool_calling.py`: they run in-process, their results use the same
8000-character cut, a local name shadows an MCP tool of the same name (one
warning per agent and name), and calls are traced as `mcp_tool_call` spans with
`server_name: "local"` and `local: true`. Custom (DB-defined) agents do not get
this tool.

Domain-specific write contracts:

- **Automation config changes** -- `create_automation`, `update_automation`, and `delete_automation` are two-turn: the executor validates the change (every referenced entity must exist in the entity index and be visible to `automation-agent`; services must be on the allow-list in `automation_executor._SERVICE_ALLOWLIST`; device/area/floor/label targets and templated entity or service names are rejected), stores it in `automation_confirmation.confirmation_store` (in memory, keyed by `conversation_id`, 5-minute TTL), and asks for confirmation with a voice follow-up. When a later turn reaches the automation agent while a proposal is pending, the agent LLM classifies the answer (confirm/decline/modify/unrelated, prompt `automation_confirm.txt`); only a confirmation writes to HA. Updates patch the config fetched from HA and abort if it changed before confirmation. Enable, disable, and trigger execute immediately.
- **Calendar** -- reads use `calendar.get_events` across the user's visible default calendars (or all visible calendars). Update and delete read event uids from `GET /api/calendars/<entity_id>` (`HARestClient.get_calendar_event_details`), send the `calendar/event/update` / `calendar/event/delete` WebSocket commands (`HARestClient.send_ws_command`), and verify by re-reading.
- **Lists** -- visibility always applies; an unnamed list resolves only when exactly one list is visible, and ambiguous item matches ask instead of acting.
- Calendar, lists, and automation config results are `cacheable=False`, so these writes never enter the action cache.

Read-only presence contract (`presence-agent`, `app/agents/presence_executor.py`, DB-gated, seeded disabled):

- `list_presence` (no entity) reads `get_states`, keeps the `person.*` states visible to `presence-agent` (trackers are never counted, a person aggregates them) and answers with the home count, the names at home, the names away (a named zone as `Name (zone Work)`) and the names with an unknown state.
- `query_presence` resolves one `person.*` or `device_tracker.*` entity through `resolve_and_validate_entity` (person preferred on ties) and answers home, not home, or the zone name. An unknown and a hidden name get the same answer ("I could not find a person named ..."); the agent sets `_clarify_on_not_found = False`, so no device clarification question follows.
- Only the state is spoken (English template, localized like other executor templates); coordinates and other tracker attributes are never read into the speech. No service is called and every result is `cacheable=False`.

Internal A2A-registered helper agents: filler-agent and rewrite-agent. The mediation pass is baked into the orchestrator agent. The AI-task helpers `vision-agent` and `task-formatter` are LLM config rows only (`TASK_HELPER_AGENTS`, part of `INTERNAL_ONLY_AGENTS`): never registered as A2A agents and never routing targets (see [AI task flow](#ai-task-flow)). Runtime services and utility modules (not A2A agents) include language detection, input sanitization, cancel-speech detection, notification dispatch, timer scheduling, and alarm monitoring.

Custom agents created through the admin API are also registered as A2A
agents with IDs shaped as `custom-{name}`. Their prompt, model config,
MCP tool assignments, enabled state, and entity visibility rules are
synchronized from SQLite before registration so the orchestrator can
route to them through the same dispatcher boundary as built-in agents.

## Request Flow

1. User speaks a command in Home Assistant (e.g., "turn on the bedroom light").
2. The HA custom integration sends the text to the container via `POST /api/conversation` (or SSE/WebSocket).
3. The API layer authenticates the request (Bearer token) and builds an A2A task dispatch targeting the orchestrator.
4. **Orchestrator agent** receives the request. In the prelude it first checks the **action cache** (exact SHA-256 hash match); a valid hit replays the stored HA command and skips the rest (see [Two-Tier Cache](#two-tier-cache)). Otherwise:
   a. Checks the **routing cache** -- if an identical request was recently routed, reuses the cached routing decision (exact SHA-256 hash match, or a semantic match).
   b. If cache miss, calls the LLM for **intent classification** to select the target agent.
   c. Condenses the task description, preserving entity names.
   d. Dispatches via A2A to the selected specialist agent.
5. **Specialist agent** (e.g., light-agent) receives the task:
   a. Uses keyword recall and the deterministic resolver (see [Entity Matching](#entity-matching)) to resolve "bedroom light" to `light.bedroom_main`.
   b. Calls the HA REST API (`ha_client/rest.py`) to execute `light/turn_on`.
   c. Verifies the resulting state (`call_service_with_verification` in `app/agents/action_executor.py`) and returns a response with speech text and action details.
6. After dispatch the orchestrator stores the new result in the **action cache** and the routing decision in the **routing cache**, unless the turn is not cacheable.
   Sensitive actions (unlock, alarm arm/disarm, opening a garage door, gate or door) are held for an explicit approval instead of running in step 5; see [Sensitive-Action Approval](#sensitive-action-approval).
7. The response flows back through the API layer to the HA integration, which speaks it to the user.

Domain-agent result rules (`app/agents/actionable.py`, `app/agents/action_executor.py`):

- **Verification outcome:** within the verify window (`state_verify.ws_timeout_sec` + `state_verify.poll_max_sec`, about 2.5 s by default) the observed post-call state is classified as:
  - `reached`: the target, or an equivalent terminal state (`off`/`standby`/`docked`/`paused` for an expected `idle`, `standby` for `off`, `docked` for `returning`). Spoken as done. A media `pause` issued while the player was `playing` also accepts `idle` (Alexa players settle there; `playing` stays not reached): the executor passes `accepted_states` to `call_service_with_verification`, and the WS waiter and the poll resolve on the target or any accepted state, so the wait ends early.
  - `in_progress`: a transitional state (`opening`, `closing`, `locking`, `unlocking`, `arming`, `disarming`, `pending`, `buffering`, `starting`). `success=True`, spoken as in progress. For `open_cover` and `close_cover`, a matching direction of travel can end the WebSocket or polling wait early. Movement alone leaves `verified=False`.
  - `mismatch`: a known fault state (`jammed`, `problem`, `error`, `fault`). Also any non-target state that differs from the pre-call `previous_state` (the light, climate, cover, security, media, music and vacuum executors pass the state they read for their no-op check, via `executor_state_check.verification_previous_state`; groups and `unknown`/`unavailable` pre-call states are not compared), e.g. an alarm that moves `disarmed` -> `triggered` after an arm call; or any non-target state with the opt-in `strict=True`. The result is `success=False` with a `StateVerificationError`, so executors report a failure; `failure_speech` names the observed state in plain words ("Sorry, lock failed: Front Door reports jammed.") and never includes exception text.
  - `unverified`: nothing observed, a non-target state that may still be the pre-call state of a device that reports late (Zigbee, cloud), or a plausible intermediate state on the way to the target even when it differs from `previous_state` (`_INTERMEDIATE_STATES_BY_TARGET`: e.g. a vacuum reporting `idle`/`returning` after start, `idle` after return to base, a player reporting `on`/`idle`/`standby` before `playing`, a cover reporting `stopped`, a panel reporting `disarmed` while switching arm modes, or any other HVAC mode during a mode change). `success=True`, but the agent speaks hedged wording ("I sent the command to X, but it has not confirmed the new state yet.") and marks the action `cacheable=False`. The agent collects the outcomes per executor call, so this works without executor changes; the hedge replaces the executor speech, and executors that hedge themselves use the same `unverified_speech`, so the user hears one hedge. Actions without an expected state (toggle, fan speed, volume) keep their intent wording.
- **Pre-call checks:** the music and light executors read the pre-call state first. An `unavailable` player or light is not called and not awaited: `success=False`, `cacheable=False`, "<name> is unavailable right now." (`executor_state_check.unavailable_result`). A media or music `pause`/`stop` on an `idle`/`off`/`standby` single player (groups run the verified path) still sends the command once, but without a state waiter or poll (`wait_for_state=False`), because polling integrations such as Alexa Media Player report stale `idle`; the result is `success=True`, `noop=True`, `cacheable=False` with "Nothing is playing on <name>.", or the normal failure speech when the call fails. A `pause` on a `paused` player sends nothing ("<name> is already paused.").
- **Trace targets** -- each live `ha_action` span keeps the model's `entity` label separate from the executor's `entity_id`. An approved batch records one span per attempted service call after the visibility check. A cached replay uses the stored entity ID in `entity`. Trace detail projects those spans into `action_targets` without registry lookups or service data. Held and blocked calls are excluded.
- **Confirmation sentence:** an action block may carry an optional `confirmation` (one short sentence in the user's language describing the state after success; device prompts ask for it instead of prose after the JSON, and the non-English language directive names its language). The LLM writes it before execution, so `ActionableAgent._apply_confirmation` replaces the executor speech with it only when the result succeeded without `noop`/`error`/`directive`/`voice_followup`, the action is not a toggle, the last verification record for the result's entity is `reached`, and `_plausible_confirmation` passes: flattened to one line, 1-160 characters, no `?`, braces, brackets, backticks, `http` or newlines, no value of a sensitive parameter, and every number group (digits only, so `4.000` = `4000`, `50,5` = `50.5`) equal to an action parameter, the `entity` label or the device's friendly name. Otherwise the template or hedge stays; a bad or missing confirmation never rejects the block. `TaskResult.metadata["speech_source"]` (also on the streaming final chunk's `metadata`) is `confirmation`, `template`, `llm` (parse-miss prose, LLM not-found clarification) or `mixed` (multi-action turn with different sources; the dropped-actions sentence counts as `template`). The `ha_action` span records `speech_source`, the redacted `confirmation` (max 200 characters, excluded from `action_params`) and `confirmation_rejected_reason` (`not_success`, `toggle`, `no_record`, `not_reached`, `invalid_text`, `too_long`, `sensitive`, `number_mismatch`).
- **Action cap:** `parse_actions` keeps at most `_MAX_ACTIONS_PER_TURN` (8) distinct action blocks per agent turn (the light prompt asks the user to narrow down above that). Blocks beyond the cap are not executed; the merged speech says how many were skipped and `metadata.actions_dropped` records the count.
- **Invalid action objects:** when the agent LLM emits an action object that fails validation (e.g. `"entity": null`), the surrounding prose is never spoken (it may claim success). The agent returns a deterministic clarification with `voice_followup=True` and `metadata.parse_miss = "invalid_action"`.
- **Satellite area:** keyword recall ranks entities in the satellite's area (`TaskContext.area_id`) first among equal scores, keeps them recallable in large domains, and does not flag a tie as ambiguous when exactly one tied candidate is in that area. Every agent prompt receives the satellite area name as context for "here" / "this room".
- **Untrusted prompt data:** entity friendly names and states, last-entity names, the pending clarifying question and stored memory text are flattened, length-bounded and wrapped in `[UNTRUSTED_DATA_START]` / `[UNTRUSTED_DATA_END]` before they enter a system prompt.
- **Secret redaction:** alarm/lock codes, PINs, passwords and tokens in action parameters are redacted (`app/security/redaction.py`) before they reach trace spans, the stored raw LLM response and logs. The service call still receives them verbatim.
- **LLM timeouts:** domain agents call the LLM with `retry_on_timeout=False`, so a provider timeout returns `llm_error` at once instead of a retry that would outlive the dispatch budget after the HA action ran. The call gets a deadline from the remaining dispatch budget (`agent.dispatch_timeout.<agent_id>`, else the card `timeout_sec`, capped by `a2a.max_dispatch_timeout`, minus 0.5 s, at least 1 s; minus the time the task already spent), which also clamps the provider timeout; without a resolvable budget the call is unbounded. Transient provider errors are still retried once within that deadline (see [LLM provider errors](#dispatch-failures-and-timeouts)); they fail before any action is parsed or executed.

**Satellite countdowns.** The timer LLM selects an action and can name a satellite. The container resolves the target device, defaulting to the origin. `timer_executor/_native_target.py` requires one visible, available Assist satellite and timer list linked to that HA device. Without an eligible list the scheduler handles new countdowns. Alarms, notifications, delayed actions, sleep timers and snoozes stay internal.

- `_native.py` calls `timer_list.create_timer` directly and requires the list's returned `timer_id`. An uncertain write ends the request without replay or scheduler fallback.
- For a device, active and paused HA timers and scheduler rows with that `origin_device_id` share one selection by label or original duration. Ambiguous changes ask for clarification. Native changes use the ID from `get_timers` and verify the resulting list. The admin timer API continues to manage scheduler rows.
- `stop_timer_ringing` checks dedicated visible ESPHome controls on that device, presses only while the sensor is on and checks for off. No media command is issued.
- The LLM supplies one explicit destination in `parameters`. `target_satellite` names a device. For plain countdowns, `target_area` matches an HA area name or ID after normalization. A room change requires exactly one visible satellite and that device must be online. `timer_scope: "all"` is accepted only for `list_timers` and `query_timer`.
- `_destinations.py` checks the current registry and timer-agent visibility. `_multi_read.py` combines a single scheduler read restricted by origin device with active and paused native timers. Up to three devices are queried concurrently with a 2.5-second read budget including queue time. `metadata.timer_summary` records device and match counts, missing sources and partial results. The reply returns to the requesting device.

When an internal scheduler alarm fires with `briefing=true`, the
background path stays orchestrator-owned: the scheduler emits an
`alarm_notification` event, the orchestrator dispatches through the
ClassificationEngine, CacheOrchestrator, DispatchManager, and
ConversationManager, and the wake briefing composer gathers weather/news
through A2A plus calendar/sensor facts through HA REST before overriding
the spoken alarm text. This keeps the cross-agent boundary narrow and
avoids direct peer-agent imports from the wake briefing module.

### AI Task Flow

`POST /api/ai_task` (`app/api/routes/ai_task.py`, contract in
[API Reference](api-reference.md#post-apiai_task)) serves the HA bridge's
AI-task entity (`ai_task.generate_data`). The trace source is `ai_task`
(`TracingMiddleware`).

1. **Validation** -- the body is streamed with a byte counter (48 MiB cap,
   `413`). JSON parsing, the `AiTaskRequest` model, the `structure`
   JSON-schema check (`jsonschema` `check_schema`, type `object`) and base64
   decoding of the attachments run in a worker thread (`asyncio.to_thread`);
   the request model's base64 copies are dropped after decoding. Invalid
   input returns `400`. Task name and instructions are sanitized once
   (`prepare_user_text`) and the sanitized text feeds the vision step, the
   orchestrator and the formatter. The request source is always `ai_task`,
   independent of the trace source.
2. **Vision pre-step** (only with attachments; `app/agents/task_vision.py`)
   -- one `complete()` call with the `vision-agent` config row and
   OpenAI-style content parts (`text` plus `image_url` data URLs), prompt
   `vision.txt`. Before the call, `litellm.supports_vision(model)` is
   checked: a model litellm knows as non-vision returns `502` naming the
   model and the setting; a model missing from litellm's model map is tried
   (the provider decides). A disabled `vision-agent` row or a failed call
   returns `502`. The `task_vision` span records `model`,
   `attachment_count`, `vision_support` and `latency_ms` (no content). Image
   bytes are never logged, traced, stored or placed into A2A envelopes.
3. **Orchestrator turn** -- the description is appended to the instructions
   inside `[UNTRUSTED_DATA_START]` / `[UNTRUSTED_DATA_END]` and also set on
   `TaskContext.attachment_description` (copied onto every dispatch context;
   the general agent adds it to its system prompt as an untrusted block,
   because condensation may drop it from the dispatched task). The text is
   sanitized with an 8500-character bound instead of the 500-character turn
   limit and dispatched as a non-streaming `message/send` turn with source
   `ai_task`: normal classification, routing and device actions (devices
   may be switched). The classifier prompt carries a context line for
   stateless sources (`STATELESS_TASK_HINT`, slot `{task_source_hint}` of
   `orchestrator.txt`, passed as `stateless_task` to
   `ClassificationEngine.classify`): the message is an automation task that
   expects a text result, to be routed to a device agent only when it asks
   to act on or read a device. The LLM carries explicit output constraints
   such as count, length, format and tone into the condensed task. The general
   agent aims for one concise sentence for a single quip unless instructed
   otherwise. No post-processing truncates a detailed response. The hint cannot
   leak into the routing cache because these turns never read or write it.
   A domain agent that answers with a clarifying question (its result sets
   `voice_followup`, no successful action, not an error) cannot be answered
   by an automation: `DefaultDispatchStrategy` re-dispatches the original
   task text once to the general agent through the normal A2A dispatch and
   returns that answer as the result (`routed_to` is `general-agent`). The
   `stateless_clarification_redispatch` span records the original agent
   (`from_agent`) and `redispatch_ok`; a failed or empty re-dispatch keeps
   the original result, and a general-agent turn is never re-dispatched (no
   loop). Only the single-agent, non-sequential branch re-dispatches;
   multi-intent and sequential-send turns do not.
   Source `ai_task` (`STATELESS_TASK_SOURCES`) skips the
   action/routing cache read and write, filler, voice follow-up,
   personality mediation, calendar reminder injection, the organic closing
   question, pending clarifying questions (neither consumed nor set) and
   conversation history / session memory storage. The session-memory search
   is skipped too (the `memory_retrieval` span records `skipped` with
   `skip_reason` `stateless_task`), and a task routed to the general agent
   gets the `general_ai_task.txt` prompt addendum: the instruction is a
   one-shot generation task whose reply is the deliverable, so wording such as
   "always" is never read as a request to change the assistant's behavior.
   Multi-agent results are
   joined line by line instead of the merge LLM call, followed by one line
   naming every agent that did not complete (unreachable and skipped intents). Canned errors and
   English executor templates are still localized. The orchestrator returns
   the result text before Markdown stripping as `task_text`. A turn whose
   result carries `error` (canned failure, all agents failed) returns `502`
   with the error text; the formatter does not run.
4. **Timer directive** -- a delegation directive (timer handled by HA's
   built-in agent) cannot be honored inside a task; the route returns `200`
   with a fixed text saying so.
5. **Formatter** (only with `structure`; `app/agents/task_formatter.py`) --
   one `complete()` call with the `task-formatter` config row (prompt
   `task-formatter.txt`) carrying the task name, instructions, the result
   text (untrusted block), whether an action was executed and the schema,
   with `response_format={"type": "json_object"}` (sent with
   `drop_params=True`; a provider that rejects it is retried once without
   it). The answer is parsed (code fences stripped) and validated with the
   schema's `jsonschema` validator (Draft 2020-12 default); an invalid answer
   gets one repair call that includes the validation error. A second failure,
   a disabled row or a failed call returns `502`. The `task_format` span
   records `model`, `attempts`, `valid` and `latency_ms`. Without
   `structure`, `data` is the result text.

### Send Agent and Sequential Dispatch

A delivery turn ("send Anna the message: I am running late") is
classified as two lines: a content-producing agent first, `send-agent`
second. The orchestrator runs them in sequence; a `send-agent`-only
classification is repaired or rejected by the classifier. When several
content agents are classified, every content leg runs (concurrently) and
their replies are joined in classification order into one message body:

- **Content contract:** the content agent runs in sequential-send mode.
  Its prompt states that the reply is used verbatim as the message body
  and delivery happens elsewhere (no refusal), that dictated message
  text is returned exactly, without meta commentary, and that it replies
  with only `[[NO_CONTENT]]` when it cannot produce content.
- **Skip rule:** an empty content reply from any leg (`parse_error`),
  or a content error, partial failure, or reply containing the sentinel
  in any leg
  (`content_unavailable`; case-insensitive, extra or missing brackets
  and markdown escapes such as `\[\[NO\_CONTENT\]\]` tolerated, the
  underscore required), ends the turn with a fallback speech;
  `send-agent` is not dispatched.
- **Target resolution.** `send-agent` checks the full target with
  `find_by_name` against the configured `send_device_mappings` display names.
  Only an exact mapping without satellite candidates goes directly to delivery.
  Otherwise `find_in_text` can supply a mapping candidate when the exact match
  is missing. The audience LLM chooses between available satellites and the
  mapping. Delivery to a mapping requires the validated `mapping` scope with
  empty include and exclude lists. Invalid selections stop delivery.
  `find_in_text` scans the target text for configured names at word boundaries.
  The scan normalizes Unicode-aware on both sides (casefold, accents
  stripped, apostrophes dropped, other punctuation as separators), so
  non-Latin names match only themselves. A shorter name contained in
  the longest match ("Laura" in "Laura Handy") yields the longest; a
  second, separate name ("from Patric to Anna") or two devices tying
  for the longest match resolve to not found.
- **Formatting and delivery:** an LLM pass (`send.txt`) formats the
  body for the channel; short plain messages stay unchanged and the
  formatter never answers or acts on the content. Delivery calls
  `notify.*` (phones) or `tts.speak` on the mapped `media_player`
  entity (satellites, engine from the `tts.engine` setting). Text sent
  to `notify.*` -- by the send agent and by timer/alarm push
  notifications -- passes `app/util/ha_template.neutralize_ha_template`
  first, so `{{ }}` / `{% %}` / `{# #}` in user or LLM text is never
  rendered as a Home Assistant template.
- **Speech:** `send-agent` error speeches and the orchestrator's
  sequential-send fallbacks are localized (English default, German).
  The "no matching send device" speech does not repeat the target text;
  the `app.agents.send` logger records it at info level.

Multi-intent turns ("close the blinds and tell me how warm it got
in the bedroom today") are dispatched in parallel, one A2A task per
classified agent, and the replies are merged by the mediation LLM.
At most 5 intents are dispatched per turn (`MAX_PARALLEL_INTENTS` in
`pipeline_strategies.py`, highest confidence first); intents over the
cap are not executed and the merged reply tells the user so. Per-action
domain filtering in the executors ensures, for example, that a
`camera_turn_on` step cannot land on a same-named `lock` or `switch`
entity.

A dismissal in the same utterance as actions ("turn on the light, no,
forget it") is treated as a retraction: the classifier prompt asks for
a lone `cancel-interaction` line, and the sanitizer drops every other
intent when `cancel-interaction` appears next to them, so nothing is
executed.

### Dispatch Failures and Timeouts

Every agent dispatch has a per-agent time budget (`a2a.default_timeout`,
agent `timeout_sec`, capped by `a2a.max_dispatch_timeout`). Streaming
dispatches enforce it on the reads of the agent stream, never across a
frame handed to the client.

- **LLM provider errors:** every LLM client path (`app/llm/client.py`:
  `complete`, `complete_stream`, `complete_with_tools`,
  `complete_with_tools_stream`) retries a transient provider error once
  after about 0.3-0.5 s, independent of `retry_on_timeout`.
  - Transient: litellm `RateLimitError`, `ServiceUnavailableError`,
    `InternalServerError`, `BadGatewayError`, the openai
    `RateLimitError`/`InternalServerError`, network failures (httpx
    network and protocol errors, aiohttp connection errors, openai
    `APIConnectionError`), and any other error with status 429, 500, 502,
    503, 504 or 529. litellm `APIConnectionError` (its catch-all for
    unmapped errors, status hardcoded to 500) is transient only when its
    `__cause__`/`__context__` chain holds such a network failure; its
    status alone does not count. Permanent errors (authentication,
    permission, bad request, not found, context window, content policy,
    budget) fail at once; timeouts keep the `retry_on_timeout` policy.
  - Budget: with a call deadline the retry needs at least 1 s left after
    the backoff, and the retried attempt's provider timeout is clamped to
    the remaining budget. Without a deadline only a fast failure (attempt
    under 1 s) is retried. A `Retry-After` hint up to 2 s raises the
    backoff to the hint; a longer hint means no retry.
  - Streamed calls (mediation included) retry only before the first
    content token.
  - Observability: each retry logs a WARNING `Transient LLM provider
    error for agent=... model=...: <Class> status=<code>; retry 1/1 in
    X.XXs`; a skipped retry logs `Transient LLM provider error
    <Class>(<status>) not retried: <reason>`. The `llm_provider_call` span
    records `retry_count`, `retried_error`, `attempts`, `backoff_ms` and
    `total_ms`; its latency, TTFT, TPS and the token-usage record describe
    the successful attempt only (field list: `docs/api-reference.md`).
  - Provider SDK retries are off: every LiteLLM call in `app/llm/client.py` passes
    `max_retries=0` (`_PROVIDER_SDK_MAX_RETRIES`), so the OpenAI SDK client
    behind OpenAI-compatible providers does not retry on its own (default 2,
    ignoring the deadline and the `Retry-After` cap) and all retries are the
    visible, deadline-aware ones of this module.
  - Limits are module constants (`_LLM_TRANSIENT_*`), not settings. When
    both attempts fail the agent returns its `llm_error` fallback.
- **Fallback:** a dispatch that times out, raises, or (streaming) ends
  with an error frame before any text is re-sent once to `general-agent`
  as a non-streaming task; if that fails too, the turn speaks a canned
  line.
- **Double-execution guard:** every HA write entry point of the HA client
  (`HARestClient.call_service` and its WebSocket fallback,
  `HAWebSocketClient.call_service`, `send_ws_command`, `fire_event`,
  automation config save/delete) flags a per-dispatch marker
  (`app/ha_client/action_marker.py`, a ContextVar) right before the
  request goes out, so every executor is covered. Read-only calls
  (`get*`, `search*`, `browse*`, `list*` services or commands) do
  not flag it. When the marker is set, a failed dispatch is NOT re-sent
  to the fallback agent; the turn answers that the command was sent but
  could not be confirmed.
- **Streaming timeout:** a timed-out stream is finalized like any other
  turn (turn stored, trace written, served routing-cache entry
  invalidated). When agent tokens were already relayed, the partial
  answer stands and nothing is appended. When only a canned line goes
  out, a clarifying question popped by the turn is re-armed.
- **Language:** canned error, timeout and status lines (dispatch
  failures, all agents failed, classification errors) are English in
  code and rendered in the turn language by the mediation LLM
  (`prompts/localize.txt`, bounded call); English is the fallback when
  that call fails. Error turns go through personality mediation like
  any other turn.
- **Template speech:** a single-agent result whose
  `metadata["speech_source"]` is `template` or `mixed` (English executor
  template) is localized the same way in a non-English turn when no
  personality mediation runs (`confirmation`, `llm` or a missing key
  are spoken as-is). Streaming holds such a one-shot final chunk back
  from the token relay and sends the localized text as the terminal
  frame's `mediated_speech`; tokens already relayed are never replaced.
  The `return` span records `speech_source` and `speech_localized`.
- **Unconfirmed actions:** a single-agent result with
  `metadata["verify_outcome"] == "unverified"` (set by
  `ActionableAgent._apply_verification_outcome`; a multi-action result
  carries it when any action is unconfirmed) skips personality mediation
  in blocking and streaming turns, so the hedge is never rephrased into a
  success claim. The speech is only localized in a non-English turn (a
  pending reminder is appended unmediated). The `return` span records
  `mediation_skipped: "verify_unconfirmed"`.
- **Mediation prompt rules** (`prompts/mediate.txt`, `prompts/merge.txt`):
  reported outcomes and hedges (unconfirmed, pending, in progress, failed;
  in a merge this covers an unconfirmed action of any agent) are kept, and the
  assistant speaks in the first person, never by a name or in the third
  person. Follow-up questions: see Voice Follow-Up Questions.

### Filler / In-Stream Preamble

When `filler.enabled` is `true`, the request source is not text-only
(`FILLER_EXEMPT_SOURCES` in `app/models/agent.py`: `openai`, `ai_task`), and the
orchestrator's first useful
token takes longer than `filler.threshold_ms`, the filler agent
generates one short interim sentence, emitted as a `filler_push` frame
on the SSE/WS streams.

- Content (`prompts/filler.txt`): a neutral wait phrase of a few words. It
  must not repeat, quote or paraphrase the request, name its subject,
  device or action, promise an outcome or read as a command: it is spoken
  before the result is known, directly in front of the answer.

- Timing: with `filler.speculative_start` (default `true`) streaming
  turns start the filler generation in the prelude, after the
  action-cache check and language detection, in parallel with
  classification and without a target agent (generic filler). After
  routing the task is reused only for a high-latency target
  (`expected_latency == "high"`: general-agent and music-agent;
  single-agent or sequential-send);
  otherwise it is discarded. With the setting off generation starts at
  dispatch. The threshold is measured from request start either way:
  the filler is pushed as soon as routing confirms an eligible target
  and `filler.threshold_ms` has passed (no extra head start for the
  agent), unless the agent's first chunk arrives first. The
  non-streaming path never generates a filler. On a single-slot local
  LLM backend shared by classifier and filler model the speculative
  call queues against classification; turn the setting off there.
- Validation: the generated text is dropped (no filler is spoken) when it
  has more than 15 words (`MAX_FILLER_WORDS`), more than one sentence, or a
  label prefix (a word ending in a colon among the first three words, for
  example "Short answer: ..."). The check is language-agnostic
  (`app/agents/filler.py::filler_rejection_reason`) and covers the
  speculative and the dispatch-time generation alike.
- When the agent wins the single-agent race, the orchestrator cancels the
  filler immediately. A ready token can be relayed while cancellation runs.
  Stream cleanup waits for the filler and closes the agent reader. The
  per-turn slot in `_handle_task_stream_impl` also drains unused speculative
  work on early exits, multi-agent turns, errors and client cancellation.
- Trace: `filler_generate` covers the real generation window (task
  start to completion) with `speculative`, `threshold_ms`, `was_sent`
  and `filler_text`. An unsent filler records `was_sent=false`,
  `cancelled` (the generation was still running and was cut off) and
  `cancel_reason`, the discard reason: `target_not_eligible`,
  `multi_agent`, `noise`, `cancel_interaction`, a prelude exit type, or
  `agent_first` (finished, but the agent answered first). A filler dropped
  by validation records `rejected_reason` (`too_long`, `multi_sentence`,
  `label_prefix`) and `rejected_text` with `was_sent=false` and
  `cancel_reason="rejected"`. `filler_send` is a zero-length span at push
  time.

The HA integration prepends the filler to the assistant
message as an in-stream preamble (the first chat-log content delta), so
on HA >= 2025.7 with a streaming TTS engine it is spoken early while
the real reply continues to generate. HA starts streaming TTS only after
more than 60 characters of assistant text (`STREAM_RESPONSE_CHARS`), so
the bridge pads the filler delta with trailing whitespace past that
threshold; otherwise a short filler would wait for the answer. The final
result speech is filler prefix + answer (unpadded), so chat-log content
and spoken text agree.

### Conversation History Scope

`ConversationManager` keeps the last `general.conversation_context_turns`
exchanges per conversation, device, request user and speaker profile for
30 minutes in memory. Migration 61 adds `conversations.history_scope`, the
JSON pair of request user and profile. History and entity hints require the
same device and pair on DB reload. Short-term context excludes legacy rows
with no scope. Admin history still includes them and groups all devices by
the public conversation ID.

- **Identity.** `OrchestratorAgent._run_pipeline` binds the owner during each
  turn or stream step. Before reading approvals, questions, cache or history,
  the foreground prelude allows up to 200 ms within `voice.speaker_id.wait_ms`
  for a pending speaker match. If the lookup is still pending at the deadline,
  a unique per-turn scope replaces the owner pair. Session memory skips both
  search and indexing. A later match is diagnostic only. The same isolation
  covers automation confirmations. The transport, speaker lookup and
  enrollment keep the original conversation ID. Voice grants no permissions.
- **Unknown speakers.** Missing IDs only match missing IDs. Two unidentified
  speakers sharing the same conversation, device and account remain
  indistinguishable. They cannot read an identified speaker's local history.
- **Session memory.** With `memory.scope=user`, both ranked matches and
  continuations also check the owner pair. Unidentified speakers require
  the same device. A device-free account can recall its own legacy device-free
  rows. Explicit `global` mode still shares session memory across users.
- **Freshness.** The classifier adds the previous-agent hint only when the
  newest turn is at most `TURN_FRESH_SECONDS` (120 s) old or a clarifying
  question is pending; turns without `ts` count as fresh. Older history is
  still sent but marked as background information, and the
  `classify.conversation_turns` span records `history_fresh`. RULE 3 of
  `prompts/orchestrator.txt` classifies a self-contained final message on
  its own and uses history only to resolve explicit references.

### Cross-device topics

- `SpeakerTopics` keeps up to one completed HA voice exchange per identified
  profile for five minutes in process memory (128 profiles, 300 characters per
  side). It uses the original agent answer before mediation. Eligible sources
  are a general conversation without an action or a successful single weather
  read. Open questions, failures and device actions are excluded.
- On a live classification, the same identified speaker can resume a topic on
  another device or in a new HA session on the same device. The latter requires
  two known, distinct conversation IDs and no turns in the destination session.
  HA user IDs must match or both be absent. Conflicting linked accounts,
  missing identification, fresh local history and pending clarifications prevent
  transfer. Identification uses the existing bounded speaker peek. No voice
  match grants permissions.
- The classifier alone receives the prior exchange. `prompts/speaker_topic.txt`
  asks it to mark a continuation with `[TOPIC]` and produce a self-contained
  task. After a successful continuation, that task replaces the question in
  the next topic hint so a second room change retains the subject even when
  the answer omits it. Local history keeps the user's original wording.
  A marked result must be a single general or climate request. For the
  latter the executor permits only weather reads. The destination keeps its
  own conversation, entity hints and approvals. Marked turns skip shared cache
  writes. Existing action and routing hits still take precedence.

### Satellite device context

- The HA bridge shares an in-flight turn for up to 250 ms when caller-supplied
  conversation ID, trimmed text, device ID and HA user ID match. Missing IDs
  match only other missing IDs. See [conversation scope](#conversation-history-scope).
- The container caches device links for visible `assist_satellite` and
  `media_player` entities during the regular HA entity registry refresh.
  Named timer targets reuse the cached device ID when present. Announcement
  delivery uses a unique link per domain on the originating device, then the
  existing room fallback. The timer agent's visibility rules apply at delivery.
- Each registry snapshot indexes visible entity IDs by device on first use.
  Registry invalidation or expiry discards the cached links for targeting.
  Without a usable snapshot the named timer lookup uses HA's template helper.
- Concurrent misses for the same registry key share one read per HA client.
  Independent keys can load in parallel. Cancelling the last waiter cancels
  the read. Invalidation makes pending readers retry against the current
  cache. After a failed refresh, async registry getters can return their last
  successful result. Synchronous playback lookups require a fresh snapshot.
- The in-memory device directory supplies the originating room without an HA
  request. A newer refresh or replacement supersedes pending device and area
  reads so a late result cannot undo a room change.
- Announcement routing checks the latest indexed HA state. It skips unavailable
  satellites and media players and skips satellites that explicitly lack
  `ANNOUNCE`. Missing state or feature information still permits an attempt.
  Area selection applies the same checks to each visible candidate. Follow-up
  detection remains independent of announcement support.
- Assist satellite feature flags are runtime metadata. State changes update
  them without re-embedding entities or adding a per-turn HA status request.
- Media and music agents use `agents/playback_defaults.py` for requests from
  a registered Assist satellite. A cold registry gets one refresh attempt.
  Candidate recall retains visible local players and annotates the listening
  device, room, playback state and Music Assistant relationships. Registry
  links use device membership, source entity ID or a unique ESPHome MAC.
- The domain LLM interprets the request and chooses an `entity_id` or asks a
  question. `prompts/satellite_playback.txt` describes explicit destinations,
  active playback, local music and voice volume. The orchestrator preserves
  pronouns and omitted targets. No additional model call chooses the player.
- For library playback, recall keeps the visible Music Assistant counterpart
  of a named physical speaker even while it is idle in another room.
  `music_player_mirrors` uses a single visible registry source or a manual
  `linked_player` with one visible native player on a registered satellite.
  The music LLM chooses the destination. The executor does not rewrite it or
  push a separate display update.
- For current music questions the existing music LLM selects an exact player
  and `query_music_state` with `parameters.detail` set to `track` (title and
  artist), `title` or `artist`. It treats a group or a linked pair as one
  session and prefers local playback over the default destination for new
  music. The executor checks the candidate and visibility before one fresh
  state read. Only playing or paused tracks supply metadata. No action or
  track data is cached for replay. Omitting `detail` keeps full player status.
- For `transfer_queue`, `music-agent` retains visible playing Music Assistant
  players in recall, including sources outside the requesting room. The same
  LLM selects `parameters.source_player` and the destination `entity_id`.
  The executor validates both IDs against the candidates, visibility and HA
  integration, then checks current states in parallel. It calls
  `music_assistant.transfer_queue` once with explicit source and autoplay.
  Confirmation requires playback at the destination and an inactive source.
  Transfers are excluded from action caching.
- `music-agent` treats a known synchronized group as one source. The entity
  index retains HA's leader-first `group_members` as runtime metadata. Only
  visible candidates can appear by ID in group labels. The LLM selects the
  leader (`entity_id`) and the new followers (`parameters.group_members`).
  `join` requires active playback. `group_players` also permits an idle leader
  for explicit group creation. Both call `media_player.join` once after
  validating all requested players, current states and grouping support.
  The leader must report the existing and new members and retain any active
  playback. `unjoin` calls `media_player.unjoin` on one follower and checks
  its membership. The action cache rejects both services on write and replay.
- `get_area_registry` also caches the HA floor name and area label names.
  The music agent keeps visible Music Assistant players with these facts in
  recall even when the request names no individual room. The existing LLM
  interprets the floor or room group and selects explicit player IDs. No
  floor or label selector is passed to HA.
- `play_media` with `parameters.group_members` creates a new group of
  unoccupied players, verifies membership, then sends one playback command
  to the leader. Confirmation requires both playback and the requested
  membership. A playback failure leaves the group in place. The combined
  action is never cached.
- A unique agent-visible ESPHome Assistant Volume number on the originating
  device joins the candidate list for volume actions only. The executor checks
  the selected ID against that control and rechecks visibility before writing.
  A shared volume uses the normal player. Rejected controls never redirect a write.
- Per-satellite settings live in `satellite_profiles` (migration 59): one JSON
  profile per HA device ID, validated by `models/satellite_profile.py`
  (`SatelliteProfile`, unknown stored keys ignored). `SatelliteProfileRepository`
  loads every row once into process memory and updates that copy on each write,
  so the voice path reads profiles without database I/O. A corrupt row reads as
  an empty profile.
- `timer_escalation` opts a source device into one reminder per continuous native timer ring. `TimerEscalationMonitor` filters the existing HA state stream by the dedicated ESPHome sensor identity. Only an observed `off` to `on` transition with a timestamp starts a wait. The monitor cancels on stop, removal, unknown state or shutdown. It never restores pending waits after a restart.
- Before delivery the monitor checks the saved profile, notification TTS, current device links and timer-agent visibility, the same `on` interval (`last_changed`), and an idle target with announcement support. It attempts `assist_satellite.announce` once on that device. The source keeps ringing independently. There is no player fallback or voice follow-up.
- Player profile fields only add candidate facts the agent may see. A hidden player
  is never labelled and the LLM still chooses the target. A failed profile
  read drops only the profile facts, not the other defaults.
  - `linked_player` marks a player that plays through the satellite's speaker
    (for Music Assistant universal player IDs that no registry link resolves).
    It gets `linked to listening device`, plus `mirror of <own player>` when
    the device has exactly one visible player, instead of automatic source
    facts, and stays in recall.
  - `preferred_player` gets `preferred for music` first in its label and
    stays in recall.
- Satellite player actions bypass action caching. Existing `media_player`
  entries are skipped for satellite requests and for unknown device links.
  Routing cache lookups remain independent.
- The registry parse also records why a visible Music Assistant player has no
  HA counterpart (`EntityRegistryInfo.media_player_link_issues`). Only
  `GET /api/admin/satellites` and the Satellites dashboard page read it; the
  voice path does not. That endpoint reuses the cached registry and the cached
  profiles and adds one state read and one trace query per page load.

### Visual responses

- For a single forecast day the climate prompt gives the model local dates and
  weekdays. When the model supplies `parameters.date` (`YYYY-MM-DD`), the
  executor selects that day in the home timezone before limiting the periods
  for speech and display. An unavailable day never falls back to another day.
- A single successful `query_weather_forecast` can carry `visual_response` in
  internal `TaskResult.metadata`. The climate executor projects up to seven
  periods from the same forecast used for speech. `WeatherForecast` contains
  no display target or controls. No extra model or HA request is needed.
- Both streaming and non-streaming turns pass validated data to the orchestrator
  at finalization. Public replies, speech and cache entries stay independent
  of the display payload.
- `DisplayDelivery` accepts only foreground HA turns with a valid originating
  registry device ID. It never infers the target from an area or conversation.
  An adapter must verify display support on that exact device or skip delivery.
- No display adapter is installed by default. An optional `app.state.display_adapter`
  runs asynchronously with a two-second timeout. New submissions cancel pending
  delivery on the same device. Missing support and delivery errors leave speech intact.

### Voice Follow-Up Questions

When a turn ends in a clarifying question (entity not found, ambiguous
recall, deterministic disambiguation), the container sets
`voice_followup=True` on the terminal response (never for the text-only
sources in `VOICE_FOLLOWUP_EXEMPT_SOURCES`: `openai`, `ai_task`; the pending
question below is still recorded for `openai`, never for `ai_task`). The HA integration maps
that to `ConversationResult(continue_conversation=True)` **in the same
turn** on every response path (WS token stream, mediated done,
single-burst done, REST) -- HA core keeps the chat session (same
`conversation_id`) and ESPHome satellites re-listen natively after TTS.
The answer must come from the same [conversation and device](#conversation-history-scope).
The classify stage injects the stored history plus a
previous-agent hint and condenses the short answer against the pending
question. A turn by another identified speaker drops the open question,
the recent entities and the other speaker's turns (`turn_scope` span).
The container also records the pending question itself
(in-memory, 300 s TTL, single-shot) with the asking agent or agents
before deciding whether to reopen the microphone. This includes text
turns and turns with voice enrollment active. Noise and retryable canned
replies restore the question and its choices with a fresh 300 s TTL.
The answering turn bypasses action-cache replay and the routing cache.
The classifier gets a merge hint for a self-contained task. A tied
candidate block asks the agent to choose and act if an answer fits.

On single-agent device clarifications, optional A2A metadata
`followup_choices` carries complete friendly names from visible recall
that occur in the agent question. The orchestrator matches them again in
the final speech. It keeps two to fifteen distinct labels in spoken order
with the pending question. Repeated matches or too few names leave only
the question text. These hints carry no entity IDs or execution authority.
The existing classifier call receives the question as untrusted data.
It also receives `offered_choices` for a registered, pinnable asking
agent when labels are available. The prompt asks the model to compare
similar sounds, use the spoken question for ordinals and seek clarification
when several options fit. The `classify.conversation_turns` span records
`offered_choice_count` (zero without hints) for pending questions.
Entity validation still runs on the answering turn.

While a question is open, the prompt first asks whether the message is a
complete request of its own. Such a request goes to its own agent with
its own action, even when the question offered other devices. Content the
question asked for, such as a reminder text, stays an answer.

The classification LLM prefixes an answer with `[ANSWER]` to pin it
to the asking agent. The orchestrator dispatches it with
`context.pending_question` and `context.is_followup` set. Without the
marker the turn is classified normally. If no asking agent remains among
the targets, the orchestrator drops the follow-up context. Comma-joined
multi-agent askers, `send-agent`, internal-only and pseudo agents are never pinned.

On every response path the integration sends the HA chat
session id (`chat_log.conversation_id`; HA assigns a fresh ULID when the
caller sent none and replaces unknown non-ULID ids) to the container and
places the same id into the `ConversationResult`; the container's own
`conversation_id` is a container-internal correlation key only and is
never forwarded to HA (HA core regenerates unknown-but-valid ULIDs, which
would silently break session continuity).

Personality mediation and the multi-agent merge may add a closing
question only when the turn's organic follow-up roll won
(`OrchestratorAgent._roll_organic_followup`:
`orchestrator.organic_followup_enabled` and `_probability`, source `ha`,
no error, no armed enrollment). Only then does the prompt
(`{organic_followup_hint}` in `mediate.txt` and `merge.txt`, filled by
`app/agents/mediation.py::organic_followup_hint`) teach the
`[FOLLOWUP]` tag, and only then does a mediated or merged tag count as a
follow-up (pending question and `voice_followup`): blocking
(`MediationService.mediate_response`, `_finalize_single_agent_response`),
streamed, and merge (`MediationService.merge_responses`,
`DefaultFinalizationStrategy`, which gets the roll as
`roll_organic_followup`). Otherwise the prompt forbids added questions,
offers and suggestions, and a tag is stripped from the spoken text but
ignored. A question in an agent response itself keeps its follow-up
through the agent's own `voice_followup` flag.

The effective flag is decided in one helper,
`app/agents/followup.py::resolve_voice_followup`, called by the
single-agent funnel (`_finalize_post_mediation`, reached by blocking,
streaming and sequential-send turns) and the multi-agent merge
(`DefaultFinalizationStrategy`), and by the approval-answer turn
(`app/agents/approval.py::_finish`); action-cache replays, cancel and noise
turns never request a follow-up. While a voice-profile enrollment is
armed and speaker identification is enabled
(`app/voice/service.py::enrollment_active`, in-memory state of the
existing speaker service; the TTL-cached enabled setting is read only
while armed), follow-ups are suppressed for every turn: the result
carries `voice_followup=false` (a follow-up turn starts without wake word
right after TTS and would record the assistant's voice as a sample), and
`_roll_organic_followup` (used by mediation and the multi-agent merge) drops a won organic follow-up roll so
mediation is not asked for a closing question. A clarifying question is
still spoken and recorded as the pending question. A suppression records
`followup_suppressed: "enrollment"` on the `return` span (when present)
and the root span. Without a speaker service, or with speaker
identification disabled, nothing is suppressed. Satellite voice turns
whose `/ws/voice` session started while enrollment was armed never reach
these paths: they get a fixed reply without follow-up (see Enrollment
turns under Speaker Identification); the suppression covers the
remaining turns while armed (e.g. voice turns without the STT tee).

### HA Bridge Transport

- One shared `/ws/conversation` socket. While idle, a background reader
  keeps it serviced: aiohttp answers the container's pings only inside
  `receive()`, and a container-side close detaches the socket and requests
  a reconnect.
- A turn takes the socket out of shared use before the request write. A
  failed or cancelled send closes the socket. After a clean done frame the
  bridge immediately reuses the socket if the idle slot and connection lock
  are free. Otherwise it closes the spare socket in the background. Entity
  removal waits for outstanding closes.
- The container answers every received message with frames ending in one
  terminal (`done=True`) frame, including a terminal error frame
  (`error: "Internal error"`) when dispatch raises or the stream ends
  without a done frame. Frames after the done frame are never sent.
- A close before the turn's first frame counts as not delivered and the
  turn is retried over `POST /api/conversation`. A failure after the first
  frame is not retried (the action may have run); the user hears a
  dropped-connection message, or a timeout message when the configured
  response timeout expires.
- The per-IP WebSocket limit is checked before the handshake completes, so
  an over-limit connect fails and the bridge uses REST.
- The REST fallback uses the same response timeout (`ws_receive_timeout`,
  default 120 s). Requests over 500 characters are answered locally.
  Raw container error strings are never spoken; they are logged with the
  trace id.

### Speaker Identification (Voice Turns)

Optional; off by default (`voice.speaker_id.enabled`). Flow:

1. The Assist pipeline uses the bridge's **HA-AgentHub STT** entity
   (`custom_components/ha_agenthub/stt.py`, created when the integration
   option `stt_entity_id` is set). It forwards the audio stream to the
   selected inner STT entity and returns its transcript unchanged.
2. For 16-bit mono PCM turns with a chat session, `voice_tee.py` copies
   each chunk into a bounded buffer and a background task streams it to
   the container's `WS /ws/voice`, keyed by the HA chat-session id
   (`chat_session.current_session`), followed by `end` with the
   transcript length when the inner STT succeeded with a non-empty
   transcript, otherwise `abort`. Connect failures, overflow (the turn
   is aborted) and timeouts are swallowed: STT never waits for or
   depends on the container.
3. The container registers the `conversation_id` in an in-memory turn
   store (`app/voice/turn_store.py`: single-use entries, 120 s TTL, 256
   entries, newest session per id wins) at `start`; an entry registered
   while an enrollment is armed is marked as an enrollment turn (fixed
   at `start`, so the final sample's commit, which disarms the
   enrollment, never unmarks it). At analysis it
   first trims the outer silence of the turn with the sherpa-onnx Silero
   VAD (`app/voice/vad.py`, worker thread): the embedded region runs from
   the first to the last detected speech, padded by 0.2 s on each side
   (clamped to the buffer), so leading and trailing silence never shapes
   the embedding. Pauses inside the utterance are kept: joining the speech
   segments destabilized same-speaker embeddings. The duration rules
   (`min_duration_s`, `min_enroll_duration_s`) apply first to the raw turn
   length (shorter turns skip VAD and embedding) and then to the detected
   speech seconds (`speech_s`, the summed speech segments without pauses
   or padding). When the VAD is not loaded yet or fails, the
   whole buffer is used and the result says `vad=false` (also for audio
   that is not 16 kHz); an empty speech buffer is never embedded
   (`too_short` / `no_speech`). A data-directory VAD model that fails to
   load is deleted so the next attempt re-downloads it. VAD never fails
   or delays a turn. It then computes an ERes2Net speaker embedding of the
   speech with sherpa-onnx in a worker thread
   (`app/voice/speaker_engine.py`) and cosine-matches it against
   per-profile centroids (mean of L2-normalized samples of the current
   model). `identified` needs score >= `threshold` and a lead of
   `margin` over the second-best profile; otherwise the result is
   `unknown` and names no one. Both models (`app/voice/model.py`) ship in
   the image under `/opt/models/speaker` or are downloaded once into
   `/data/models/speaker` (size and SHA-256 verified). A voice turn never
   waits for a model (re)load: a changed `num_threads` is applied by a
   background reload while the loaded extractor keeps serving (kept on
   failure). Samples carry the model id; after a model change
   `app/voice/reembed.py` embeds the stored (already trimmed) audio of
   every recorded turn linked to a sample again, stores it as a new
   current-model sample of the same profile and moves the turn's link
   to it: once in a background task after the startup warm-up (feature
   enabled) and on `POST /api/admin/voice/reembed`, one run at a time.
   While an enrollment is armed, the speech embedding passes a sample
   guard (`check_enrollment_sample` in `app/voice/profiles.py`) before it
   may be stored. The enrollment declares the speaker, so a sample whose
   own score does not lead the closest other profile by at least
   `margin * 0.5` -- including another profile scoring higher -- or a
   first sample that would be identified as another profile is stored
   with the warning `closer_to_other` (`warning_name`, `warning_score`
   on the result; `warnings`, `last_warning` on the armed enrollment),
   never rejected for it. Once the profile has at
   least two accepted samples of the current model (from the third
   sample on), a sample whose score against the centroid of all accepted
   samples is below `enroll_min_similarity` is rejected
   (`rejected_inconsistent`); against a single sample this rule would
   anchor the enrollment on one unchecked first sample. Too little speech is
   `rejected_too_short`. Rejected samples are not stored, do not count
   toward the requested sample count and are recorded on the armed
   enrollment (`rejected`, `last_rejection`). When the sample that
   reaches the target count is committed and the profile has at least
   four current-model samples, the session's worst sample by
   leave-one-out score (`find_session_outlier`) is deleted when it is
   below `enroll_min_similarity`, and the session stays armed for one
   more sample (original expiry; at most three replacements per
   session, `replaced`, `last_replaced`). Only samples of the current
   session are candidates. Every result carries the
   diagnostics `speech_s`, `vad`, `scores` (all profiles, best first)
   and, for `identified`, `second_name` / `second_score`. A rejection is
   carried like a pending sample and counted only when `end` confirms
   the turn. While the VAD is `pending` (not started or loading) an
   enrollment turn answers `unavailable` / `vad_not_ready`; when it
   `failed`, samples are stored untrimmed with `speech_s` NULL
   (flagged pre-VAD). The dashboard ring buffer
   (`SpeakerTurnStore.record_recent`) keeps them, without audio or
   embeddings.
   **Recorded turns** (opt-in `voice.speaker_id.keep_audio`,
   `app/voice/recordings.py`): an identification turn that produced an
   embedding (`identified` / `unknown`; while no profile exists the turn
   is embedded for the recording alone and recorded as `no_profiles`,
   result unchanged; never an enrollment turn: the session passes
   `record=False` for turns marked at `start`) is recorded
   in a background task (`spawn`) after the analysis, so it never delays
   the result: the VAD-trimmed PCM that was embedded is written as a
   16 kHz mono WAV to `<data dir>/voice_turns/<id>.wav` (worker thread,
   atomic rename), then a `voice_turns` row stores the result, the
   embedding and the model (migration 53). The uuid4 hex id is known up
   front and travels in the turn-store result as `voice_turn_id` (never
   sent on `/ws/voice`). The store task re-reads `enabled` and
   `keep_audio` before writing. A failed write is logged and leaves no
   file or row behind. Only turns confirmed by `end` stay: `abort`, a
   disconnect, an idle timeout or a protocol error after the analysis
   call `SpeakerIdService.discard_recording`, which waits for the store
   task and deletes the row and the file. A committed enrollment sample
   is recorded the same way, but only at `commit_enrollment`: with
   `keep_audio` the VAD-trimmed PCM travels in `PendingEnrollment` from
   the analysis to the commit, and the background task writes a row with
   status `enrolled` whose `assigned_*` columns link the new sample (in
   the same INSERT only while that sample still exists, since the
   session outlier review may delete it first). Rejected and unconfirmed
   enrollment turns never reach the commit and record nothing.
4. The conversation turn for the same `conversation_id` (the bridge sends
   the same chat-session id) starts a speaker lookup in the orchestrator
   prelude (`PendingSpeakerLookup`) before any pending action or history read.
   The [conversation scope](#conversation-history-scope) uses an early peek.
   The lookup can continue in the background for tracing (hard cap 5 s).
   At dispatch the turn waits at most the remainder of `voice.speaker_id.wait_ms`
   from lookup start and cancels an unfinished lookup (`timeout`).
   Only a timely `identified` result provides `TaskContext.speaker` to agents.
   Only agents that opt in with `_receives_speaker_context = True`
   (`GeneralAgent`, `TimerAgent`) get the prompt line
   `Speaker: "<name>" (identified by voice recognition; ...)` (name sanitized
   as untrusted text; it tells the agent to use the name naturally, not to
   mention voice recognition or any uncertainty unless asked how it knows,
   and never to treat it as authorization), or `User: "<name>" (the Home Assistant user making
   this request)` when the request's HA user resolved to a person (see
   Requesting person below). Device/domain agents (security included),
   lists, calendar and custom/plugin agents never see either line. Every consumed entry records a
   `speaker_id` trace span at dispatch (`status`, `profile_id`, `score`,
   `margin`, `duration_s` (raw turn), `speech_s`, `vad`, `scores`,
   `second_name`, `second_score`, `waited_ms` = time blocked at dispatch,
   `lookup_ms` = lookup start to result, `compute_ms`, `latency_ms`,
   `speaker_name` and the profile's linked `speaker_ha_user_id` when
   identified). When the consumed result carries a `voice_turn_id`,
   the lookup sets that row's `trace_id` in the background (after the
   recording's insert finished); turns whose entry is never consumed
   (lookup `timeout`, cache replay, early exit) keep `trace_id` NULL; the
   admin list then falls back to the first `trace_summary` row of the same
   `conversation_id` created from 5 s before to 60 s after the recording
   that no other recorded turn is linked to (`trace_match`
   `time_window`), and joins its `user_input` as the transcript. An early prelude exit cancels the
   lookup and removes the entry. An action-cache replay discards the
   entry. A turn with an attached speaker writes an action-cache row only
   when its text names every executed entity, otherwise only the routing
   row (see [Two-Tier Cache](#two-tier-cache), **Not stored**).
   The [speaker comparison](user-guide.md#compare-speaker-identification-across-devices)
   counts the latest valid orchestrator `speaker_id` outcome per HA trace,
   joined to its device by `trace_id` only. It never uses the recording
   timestamp fallback. A match counts even if it missed the early identity
   deadline. The comparison runs only on admin request.
5. **Enrollment turns.** When the conversation turn's entry is marked as
   an enrollment turn (`is_enrollment_turn`), the orchestrator prelude
   exits first (`_exit_type="enrollment"`, `app/agents/enrollment_turn.py`),
   right after resolving `conversation_id` and before device origin,
   approval, cache replay, language detection, filler, speaker lookup,
   memory and classification. It waits at most 3 s
   (`ENROLLMENT_RESULT_WAIT_S`) for the sample result, consumes the
   entry and answers with a fixed reply keyed by the request language
   (English fallback): `OK` for an accepted sample or no result in
   time, `Not saved` / `Nicht gespeichert` when the sample was not taken
   (guard rejection, too little speech, engine or VAD not ready, error).
   No agent runs; the turn has no cache lookup or store, no
   conversation-turn or memory write, no filler, no mediation, no voice
   follow-up and no trace: `SpanCollector.discard()` drops every span
   (the WebSocket `ws_turn` and middleware root spans included) and no
   trace summary is created. The prelude logs one INFO line per such
   turn (conversation id, outcome, status, reason). Typed, API and
   AI-task turns have no marked entry and are processed normally.

Wake-word-only turns. When `voice.wake_words` is set and the utterance of
`/api/conversation`, `/api/conversation/stream` or `/ws/conversation`
consists of nothing but a configured wake phrase plus whitespace and
punctuation (`app/security/user_input.py::match_wake_word_only`; only the
configured phrases count, no variants), the route sets
`TaskContext.wake_word_only` and records the root-span attribute
`wake_word_only`. The orchestrator prelude then finalizes the turn as noise
(`_finalize_noise_turn`) before approval, cache lookup, speaker lookup,
memory and classification: no classify or other LLM span, routing agent
`noise`, root-span `noise_reason="wake_word_only"`, empty speech and the same
frames as an LLM noise verdict (no stored turn, no voice follow-up). A
pending approval or clarifying question stays armed.

Personalization identity (`app/agents/personalization.py`):
`personalization_user_id(context)` returns the request's `user_id`
(source `ha`), else the `ha_user_id` linked to an identified speaker
(source `voice`), else none. An identified speaker linked to a
different HA user than the request's `user_id` is ignored entirely
(`identified_speaker`): no name, sender, prompt line or mediation line,
so all personalization follows the request user. It selects whose data
shapes a reply:

- **Requesting person** -- on the cache-miss path the prelude resolves the
  request's `user_id` to the `person.*` entity whose `attributes.user_id`
  matches (`app/ha_client/persons.py`, `PersonDirectory`), concurrently
  with memory search and classification, and joins it with the speaker
  lookup before dispatch (bounded by 1.5 s; a slower fetch keeps filling
  the cache in the background). The map comes from one `get_states` call
  and is served for 300 s; after that the previous map still answers at
  once while one background refresh runs. A `state_changed` event that
  adds, removes, renames or relinks a person, and a WebSocket reconnect,
  invalidate it: the old map is never served again and the next lookup
  waits (bounded) for a fresh fetch. A failed fetch keeps serving a map
  that was never invalidated, otherwise returns no person, and is retried
  no sooner than 30 s later. Refresh tasks are cancelled at shutdown. The
  result is
  stored on `TaskContext.requester_person` / `requester_name` (copied to
  every dispatched context). No match (or no `friendly_name`) means no
  name. `requester_identity(context)` returns the person name (source
  `ha`), else the identified speaker's name (source `voice`), else none:
  the HA user wins over any voice match. A turn without `user_id` behaves
  exactly as before.

- **Session memory** -- the search and `index_turn` use it. When the
  request has no `user_id` and a speaker lookup is pending, the memory
  search starts once the lookup resolves
  (`PendingSpeakerLookup.wait_ha_user_id`, bounded by the same
  `wait_ms` budget that dispatch waits for anyway); otherwise it starts
  at once as before. `conversations.user_id` stays the request user
  (audit); `store_turn(memory_user_id=...)` carries the memory identity.
  One conversation id (a shared satellite) can hold turns of several
  people, so the continuation turns copied from the top match are
  filtered by `memory.scope` like the matches themselves.
- **Calendar** -- the calendar agent and reminder injection resolve the
  calendar user mapping from it (person entity with that `user_id`), so
  a recognized speaker gets their default calendars and reminders.
  The optional wording call has an 800 ms budget per reminder. An empty or
  late result uses the existing fallback text without waiting for the
  one-second empty-response retry. Eligibility and delivery offsets still
  apply to all enabled reminders.
  Order for source `ha`: request user, spoken self-identification
  ("this is X"), default user. For source `voice` the spoken
  self-identification wins over the unverified voice match. Calendar
  visibility filtering is unchanged.
- **Send agent** -- the sanitized requesting-person name (person name,
  else speaker name) fills `{sender_name}` in
  `prompts/send.txt` (the message is written from the sender's
  perspective; TTS adds a short attribution) and the notify title
  becomes "Message from <name>" (localized; `HA-AgentHub` when unknown).
- **Mediation** -- single-agent mediation (blocking and streamed) and the
  multi-agent merge add the line `User (Home Assistant account):
  "<name>"` for a resolved person, else `Speaker (recognized by voice,
  unverified): "<name>"`, to the user content, so personality replies may
  address the user by name.
- **Caches** -- the action cache never stores mediated speech (which can
  address the user by name), only the original agent speech. Agents that
  receive the requester / speaker prompt line (`_receives_speaker_context`,
  looked up via the agent registry, so plugin and custom agents count too)
  never write an action-cache row, whether or not a name is known; their
  routing row holds no speech and is still written.

Trace: the root span carries `identity_source` (`ha` | `voice` | `none`,
refined after the speaker join) and, when the request's HA user resolved
to a person, `requester_person` (entity id) and `requester_name`. The
trace summary row stores, at finalize, `user_name` (HA person name,
else identified voice speaker), `user_name_source` (the name's own source,
`ha` | `voice`) and `identity_source` (personalization source); an HA user
without a person entity plus a voice match yields a voice name with
`identity_source` `ha`. On the cache-miss path the name is the one the
prelude resolved. An action-cache replay runs no requester or speaker
lookup: it takes the HA person name only from an already cached person map
(`PersonDirectory.lookup_cached`, never waits; a cold map starts a
background refresh and the row stays unnamed), and voice-only replays
never get a name. The `memory_retrieval` span records the identity source,
`search_user_id` and `scope` of its search plus a bounded `memories`
list (see Session Memory). `user_id`, `speaker_ha_user_id`,
`search_user_id`, `conversation_id` and `matched_conversation_id` are kept
verbatim by the trace sanitizer (HA user ids and `owui-<hex>` conversation
ids would otherwise be redacted as long hex tokens).

Action-cache replays are not personalized: the voice entry is discarded,
no speaker is attached, reminders resolve from the request user (else
the spoken self-identification or the default calendar user), and the
turn is indexed under the request user (anonymous without one).

Rules:

- The speaker and the requesting-person name are context only: they never
  set `user_id`, never change entity visibility and never authorize
  anything. The prompt line is
  opt-in per agent class so a voice match never reads like authorization
  to an action agent's LLM. The personalization identity is never used
  for visibility, authorization or audit records.
- While enrollment is armed (`app/voice/enrollment.py`, in memory, one
  profile at a time), qualifying turns are stored as samples instead of
  being identified -- only after the bridge confirms the turn with `end`
  (successful, non-empty transcript); `abort` or a disconnect discards it.
  The conversation side of such a turn gets only a fixed reply (step 5).
  A rejected sample is logged at INFO with the guard's scores (`own`,
  `best_other`, `lead`, speech seconds, `threshold`, `margin`,
  `min_similarity`); an accepted sample with a warning logs the warning
  with `own`, `best_other` and speech seconds.
- The voice path never waits for a model load: while the engine is not
  `ready`, turns report `unavailable` and a background warm-up starts.
- `/ws/voice` writes no connection-level trace. Audio is stored only for
  recorded turns (`voice.speaker_id.keep_audio`, off by default); the
  retention task (`app/bootstrap/_voice.py::run_recording_retention`,
  registered by `setup_voice`, one minute after startup and hourly, also while recording
  is off) deletes rows and files older than
  `voice.speaker_id.audio_retention_days` and WAV files without a row
  older than one hour (the file is written before its row).
- Assigning a recorded turn (`POST /api/admin/voice/turns/{id}/assign`)
  bypasses the enrollment state entirely: it runs
  `check_enrollment_sample` against the target profile, refuses a
  rejection (`rejected_inconsistent`) unless `force`, reports a
  `closer_to_other` warning without refusing, stores the stored embedding (re-embedded from
  the WAV when it was computed by another model) via `add_sample`,
  links the turn (`assigned_profile_id`, `assigned_sample_id`) and
  invalidates the centroid cache. Deleting that sample, resetting the
  profile's samples or deleting the profile unlinks the turn again
  (explicit updates in `VoiceProfileRepository`; the FKs with
  `ON DELETE SET NULL` are only a backstop). A profile deleted during the
  assignment (foreign-key error) or a turn deleted or assigned meanwhile
  removes the new sample again (404 or 409). Deleting a profile with
  `delete_recordings=true` deletes its identified and assigned turns.

### Mediation Streaming

When `orchestrator.mediation_streaming_enabled` is `true` (default) and
a personality is configured, single-agent streaming turns buffer the
agent tokens, then stream the mediation LLM output as token frames
(asides, `[FOLLOWUP]` and Markdown markers filtered incrementally;
a lone `*` between spaces is kept). The filter buffers the first ten
characters to allow recovery from a short failed generation. Longer plain
text goes out as soon as it is stable. Trailing whitespace, possible
Markdown markers, unresolved asides and possible `[FOLLOWUP]` suffixes
wait for disambiguation or a clean stream end.

Fallback depends on whether speech has reached the client.

- Nothing emitted yet: the reply is sent as `mediated_speech` on the
  terminal frame. A stall (no first token within
  `mediation.stream_first_token_timeout_sec`, default 15 s, or a token gap
  above `mediation.stream_idle_timeout_sec`, default 10 s) closes the
  provider stream and uses the deterministic fallback, the agent speech plus any reminder,
  with no second mediation LLM call. A stream error or empty/all-aside
  output after cleanup runs the blocking mediation path.
- Text already emitted: the turn is committed to the stream. No
  fallback text is appended and `mediated_speech` is omitted; on a
  mid-stream failure the original agent speech is stored and the
  dispatch span records `mediation_truncated: true`.

The terminal frame carries `mediated_speech` only when nothing was
streamed. The dispatch span records `mediation_streamed` (true only
when mediated text went out as tokens), `mediation_first_token_ms`, and
`mediation_fallback` (`stall_timeout`, `stream_error` or `empty_output`)
when nothing was streamed. Markdown markers are removed before
`[FOLLOWUP]` detection, so a wrapped tag (`**[FOLLOWUP]**`) is still
recognised.

Final speech goes through `sanitize.strip_markdown` (the HA bridge's
`_strip_markdown` is a lock-step twin, enforced by the corpus in
`container/tests/data/sanitize_corpus.txt`). Numbered-list markers are
removed only inside a real list -- two or more consecutive lines numbered
`1.`, `2.`, ... in order -- so dates such as `3. Oktober 2026` keep their
number; the streaming filter never removes them.

### Language Detection and Per-Agent Directive

The `language` setting (default `auto`) controls reply language.
When `auto`, the orchestrator detects the per-turn language from the
user input (`detect_user_language` in `app/agents/language_detect.py`, a
utility function, not an A2A agent), retries with the last user turns
when the text is too short, and falls back to the HA-provided `language`
field, then `en`. It injects an explicit
"respond in <language>" directive into the system prompt of the
downstream domain agent. Forcing an ISO code (`de`, `en`, ...)
bypasses detection and pins all replies.

### Per-Turn Tracing on `/ws/conversation`

`TracingMiddleware` skips connection-level traces for paths under
`/ws/conversation` and instead leaves a `ws_per_turn=True` marker on
the ASGI scope. The route handler mints a fresh `trace_id`,
`SpanCollector`, and root span per inbound message, hands the
collector to the orchestrator dispatch, and flushes a synthesised
`ws_turn` root span at the end of each turn. This avoids the
legacy bug where every per-turn duration was overwritten
with the entire connection lifetime.

Every orchestrator turn records the request `user_id` (Home Assistant
user id, `null` when unknown or unmapped) as a request attribute that is
merged into the root span metadata (`SpanCollector.set_request_attribute`);
trace redaction keeps a `user_id` value verbatim only when it is a string of
at most 128 characters from `[A-Za-z0-9_.:@-]` that matches neither the
API-key nor the bearer-token pattern; any other value is redacted like other
metadata. The trace detail
API returns it as `user_id`.

### WebSocket / Dispatch Hardening (v1.42.0)

Several hardening measures guard the WebSocket and A2A dispatch paths:

- **WebSocket origin validation** -- On `/ws/conversation` and `/ws/voice`
  the set `app.state.allowed_ws_origins` controls acceptable origins. A
  connection that sends an `Origin` header outside the set is rejected (an
  empty set rejects every such origin); a connection without an `Origin`
  header is not checked.
- **Per-IP connection limits** -- WebSocket connections are capped per client
  IP (5 on `/ws/conversation`, 8 on `/ws/voice`; rejected before the
  handshake completes), with hardened client-IP
  extraction that resists spoofed `X-Forwarded-For` values (`TRUSTED_PROXIES`
  accepts IPs and CIDR networks).
- **Per-agent dispatch timeout overrides** -- Settings shaped as
  `agent.dispatch_timeout.<agent_id>` override individual agent timeouts and are
  capped by the global `a2a.max_dispatch_timeout`.

### Recorder-History Tool

The `recorder_history` / `entity_history` actions of the light, climate,
cover, security and vacuum agents answer long-term history questions from
Home Assistant's recorder through
`app/ha_client/history_query.py::execute_recorder_history_query`. It is an
agent action, not an MCP tool. See `container/tests/test_recorder_history.py`
for the contract.

### Device Executors

The light, climate, cover, media, music, scene, security, and vacuum executors
share one contract:

- **Domains** -- each executor's `_ALLOWED_DOMAINS` is the source of truth; the `@agent` metadata (keyword recall) and the admin match-preview map (`AGENT_ALLOWED_DOMAINS`) must equal it. Write actions resolve within a per-action domain set through `resolve_and_validate_entity` (candidate gate, visibility, deterministic-first).
- **Per-domain services** -- climate maps each logical action onto the resolved entity's own domain (`fan.set_percentage`/`set_preset_mode`, `humidifier.set_humidity`, ...) and drops payload keys the target service does not accept.
- **No-op skip** -- only a parameterless action on a single entity already in the target state is skipped; non-empty service data and group entities (an `entity_id` member list) always run. Tilt actions are never skipped on the cover's position state.
- **Capabilities** -- when HA reports `supported_features` / `supported_color_modes`, an action the device cannot perform (cover position or tilt, media volume set/step/mute, dimming or color on on/off lights, parameters on switches) returns an honest "does not support" answer without a service call. Exception: `open_cover_tilt` / `close_cover_tilt` on a cover without OPEN_TILT / CLOSE_TILT but with SET_TILT_POSITION run as `set_cover_tilt_position` 100 / 0.
- **Relative changes** -- `brightness_step_pct` (native HA), `temperature_delta` (resolved against the current target), `volume_up`/`volume_down` (native HA), and `volume_delta` (resolved against the current volume). Unknown light parameters are rejected, not dropped.
- **Results** -- every executed write returns `executed_command` (`domain`, `service`, `entity_id`, `service_data`). Failure speech is generic; exception text and URLs are only logged.
- **Conditions** -- only the light executor evaluates the `condition` field; the other agents' prompts decline conditional requests instead of dropping the condition.
- **Streams on a player (media)** -- `play_camera` resolves the target `media_player` (the action's `entity`) and the camera (the name in `parameters.camera`, domain `camera` only) through `resolve_and_validate_entity`, then calls `camera.play_stream` on the camera with `{"media_player": <target>, "format": "hls"}`. `play_media` with a content id that exactly names a visible camera (entity_id, name or alias; no fuzzy stage) takes the same path. Before any call the target is refused when HA reports it `unavailable`, device class `speaker` (video/image content only), or no `PLAY_MEDIA` feature (512), and the camera when it is `unavailable` or lacks `CameraEntityFeature.STREAM` (2). An `off`/`standby` target is turned on first (when it has `TURN_ON`) and polled for at most `_POWER_ON_WAIT_SEC` (4 s). Camera not found or ambiguous returns a question with `voice_followup` that lists the cameras; refusals carry `metadata.refusal_reason`. Stream results are `cacheable=False`.
  - *Cast preference* (`media.stream_prefer_cast`, default on) -- for `play_camera` and for `play_media` with screen content (video/image type, a camera, an `.m3u8` URL not typed as audio; never audio or music), a resolved target that is not a Google Cast entity is replaced by its Cast "twin": a `media_player` of the `cast` integration whose device has the same manufacturer, model and integration-reported name (case-insensitive; all three must be non-empty), that is in the entity index, visible to `media-agent`, has a readable state and is neither device class `speaker` nor without `PLAY_MEDIA`. Data: `HARestClient.get_media_player_identities()` (one `/api/template` render with `integration_entities('cast')`, `device_id`, `device_attr`; 300 s registry cache, last-good fallback, `{}` when it never succeeded). Exactly one twin is required; several twins, no twin, a failed lookup or the setting off keep the target. An `unavailable` twin is used only when the target is `off`/`standby` with `TURN_ON`: the target is turned on (it wakes the device; a Cast entity cannot) and the twin is polled until it leaves `unavailable`, all within the one `_POWER_ON_WAIT_SEC` cap; otherwise nothing is streamed (`cast_target_not_ready`). With an available twin the compatibility checks apply to the twin; power comes from the target when it is `off`/`standby` with `TURN_ON`, nothing is powered when the target reports on, else the twin's own power-on applies. The call goes to the twin (`executed_command`), while `entity_id` and the answer stay on the requested target; the substitution is recorded in a `stream_target_substituted` span and `metadata.stream_target_substituted` (`original_entity_id`, `substitute_entity_id`, `reason: prefer_cast`) and makes the result `cacheable=False`.
  - *Stream failures* -- when HA's error for a non-Cast entity carries `Invalid media type` (message or HTTP response body), the answer says the player does not accept the stream format and names the device's visible Cast player, or says a Cast player of the device would work when none was found (`refusal_reason` `stream_media_type_rejected`); other failures keep `stream_failed` / `play_media_failed` and only mention a visible Cast player of the device when one exists. Media's `_ALLOWED_DOMAINS` (keyword recall, candidate gate) stays `media_player`: cameras are never candidates or action targets, they are resolved from their name within `_CAMERA_DOMAINS` and need a `camera` visibility include for `media-agent` (seed, migration 55).

### Sensitive-Action Approval

Unlock/open a lock, alarm disarm and every arm service, and
open/position/toggle on covers with device class `garage`/`gate`/`door`
need an explicit approval (`app/security/sensitive_actions.py::classify_sensitive`,
pure, case-insensitive; tilt services are not sensitive). The cover device
class comes from the entity index, else the HA state (a state without a
device class, e.g. a cover group, is not sensitive); when neither can be
read, the cover counts as sensitive (fail closed).
Settings `approval.enabled` / `approval.allowlist_entities` (see
[Configuration](configuration.md#approval-settings)). Two layers:

- **Gate** (`app/agents/approval_gate.py`) -- `call_service_with_verification`
  runs it after the entity is resolved and visibility-checked. An unapproved
  sensitive call is not executed: on an interactive turn (source `ha`,
  `chat`, `api`, or `openai` with `TaskContext.conversation_resumable`, which
  the OpenAI ingress sets only with `X-OpenWebUI-Chat-Id`; plus a
  conversation id) `ActionableAgent.handle_task` has opened a collector, the
  call is held there, and `app/agents/approval.py::build_approval_result`
  stores one `PendingApproval` batch per device-scoped conversation (in memory, 60 s TTL,
  1 h tombstone without service data, max 256; calls held by several agents
  in one turn are merged by trace id) and replaces the speech with one
  question ("Should I unlock Front Door?", English template, localized like
  other template speech) with `voice_followup`, which arms the pending
  question. Executed blocks of a multi-action turn keep their speech in
  front of the question. Without a collector (`ai_task`, `background`,
  OpenAI without chat id) the call is refused with a plain, non-error result
  text (`action_executed.success=false`).
- **Answer** (`handle_pending_approval`) -- runs in the orchestrator prelude
  before the action-cache replay and classification, on the verbatim user
  text, for interactive sources only. The orchestrator LLM classifies it with
  `prompts/approval_confirm.txt` (English examples; the shared fail-closed
  `parse_decision` of the automation confirmation). After classification,
  only the original pending record can be consumed. A late decision cannot
  execute a declined, expired or replaced batch, clear a newer question or
  repeat an already executed action. `confirm` rechecks
  visibility for the agent that held each call (`fail_closed_on_metadata_gap`) and runs
  exactly the stored calls through `call_service_with_verification` inside
  `approved_calls(...)`, a ContextVar token scoped to those
  `(domain, service, entity_id)` tuples; `decline` drops them; `modify` /
  `unrelated` drop them and continue the normal pipeline (the pending
  question stays as merge context); an answer whose `source` or `user_id`
  differs from the asking turn is treated as unrelated without an LLM call; `unclear` asks once more, then drops
  them; a tombstone answers a late yes with "That request expired, nothing
  was done." and otherwise continues normally. The turn is stored in
  history, never cached, and records an `approval` span (`decision`,
  `status`, `age_ms`, `agent_id`, `actions`, and `domain`/`service`/
  `entity_id` for a single action; never service data or codes).
- **Backstop** -- `HARestClient.call_service` and
  `HAWebSocketClient.call_service` call `enforce_sensitive_call_policy` before
  sending: a sensitive call without a matching token, not allowlisted, while
  approval is enabled, and not exempt for the current call source raises
  `SensitiveActionBlocked`. Lock/alarm services
  without an explicit entity, `all`, and area/device/floor/label targets are
  always blocked. Cover device classes come from the entity index registered
  at startup, else the HA state (the WebSocket client has no state read, so
  an unindexed cover is blocked there; the REST client's own WebSocket
  fallback is not re-checked). `send_ws_command` refuses `call_service` /
  `execute_script`. This covers action-cache replay (the entry is
  invalidated and the turn runs live, so it asks), delayed actions (refused
  and announced at fire time, except alarm arming), AI tasks, plugins and
  future code paths.
  Scenes, scripts and HA automations that unlock or open something, and
  external MCP servers that call Home Assistant themselves, are indirect and
  not covered.
- **Never cached** -- the security and cover executors mark sensitive results
  `cacheable=False` even when approval is off or the entity is allowlisted.
- **Per-source exemptions** -- `SOURCE_EXEMPT_SERVICES` in
  `sensitive_actions.py` maps a call source to `(domain, service)` pairs that
  need no approval or allowlist entry. The only entry: `delayed_action` may
  run every `alarm_control_panel.alarm_arm_*` service (owner decision
  2026-10-16, "arm the alarm in 10 minutes"). The source is not a
  `call_service` argument: `background_actions` wraps the delayed-action
  fire call in `sensitive_call_source(SOURCE_DELAYED_ACTION)` (a ContextVar),
  and the backstop and the executor gate read it from there. The exemption
  covers explicit entity targets only (indirect or missing targets stay
  blocked). It is not tied to `TaskContext.source == "background"`, so wake
  briefings, the alarm monitor and other background turns still refuse
  arming; `ai_task` and interactive turns are unchanged.
- **Delayed actions** -- alarm arming (every arm mode) is schedulable
  (`DEFERRED_ACTION_POLICY`) and exempt; other sensitive delayed actions
  (opening an access cover) are refused at schedule time unless approval is
  off or the entity is allowlisted; unlock/disarm are not schedulable at
  all.
- **Automation agent** -- configs may only `close_cover`/`stop_cover` covers
  whose index device class is `garage`/`gate`/`door`, or that the index does
  not know; cover calls with templated or indirect targets (`entity_id`
  outside `target`/`data`/`data_template`/`service_data`) are refused.
  Arming the alarm stays allowed (owner decision).
- **Coexistence** -- automation-change proposals and approvals are separate
  stores; storing one drops the other for the conversation (newer wins,
  matching the single pending question).

### Cancel-Intent / Dismiss

The classifier routes a request to dismiss the current or previous
response ("never mind", "stop") to the `cancel-interaction` pseudo-agent.
The orchestrator short-circuits the dispatch, so no domain agent is
invoked, and answers with an acknowledgement line from
`app/agents/cancel_speech.py` (an LLM line with a deterministic
fallback). See
`container/tests/test_cancel_interaction.py` for the interaction
matrix.

## Two-Tier Cache

The action cache was named "response cache" in earlier versions.
The legacy term still appears in the on-disk sqlite-vec collection name
for backward compatibility.

The cache system stores SHA-256 hash keys of incoming requests in
SQLite. The routing cache additionally has a semantic similarity tier
(sqlite-vec k-NN over stored query embeddings, consulted after an
exact-hash miss); the action cache is exact-hash only:

- **Routing Cache** -- Caches the mapping from user intent to target agent. A hit (exact SHA-256 hash match, or semantic match above `cache.routing.semantic_threshold` with fail-closed validation) skips LLM-based intent classification entirely. Max entries: 50,000 with LRU eviction. Entity resolution is NOT cached: the routed agent recalls its own entities via keyword matching (see Entity Matching).
  - **Hygiene**: turns without a successful executed action (a failed action, a clarifying-question ending, or nothing executed, e.g. a general-agent answer) are never stored, and a served entry is invalidated when the cached agent's turn fails, so a poisoned phrasing re-classifies via LLM on the next turn. A turn that ends in the routed agent's own clarifying question (`voice_followup`) is not a routing failure and keeps the served entry. A failed semantic hit never deletes the borrowed neighbour entry (it may route its own wording correctly); the neighbour is suppressed in memory for that exact query text instead. Entries below the current schema version are treated as a miss on read.
  - **Embedding model**: each routing entry records the `<provider>:<model>` that produced its vector. A semantic candidate whose vector came from a different model (even at the same dimension) is skipped and its vector dropped; the entry is re-embedded on its next exact hit.
- **Action Cache** -- Caches full agent responses including executor-confirmed HA actions.
  - **Hit** (exact hash match): Requires the owning agent to be registered and every referenced entity to exist in the entity index and be visible before replaying the stored HA command, then the rewrite agent rephrases the raw agent response in the turn language with the personality applied (the target language is repeated in the rewrite user message, and the `rewrite` span records it as `language`). If the rewrite is disabled, fails or returns no text, the stored original agent speech (`original_response_text`; legacy rows without it use `response_text`) is spoken; on failure the `rewrite` span is marked failed (`success: false`, `fallback: cached_response`) and rewrite analytics count a failure. The cache never stores mediated speech: new rows write the original agent speech into both `response_text` and `original_response_text`, so a replay never repeats a calendar reminder, follow-up question or the requesting person's name. Without a working rewrite, a replay in a non-English turn speaks the original agent speech, which may be an English executor template. The replayed entity is recorded as an anaphora hint, as on a live turn.
  - **Not stored**: context-dependent turns -- a follow-up answer to a clarifying question, or a turn whose executed entity was offered as an anaphora hint (`last_entities`) and was resolved from it, i.e. the turn text (the cache key) does not name it completely (every token of the index entry's friendly name, an alias or the device name, compound containment allowed; `app.entity.tokens.text_names_any`) -- store neither an action nor a routing row. A referent the user named explicitly is stored normally. A turn with an identified voice speaker is not context-dependent: it stores an action row only when the turn text names every executed entity (same naming rule; the speaker's memory may have picked the entity for "my light"), otherwise only the routing row. Background-sourced turns (`source="background"`, e.g. wake briefings) and AI-task turns (`source="ai_task"`) store no cache row, no conversation turn and no session memory; their traces are still written. AI-task turns also never read the action or routing cache.
  - **Miss**: Continues to routing-cache lookup or the live pipeline. A visibility rejection (or its warm-up deferral) or a failed replay also falls through to the routing tier; every other rejection (origin, legacy schema, invalid command, context-dependent, agent unavailable) forces the full live path. A failed replay keeps the row, except a sensitive cached action (`approval_blocked`), whose row is deleted (reason `sensitive`) so the live pipeline asks for approval. The `cache_lookup` span records the action-tier outcome as `action_tier_reason` even when the routing tier hits.
  - Max entries: 50,000 with LRU eviction.
  - No-op executions (entity already in the target state) are never stored: their response text is state-dependent and would be wrong on replay.
  - Executors mark state-dependent results `cacheable: false` and they are never stored: `toggle`, relative changes resolved against the current state (`temperature_delta`, `volume_delta`), coded security actions, unconfirmed scene activations, light results whose observed state contradicts the request, vacuum `locate`/`send_command`, music `search`, and music `play_media` that stalled past its 6 s deadline (success only when the player plays a different item than before within a further 2 s; otherwise the speech says playback has not started yet and may still start).

Exact keys (action and routing tiers) hash the normalized utterance plus language: casefold, whitespace collapse, trailing punctuation stripped, and punctuation inside the utterance (commas, semicolons, colons, dashes between words, quotes, sentence punctuation followed by more text) treated as a word separator; in-word apostrophes are joined ("Peter's" == "Peters") and numeric separators are preserved ("21,5", "21.5", "10:30", "-3", "3-4" stay distinct). LLM and embedding input is not normalized.

Action rows (schema 6) are global: one row per normalized text and language, replayed for any satellite, any area, or no origin. A row is bound to the turn's `area_id` only when an executed entity lies in that origin area (the origin may have selected it) or its area cannot be read from the entity index; such a row replays only on turns from the same area, and a mismatch (`origin_mismatch`) forces the full live path, including classification and entity resolution. A target outside the origin area, or a turn without area context, yields a global row. A turn that carries only an area name (no `area_id`) and targets an entity in that area cannot be bound and writes no action row (only the routing row). `device_id` is never part of the binding. The last live result wins: an area-bound phrase re-learned in another room moves to that room (or becomes global when the new target lies outside it); a global row is only replaced by a new live result. Rows below schema 6 are purged at startup and rejected on lookup. Device-agent rows (light, climate, cover, media, music, scene, security, vacuum) retain the actual domain, service, entity, and validated service payload the executor issued (`executed_command`; security codes are never included); conditional, read-only, no-op, malformed, and legacy rows are not replayed. Legacy rows without current command or origin provenance are discarded individually and relearned from a live turn.

Routing entries are invalidated when the served agent turn fails. Action rows are invalidated when their stored command or provenance is malformed. Registry events delete action and routing rows only for relevant changes:

- entity registry: removal, rename, or a change of name, aliases, area, device, device class, entity category, hidden or disabled -- that entity's rows;
- area registry: removal or name change -- rows of entities in that area;
- device registry: name or area change -- rows of that device's entities only (resolved via `device_entities`; on lookup failure, a broad match on the old device name/area).

An entity whose index name changes outside those events loses its rows with reason `entity_name_changed` (see [Entity names](#entity-names)). Icon, label, create and reorder events, and other area or device edits, keep the rows. Visibility is rechecked on every action-cache replay and a rejected row is deleted; while the entity index has not loaded its first HA snapshot, a row failing the recheck is kept but never replayed (`hit_type` `visibility_deferred_index_not_ready`, counted in `deletions_deferred_index_not_ready`). Every action-row deletion logs at INFO with its reason (lookup path: `invalid_command`, `context_dependent`, `legacy_schema`, `origin_mismatch`, `agent_unavailable`, `visibility_rejected`, `sensitive`; otherwise `registry_event`, `entity_name_changed`, `validator`, `manual_delete`, `flush`, `startup_*`), key, query and entity ids; more than 3 rows in one operation also log one WARNING summary. Single-row invalidation is per key: it aborts only an in-flight store of that row. The cache validator works on a snapshot and writes back with compare-and-swap on `created_at`, so it never resurrects a deleted row or reverts a re-stored one; hit-count flushes merge only `hit_count`/`last_accessed`.

## Explicit facts

- The live classifier routes events to `calendar-agent`, shopping and tasks to `lists-agent`, reminders to `timer-agent` and lighting or playback defaults to the existing preference tool. The calendar prompt preserves a shared target and asks about an unclear shared calendar. Unspecified calendar requests retain default selection.
- `FACT_MARKERS` in `agents/preferences.py` admits one standalone General Agent operation. The classifier selects personal or household scope and read, save or forget. Only an unqualified read can consider both scopes. The local `stored_fact` tool enforces this selection independently of model arguments and shares the [personal defaults](#personal-defaults) identity, history and cache guards.
- `agents/fact_tool.py` presents bounded, untrusted topic labels with temporary references. Only a selected read releases a value to the model. A write accepts one fact, and an edit or deletion by reference checks the original row ID and scope. No external tools are present. Management is independent of semantic session memory. Normal trace retention still applies.
- Schema 63 stores `user_facts` with one normalized topic per scope. The household is shared by all eligible users of this installation. Each personal scope and the household independently keep the 32 most recently written entries. Replacement assigns a fresh ID.

## Dashboard memory access

- `api/routes/admin/_memory.py` derives the household actor from the signed admin login and the personal owner from its [deployment binding](configuration.md#environment-variables). The browser selects only the section and row. Editing bypasses the agent pipeline and uses the same plain-text validation as voice writes.
- Both repositories match the original ID and scope in the write statement. Schema 64 preserves existing preference IDs and adds `AUTOINCREMENT` to prevent reuse after deletion. A stale browser cannot overwrite or remove a later replacement.

## Personal defaults

- `agents/preferences.py` binds the HA owner to the current conversation identity. An early HA-linked speaker match must agree with any request user. Open WebUI uses its server-side user mapping. Unknown, late and conflicting matches, background tasks and injection-flagged requests have no owner. This is personalization only and grants no device permissions.
- A single live `general-agent (100%): [PREFERENCE]` decision selects a private local tool using the current utterance. Cached or preclassified routes cannot enable it. It has no history, session recall or external tools. The server supplies the owner. Streaming waits for the tool outcome.
- Schema 62 stores up to 32 rows per HA account in `user_preferences`. A write replaces the same kind and case-folded room, with an empty room for an account-wide default. Oldest writes expire first at capacity. The store is independent of `memory.scope` and `memory.enabled`.
- Light, music and media requests read the relevant user's rows at most once per turn with a 200 ms budget. The domain LLM receives bounded untrusted hints. Player references must match visible, available candidates. Explicit targets take precedence over defaults. See the [user guide](user-guide.md#personal-lighting-and-playback-defaults).
- A matching preference category skips action replay (`personal_defaults`) while keeping the row available for other users. Exact routing can still select the domain. For an eligible owner, a semantic neighbor in these domains or the General Agent goes to live classification (`preference_intent_check`) so even the first save can be recognized. Management and personalized actions skip both shared cache writes. Management bypasses conversation history and topic handoff. Personalized device actions retain local history but skip semantic indexing.

## Session Memory

Session memory gives the General Agent semantic recall of past conversations ("we talked about X yesterday").

- **Component** -- `MemoryService` (orchestrator-owned, no LLM call at query time) with `MemoryRepository` (relational metadata in the main DB) and a dedicated `SessionMemoryVectorStore` (sqlite-vec sidecar DB `session_memory.db`).
- **Write path** -- `ConversationManager.store_turn` embeds each eligible stored turn (raw text from `conversations`) fire-and-forget under the turn's personalization identity (request user, else a voice-identified speaker's linked HA user; see [Speaker Identification](#speaker-identification-voice-turns)); per-turn vectors go to the vec store, session rollup metadata to `memory_sessions`/`memory_turns` (deterministic digest summary, no LLM summarization).
- **Read path** -- on cache-missed requests the orchestrator runs the memory search as a parallel prelude task (overlapped with classification). Matches are grouped per session (the current session is excluded -- its turns are already in the live context -- and sessions whose best-matched text duplicates a higher-ranked session are dropped), filtered by `memory.similarity_threshold` and `memory.scope` (global or per-user with [conversation ownership checks](#conversation-history-scope)), and attached to `TaskContext.memory_context`.
- **Injection** -- the General Agent appends matches to its system prompt (after the byte-stable static head) as score-annotated context: recall questions about past conversations are answered from this content; otherwise it is background only, never a basis for actions. For the top cross-session match, up to `memory.max_continuation_turns` turn pairs of the old session are copied into the context; the old session is never modified or reactivated.
- **Tracing** -- a turn that skips the search (AI-task turns) records a `memory_retrieval` span with `skipped: true` and `skip_reason: "stateless_task"`; otherwise the `memory_retrieval` span lists each match (`conversation_id`, `session_id`, `turn_id`, `similarity`, `last_turn_at`, a single-line snippet of at most 150 characters, `continuation_count`, `attached`; at most 10 entries, truncated in the producer and still trace-sanitized) together with `scope` and `search_user_id`; snippets are redacted on the full text before truncation; `attached` is true only when the matches were placed in the task context (false for timed-out or abandoned searches).
- **Wait modes** -- `blocking` (default, waits up to `memory.wait_timeout_ms`; `best_effort` rarely lands a match with cached routing or fast LLM providers) or `best_effort` (zero added latency).
- **Lifecycle** -- unlimited retention by design; on embedding-model change the vec table is reset and turns are lazily re-embedded by a startup backfill. Cache-hit (replayed) requests receive no memory lookup and pay no embed cost.

Settings keys: `memory.enabled`, `memory.scope`, `memory.wait_mode`, `memory.wait_timeout_ms`, `memory.similarity_threshold`, `memory.max_matches`, `memory.max_snippet_chars`, `memory.max_continuation_turns` (see [Configuration](configuration.md)).

## Entity Matching

Entity selection is agent-side, not orchestrator-side. The orchestrator only routes; it never resolves or forwards entity candidates.

- **Keyword recall** -- each actionable agent filters its visible entities by normalized token overlap against the task description, with compound containment (a German compound like "Innenhofüberdachung" hits the tokens of "Innenhof Überdachung"). The previous user turn joins the query only when the asking agent gets a turn with an open clarifying question (`TaskContext.pending_question`); otherwise a new request would recall the previous request's devices. Hits are scored per field class `(name, fuzzy_name, identity, area)` (`app/agents/actionable.py`, `RecallScore`) so name/alias evidence outranks area-token evidence:
  - *name*: friendly name and alias tokens hit verbatim or as a compound part, plus a +1 exact-name bonus when every token of the friendly name (or of one alias) appears verbatim in the query, so an explicitly named entity outranks partial name overlaps.
  - *fuzzy_name*: a name token without an exact or compound hit counts here when it is similar to a query token (speech-to-text misspellings such as "Estisch" for "Esstisch"): both folded tokens have at least 6 characters, differ in length by at most 2, share the first character, and have a rapidfuzz ratio of at least 0.85 (`app/entity/tokens.py` `FuzzyTokenMatcher`; the prefilter runs first and the result is memoized per token, so the similarity runs once per prefiltered token pair and query). It ranks below every exact name hit.
  - *identity*: device name and entity_id tokens; single-digit entity_id tokens (`light.flur_4`) score no hit, so a spoken number ("volume to 4") does not recall every id ending in that digit.
  - *area*: area id and area name tokens.

  Filters: entities whose registry `entity_category` is `config` or `diagnostic` (LED rings, firmware switches, signal sensors) are skipped unless their full name or alias is spoken; an `unavailable` entity (index entry state, kept current by `state_changed`) is dropped when an available candidate with a name or fuzzy name hit ranks at or above it, so an explicitly named unreachable device stays recallable and the executor reports it. Domains with at most 15 visible entities inject the whole remaining list; larger domains inject the top 12. When, in a larger domain, no recalled candidate has a name or fuzzy name hit, the visible `TaskContext.last_entities` (up to 3, most recent first) are appended with a zero score, so anaphora ("turn it off") has candidates. A tied top-2 score tuple marks the recall ambiguous and annotates the candidate block to ask instead of guess, unless exactly one tied candidate is in the satellite's area. On a follow-up turn the note says to choose by the answer and act. When exactly one candidate carries exactly the spoken name (exact-name bonus; of nested spoken names such as "Küche" in "Küche Steckdose 1" only the longest counts), the block instead names it as the exact match to prefer and carries no ambiguity note; the LLM still picks.
- **Closed contract** -- the candidate block lists `entity_id -- friendly_name (state)`, plus up to 5 Home Assistant aliases per entity (`[also called: ...]`, spoken ones first) and a note that they name the same entity; the LLM must emit an `entity_id` verbatim from that list. The executor validates the picked id against the recalled ids plus the `last_entities` ids fail-closed (no matcher re-run); an id outside the set is rejected and the agent asks a clarifying question. When the LLM emits only a free-form entity name, the executor falls back to deterministic-first resolution. Agents that declare no entity actions (`timer-agent`, `lists-agent`, `calendar-agent`) get a non-empty recall as optional context instead: the block is headed "Available entities (optional context)", never tells the LLM to ask when nothing fits, and carries no ambiguity note, so a request that names no calendar or list still yields its JSON action.
- **Empty recall** -- each actionable agent declares per action whether it needs a recalled candidate: `@agent(entity_actions=..., entity_free_actions=...)`, taken from the executor's `ENTITY_ACTIONS` / `ENTITY_FREE_ACTIONS` tables (derived from its dispatch maps). The declaration decides what an empty recall injects:
  - Agents with both kinds get a scoped block. It forbids a JSON action only for the entity actions and names the entity-free ones as still allowed. These are the device agents (list actions, plus climate's `query_weather` / `query_weather_forecast`) and `automation-agent` (`create_automation`, `list_automations`).
  - Agents without entity actions get no block, so the prompt's JSON contract stays in force. These are `timer-agent` (timer and alarm labels) and `lists-agent` / `calendar-agent` (the executor resolves its own list or calendar).
  - Undeclared agents get the strict block: no JSON action, ask which device is meant. `entity_candidates_required=True/False` is the coarse shorthand for "every action" or "no action".

  The candidate gate is the same in every case: an empty recall publishes an empty set, so any LLM-supplied `entity_id` is rejected.
- **Empty `entity` in the parser** -- `parse_actions` accepts an action without `entity` / `entity_id` only for the entity-free actions (`_ACTIONS_WITHOUT_ENTITY` in `action_executor.py`). `tests/unit/test_entity_action_declarations.py` pins parity with the declarations, the executor dispatch and the prompt few-shot actions. Timer actions accept an empty entity as "no name": the executor uses the only running timer or alarm, or asks when several are running. Lists and calendar accept it as "no list/calendar named". Actions whose required target is missing (`delayed_action` without `target_entity`, `sleep_timer` without `media_player`) answer with a clarifying question (`voice_followup`). Timer, lists and calendar answer a parse miss with a clarification when the LLM asked a question (the reply ends in `?`, or a short reply leads with the question and continues with options or a hint; an earlier full sentence before the `?` makes it an answer) or emitted an invalid action object. Only other prose becomes `PARSE_ERROR`; the calendar agent then logs the raw LLM output at WARNING and marks the result `parse_miss: no_action`. Every agent's time context carries the weekday next to the local date and time (`Current local time: 2026-10-18 15:09 (Sunday)`), which relative ranges such as "this week" need.
- **Deterministic-first fallback** -- exact entity_id (within the executor's allowed domains), exact friendly_name (space-insensitive, so compounds match spaced names), exact alias (HA per-entity aliases plus user/DB aliases from the `aliases` table, restricted to the visible, allowed-domain snapshot), optional strip-device-noun and area stages (the area stage matches the area id slug and the area name), word-boundary containment, then the hybrid matcher: alias fast path, token-based candidate preselection, and span-scored string signals (Levenshtein, Jaro-Winkler, phonetic) with an area bonus and a coverage floor rule. Embedding-based entity recall was removed; embeddings remain in use for the routing cache semantic tier and session memory.
- **Shared folding** -- every stage folds text the same way (`app/entity/tokens.py` `fold_text`): lowercase, diacritics stripped, `ß` -> `ss`, and the German digraphs `ae`/`oe`/`ue` collapsed, so "Kueche", "Küche" and "Kuche" are equal.
- **Ambiguity is final** -- when any deterministic stage finds several equally good candidates, the resolver asks (`*_ambiguous` resolution path) and the hybrid matcher does not run. In the hybrid stage, candidates within 0.02 of the top score are a near-tie (`hybrid_matcher_ambiguous`) unless exactly one of them is in the speaker's area or of the caller's preferred domain. The area rerank (a speaker-area candidate within 0.05 of the top moves first) reads candidate areas from the entity index.

By default, a weighted matcher score above 0.60 returns a confident match. Below the configured threshold, resolution fails closed and the agent asks which device the user means. A user/DB alias hit on an indexed entity is floored like a verbatim name (0.65).

### Entity Index Sync

- WebSocket `state_changed` and registry events update the index incrementally; a full sync runs at startup, every `entity_sync.interval_minutes`, and after every WebSocket reconnect (events emitted while the socket was down are lost).
- The startup sync reads HA's hidden/disabled entity list (WebSocket-only entity registry) before the states snapshot, waiting up to 30 s for the WebSocket, so hidden entities are never searchable in the first snapshot. `state_changed` events are not indexed until the list or the first snapshot is in place. If the registry stays unreadable, the snapshot is installed unfiltered and the next sync applies the filter.
- A full sync replaces the index with an HA snapshot but keeps entities that were updated or removed incrementally after the snapshot was taken (mutation generation read before fetching states), so it never resurrects removed entities or reverts newer names.
- HA per-entity (voice) aliases live only in the entity registry; `config/entity_registry/list` omits them. `HARestClient.get_entity_aliases` reads them over the WebSocket with `config/entity_registry/get_entries` for every registry entity that is neither hidden nor disabled, in batches of 500 ids (`null` alias items are HA placeholders and are skipped). They land in `EntityIndexEntry.aliases`, so they feed keyword recall (name class), the exact-alias stage and the matcher. A failed read keeps the last good aliases (none before the first success). Aliases from `/data/entity_aliases.yaml` are used by the exact-alias stage and the matcher, not by keyword recall.
- The same registry list read supplies hidden/disabled ids, own entity names and `entity_category`; `config` / `diagnostic` categories are stored on the index entry (`EntityIndexEntry.entity_category`, part of `content_hash` only when set).
- Area, device-name and entity-area registry lookups are fetched via `/api/template`; these, the entity registry and the aliases are cached for 5 minutes. A failed lookup is not cached; the last good lookup stays in use. Every registry event (entity, device, area) clears this cache before refreshing the affected entities.
- Until the entity-area lookup has succeeded once, area assignments are unknown: visibility fails closed for entities without an area under `area_exclude` rules.
- **Satellite origin** -- the same syncs (plus every device and area registry event) refresh an in-memory device map (`app/ha_client/devices.py`: device id -> area id, device name). The orchestrator prelude applies it before cache replay and routing: a turn with `device_id` but no `area_id` gets the device's area, and missing `device_name` / `area_name` are filled. An explicit request `area_id` wins; there is no HA round trip per turn.

### Entity Names

The index name (`EntityIndexEntry.friendly_name`) is what keyword recall, the deterministic resolver, the hybrid matcher, candidate lines, resolution results and executor speech use; "friendly_name" in the matching sections above means this name. It is derived in `app/entity/naming.py`:

- **Own name** -- since HA 2026.11 the `friendly_name` attribute of an entity with a name of its own is `"<device name> <own name>"`. The own name is what HA's `entity_name()` template returns: the registry `name` when non-empty, else the integration's `original_name`. When an own name exists, the entity has a device (`name_by_user` or `name`), and the attribute equals exactly `"<device name> <own name>"` (whitespace-normalized), the index uses the own name. The device name is then not part of the entity's name; it remains a separate, weaker `identity` signal in keyword recall (together with the entity_id tokens).
- **HA's name kept** -- every other entity keeps the attribute: a device's main entity (no own name; its name is the device name), entities without a device, names HA's 2026.11 migration froze (unprefixed until the entity or its device is renamed), `homeassistant: customize` overrides, and older HA versions (the own name is the whole attribute there).
- **Collision guard** -- when own names would give two or more entities of one domain the same folded name (`fold_text` plus whitespace collapse), each entity that got its name by stripping keeps HA's name, so they stay distinguishable. The suppression set is computed over every full snapshot and, on each registry event, over the whole index; it is published with the lookups so `state_changed` ingests apply it in O(1).
- **Source** -- the own names come from the same `config/entity_registry/list` read as the hidden list (one WebSocket round trip, same 5-minute cache, last-good fallback, cleared by registry events). While the registry is unreadable and no last-good read exists, the index keeps HA's names.
- **Audit** -- the entry keeps HA's attribute as `ha_friendly_name` (vector metadata, Entity Index page); it is not part of `content_hash` or the embedding text, so only entries whose index name changes re-embed.
- **Cache** -- an index name change deletes the entity's action and routing rows with reason `entity_name_changed`: a full sync that finds a different stored name (also the first sync after this rule shipped), a `state_changed` push that carries a new name, and a registry event that changes another entity's name through the collision guard. The registry event's own entities use `registry_event`. A forced index rebuild (schema or embedding-model change) has no stored names to compare and deletes nothing.
- **Read and list replies** that format live HA states (state queries and device lists of the light, cover, climate, media, music, security and vacuum agents, presence queries, Cast-player hints, wake-briefing sensors) take the name from the index entry and fall back to the attribute (`entity_display_name`). Scene and automation replies keep HA's attribute (those entities have no device).

### Home Assistant Client

- **WebSocket liveness** -- aiohttp's heartbeat (PING every 15 s, connection closed when no PONG arrives) detects dead connections; the receive loop has no idle timeout, so a quiet home with no events keeps its connection.
- **Service-call fallback** -- a REST service call is re-sent over the WebSocket only when the request provably never reached HA (connect error, connect or pool timeout). Any HTTP status (including 5xx), read timeout or body decode error propagates, because HA may already have executed the call.
- **Recorder history** -- history is fetched without attributes; the speech summary takes the unit from the entity's current state.

## Data Storage

- **SQLite** -- Primary store for all structured data: settings, agent configs, custom agents, aliases, MCP servers, secrets (Fernet-encrypted), admin accounts (bcrypt-hashed), setup state, conversations, analytics, and trace spans.
- **sqlite-vec** -- Vector store for entity index embeddings, the routing cache semantic tier, and session memory turn embeddings. Entity index and routing cache embeddings live in dedicated SQLite databases; session memory uses its own `session_memory.db`. Persisted to disk under `/data`.
- **Voice profiles** -- `voice_profiles` (name, optional `ha_user_id`) and `voice_samples` (float32 embedding BLOB, `dim`, `model`, `duration_s`, `speech_s`) in the primary SQLite store (migrations 49, 51). Samples are tagged with the embedding model and only same-model samples form a centroid. Recorded turns (opt-in `keep_audio`, migration 53) live in `voice_turns` (embedding, status including `enrolled`, score, sample link `assigned_*`) with the trimmed WAV under `<db dir>/voice_turns/`. The speaker model (ERes2Net) and the Silero VAD model ship in the image at `/opt/models/speaker/`; fallback download to `<db dir>/models/speaker/`.
- **Cache DB** -- Routing and action cache entries (documents, metadata, and the semantic embeddings of the routing tier) live in `cache.db` under `CHROMADB_PERSIST_DIR` (default `/data/chromadb/cache.db`), separate from the primary SQLite store.

## Plugin Architecture

Plugins extend the system without modifying core code:

- Plugins are Python files in `container/plugins/` discovered at startup.
- Each plugin subclasses `BasePlugin` and implements lifecycle hooks: `configure`, `startup`, `ready`, `shutdown`.
- The `PluginContext` provides `agent_registry` (the live `AgentRegistry`, including `register` and `unregister`), the A2A `dispatcher`, `mcp_registry`, `settings`, `event_bus`, and the route helpers `add_api_route` / `include_router`. `ctx.app` is removed and raises `AttributeError`.
- Plugins can inspect registered agents, dispatch work through the orchestrator, add routes, subscribe to events via the event bus (pipeline events `pipeline.pre_classify`, `post_classify`, `pre_dispatch`, `post_dispatch`), and read/write settings.
- `ctx.set_pipeline_strategy(phase, strategy)` replaces the orchestrator strategy for one phase: `cache_replay`, `classification`, `dispatch` or `finalization` (`app/agents/pipeline_strategies.py`; applied at startup by `OrchestratorAgent.apply_pipeline_strategies`).
- Plugin failures are isolated -- one plugin crashing does not affect others.

See [Plugin Development Guide](plugin-development.md) for details.
