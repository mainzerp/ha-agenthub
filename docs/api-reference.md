# API Reference

## Authentication

All API endpoints require authentication except the `/healthz` and `/readyz` probes and `GET /setup/*`. `POST /setup/*` is anonymous only while the setup wizard is incomplete; afterwards it needs an admin session and the form CSRF token. While setup is incomplete, every HTTP request outside `/setup`, `/api/health`, `/healthz`, `/readyz` and the static prefixes is redirected (302) to `/setup/`.

### Conversation Endpoints

Conversation, AI-task (`/api/ai_task`) and OpenAI-compatible (`/v1/*`) endpoints use a Bearer token in the `Authorization` header:

```
Authorization: Bearer <api_key>
```

The API key is generated during the setup wizard (step 3).

### Admin Endpoints

Admin endpoints require a session cookie obtained by logging in through the dashboard. The cookie name is `agent_assist_session` (literal in `container/app/security/auth.py`) and expires after 24 hours.

### Cross-Site Request Protection

Every `POST`, `PUT`, `PATCH`, or `DELETE` request that carries the `agent_assist_session` cookie and no `Authorization` header must be same-origin (`FetchMetadataCSRFMiddleware` in `container/app/security/middleware.py`):

- With a `Sec-Fetch-Site` header, only `same-origin` and `none` are accepted.
- Without `Sec-Fetch-Site`, an `Origin` header must match the request's `Host` (or `X-Forwarded-Host`) `host[:port]`; `Origin: null` is rejected.
- Requests with neither header (for example `curl` with a cookie jar) are accepted.
- Origins listed explicitly in `CORS_ORIGINS` are accepted; the wildcard `*` is not.

Rejected requests return `403` with `{"detail": "Cross-site request blocked"}`. A Home Assistant page on another port of the same host counts as cross-origin. Bearer-token clients (`Authorization` header) and requests without the session cookie are not affected. Dashboard HTML form POSTs additionally keep the double-submit CSRF token check (`verify_csrf`).

### Interactive API Docs

`/docs`, `/redoc`, and `/openapi.json` are disabled by default. Set `ENABLE_API_DOCS=true` (see [Configuration](configuration.md#environment-variables)) to serve them.

### WebSocket

Pass the API key in the `Authorization` header (recommended):

```
Authorization: Bearer <api_key>
```

The header is the only accepted credential; the `token` query parameter was removed in 0.17.0 because query-string credentials leak through proxy logs and browser history.

---

## Health

### GET /api/health

Returns container health status and the effective log level.

**Auth:** Bearer token

**Response:**

```json
{
  "status": "ok",
  "log_level": "info"
}
```

### GET /healthz

Unauthenticated liveness probe used by the Docker/compose healthchecks. Returns `{"status": "ok", "probe": "liveness"}` once startup has completed, otherwise HTTP 503 with `"reason": "startup not complete"`. `GET /readyz` returns `{"status": "ok", "probe": "readiness", "ready": true, "setup_complete": true}` once setup is complete, otherwise HTTP 503 with `ready: false`, `setup_complete: false` and `reason` `startup not complete` or `setup not initialized`.

---

## Conversation

### POST /api/conversation

Send a natural language command and receive a full response.

**Auth:** Bearer token

**Request body:**

```json
{
  "text": "turn on the bedroom light",
  "conversation_id": "optional-conversation-id",
  "device_id": "optional-ha-device-id",
  "area_id": "optional-ha-area-id",
  "device_name": "optional-friendly-device-name",
  "area_name": "optional-friendly-area-name",
  "language": "optional-bcp47-or-iso-code"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | yes | Natural language command. |
| `conversation_id` | string | no | Reuse the same ID and originating `device_id` to continue a conversation across REST, SSE or WebSocket. |
| `device_id` | string | no | HA device ID of the caller. Omitting it resumes only turns without a device. |
| `area_id` | string | no | HA area id of the caller. When omitted, the container derives it (and missing `device_name` / `area_name`) from `device_id` via its synced HA device registry; an explicit value wins. |
| `device_name` | string | no | Friendly device name (used by send-agent). |
| `area_name` | string | no | Friendly area name (used for context and routing). |
| `user_id` | string | no | HA user id of the speaker (max 64 characters). |
| `language` | string | no | Language hint, default `"en"` (max 10 characters). The effective turn language is the `language` setting when it is not `auto`, else auto-detection from the text (and recent turns), else this field. |

**Response:**

```json
{
  "speech": "I've turned on the bedroom light.",
  "conversation_id": "abc123",
  "voice_followup": false
}
```

| Field | Type | Description |
|-------|------|-------------|
| `speech` | string | Final speech text returned to the user. |
| `conversation_id` | string | Conversation thread identifier. |
| `voice_followup` | bool | When true, the HA integration is asked to keep the microphone open for an immediate follow-up turn. |
| `action_executed` | object \| null | `{service, entity_id, result, service_data}` of the executed Home Assistant action. |
| `routed_agent` | string \| null | Agent that handled the turn. |
| `sanitized` | bool | Default `true`: the speech is already sanitised for TTS. |
| `directive` | string \| null | Optional bridge routing directive. |
| `reason` | string \| null | Timer-agent reason code paired with `directive`. |

When dispatch fails, `speech` is a fixed generic message; the error detail is logged with the trace id (`X-Trace-Id` response header) and never returned. Validation errors (for example `text` over 500 characters) return `422`; the per-IP rate limit (30/minute) returns `429`.

### POST /api/conversation/stream

Send a command and receive a streaming SSE response.

**Auth:** Bearer token

**Request body:** Same as `POST /api/conversation`

**Response:** Server-Sent Events stream. Each event:

```
data: {"token": "I've", "done": false, "conversation_id": null}
data: {"token": " turned on", "done": false, "conversation_id": null}
data: {"token": "", "done": true, "conversation_id": "abc123"}
```

**StreamToken fields** (also emitted over `/ws/conversation`):

| Field | Type | Description |
|-------|------|-------------|
| `token` | string | Token text fragment. |
| `done` | bool | True on the terminal event. |
| `conversation_id` | string \| null | Set on the terminal event. |
| `trace_id` | string \| null | Per-turn trace id (16 hex chars), set on the terminal event; correlates the stream with shipped logs and the traces dashboard. |
| `mediated_speech` | string \| null | Final mediated speech replacement (set when the personality / mediation pipeline rewrites the streamed tokens; only when no tokens were streamed). |
| `error` | string \| null | Set when the stream is terminating due to an error. `"Internal error"` when dispatch raised or the stream ended without a terminal frame (details are only logged). |
| `voice_followup` | bool | Mirrors the REST `voice_followup` flag on the terminal event. |
| `sanitized` | bool | When true, the integration must skip its defensive markdown stripper because the container already sanitised the speech. |
| `filler_push` | string \| null | Interim filler sentence; the HA integration prepends it to the assistant message as an in-stream preamble. |
| `directive` | string \| null | Bridge routing directive, terminal event only. |
| `reason` | string \| null | Timer-agent reason code paired with `directive`, terminal event only. |
| `action_executed` | object \| null | `{service, entity_id, result, service_data}`, terminal event only. |
| `routed_agent` | string \| null | Agent that handled the turn, terminal event only. |
| `status` | string \| null | Progress marker on non-terminal frames (multi-agent and sequential sends). |
| `agents` | list of strings \| null | Agent ids involved, on non-terminal progress frames. |
| `timings` | object \| null | `{first_frame_ms, total_ms}` on the terminal event of `/api/conversation/stream` and `/ws/conversation`. |

### WS /ws/conversation

WebSocket endpoint for streaming conversation.

**Auth:** Bearer token via `Authorization` header (the only accepted method).

**Send:**

```json
{
  "text": "turn on the bedroom light",
  "conversation_id": "optional-id"
}
```

**Receive:** Stream of token objects, same format as SSE events.

Turn contract (also for SSE):

- Every received message is answered with frames that end in exactly one
  terminal `done=true` frame, also when dispatch raises (terminal `error`
  frame, socket stays open) or the stream ends without a done frame.
  Nothing is sent after the terminal frame, so one socket carries
  consecutive turns.
- Ingress rejections are terminal frames: `Message too large` (with
  `max_bytes`), `Rate limit exceeded` (with `retry_after_ms`),
  `Invalid request`, `Service not ready`. A dispatch failure sends the
  terminal frame `Internal error` with `trace_id`.
- At most 5 concurrent sockets per client IP; an over-limit connect is
  rejected before the handshake completes (HTTP 403).

### WS /ws/voice

Voice-turn audio for speaker identification, streamed by the bridge STT
wrapper (`custom_components/ha_agenthub/voice_tee.py`). One socket per
voice turn; the result is context only for the conversation turn with
the same `conversation_id` and never authenticates a user. Not traced at
connection level: the result appears as the `speaker_id` span of that
conversation turn.

**Auth:** Bearer token via `Authorization` header (close `4001` when
missing or invalid). Disallowed `Origin` closes with `1008`.

**Limits:** at most 8 concurrent sockets per client IP (over-limit connect
rejected before the handshake, HTTP 403); text frames up to 4096 bytes;
`conversation_id` up to 64 characters; audio buffered up to 30 s (excess
ignored); a socket idle for 30 s is finalized with the audio received so
far and closed.

**Client -> server (in order):**

1. `{"type": "start", "conversation_id": "<HA chat session id>", "language": "en", "sample_rate": 16000, "bit_rate": 16, "channels": 1, "codec": "pcm", "format": "wav"}`
   (`format` may be `wav`, `raw`, or `pcm`).
2. Binary frames: PCM s16le mono; a leading RIFF/WAV header is skipped.
3. Optional `{"type": "audio_end"}`: start computing the embedding now.
4. `{"type": "end", "transcript_chars": <int>}` confirms the turn, or
   `{"type": "abort"}` discards it. The bridge sends `end` only when the
   inner STT returned `success` with a non-empty transcript, and only the
   transcript length (never the text), so the frame stays far below the
   4096-byte limit. `transcript_chars` is optional; a legacy
   `transcript` string is tolerated but never required.

While enrollment is armed, the embedding may be computed at `audio_end`,
but the sample is stored (and counted) -- or a rejected sample counted
and recorded -- only when `end` arrives; `abort`,
disconnect or idle timeout before `end` discard it. Identification starts
at `audio_end` regardless. The voice path never waits for the engine: a
turn arriving before it is `ready` reports `unavailable` (reason
`engine_not_ready`) and schedules a background warm-up.

A session whose `start` arrives while enrollment is armed marks its turn
as an enrollment turn. The conversation turn with the same
`conversation_id` (`/ws/conversation`, `/api/conversation`,
`/api/conversation/stream`) is then not processed by the agents: it waits
at most 3 s for this session's result and answers with a fixed `speech` /
`mediated_speech` (`OK` for an accepted sample or no result in time;
`Not saved`, German `Nicht gespeichert`, otherwise), `routed_to`
`orchestrator`, no `action_executed` and `voice_followup` false. It
writes no trace rows (the response's `trace_id` has no trace), cache
entries or conversation turns.

**Server -> client:** exactly one result frame, then a normal close (`1000`):

```json
{"type": "result", "status": "identified", "profile_id": 1, "name": "Alex", "ha_user_id": null, "score": 0.71, "margin": 0.18, "duration_s": 2.4, "speech_s": 1.62, "vad": true, "scores": [{"name": "Alex", "score": 0.71}, {"name": "Sam", "score": 0.53}], "second_name": "Sam", "second_score": 0.53, "reason": null, "warning": null, "warning_name": null, "warning_score": null, "compute_ms": 41.7, "latency_ms": 43.2}
```

Diagnostic fields (`null` when the turn was not analysed):

- `duration_s` -- raw turn length; `speech_s` -- seconds of detected
  speech (summed speech segments; the embedded audio runs from the first
  to the last speech, padded by 0.2 s, pauses included); `vad` -- `true` when voice-activity
  detection trimmed the turn, `false` when the whole turn was used (VAD
  not loaded or failed).
- `scores` -- every profile's cosine score, best first
  (`[{"name", "score"}]`); `second_name` / `second_score` -- the
  runner-up, set only for `identified` (otherwise `null`; see `scores`).
  An empty speech buffer is never embedded (`too_short`, reason
  `no_speech`); audio other than 16 kHz is not trimmed (`vad` false). `margin` is the best score minus the runner-up.
- `name` / `profile_id` are set only for `identified` (and
  the enrollment target while enrolling); an `unknown` result names no
  one, its nearest profile is `scores[0]`. `ha_user_id` is set only for
  `identified`.
- `warning` -- `closer_to_other` on an accepted enrollment sample
  (`enrolled_sample`, also next to a `rejected_inconsistent` rejection)
  that does not lead the closest other profile by at least
  `voice.speaker_id.margin * 0.5` (this includes scoring higher against
  it), or, for a profile's first sample, that would be identified as
  another profile; `warning_name` / `warning_score` name that profile and
  its score. `null` otherwise.

Timing fields (milliseconds, 0.1 ms resolution; `null` when nothing was
computed, e.g. `disabled`, `no_profiles`, `unsupported_audio`,
`unavailable`, or a turn shorter than the minimum before any analysis):

- `compute_ms` -- wall time of voice-activity detection, embedding and
  profile matching (no engine warm-up; an engine that is not ready
  reports `unavailable`).
- `latency_ms` -- from receipt of `audio_end` (or the `end` frame,
  disconnect or idle timeout that triggered the analysis) until the result
  is available to the waiting conversation. For enrollment turns it ends
  at analysis completion; storing the sample at `end` is not included.

| Status | Meaning |
|--------|---------|
| `identified` | Best profile reached `voice.speaker_id.threshold` and `voice.speaker_id.margin` |
| `unknown` | No profile qualified (`score`/`margin` still reported) |
| `too_short` | Less detected speech than `voice.speaker_id.min_duration_s` (reason `no_speech` when the VAD found none), or than `min_enroll_duration_s` while enrolling (reason `rejected_too_short`) |
| `no_profiles` | No profile has samples for the current model |
| `enrolled_sample` | Enrollment was armed; the confirmed turn was stored as a sample (`score` = similarity to the profile's centroid, `null` for its first sample). A sample that sounds like another profile is stored too, with `warning` `closer_to_other` |
| `rejected_sample` | Enrollment was armed; the sample guard rejected the turn (reason `rejected_inconsistent`: own score below `enroll_min_similarity`, once the profile has at least two accepted samples); nothing is stored and the sample does not count. Recorded in the recent results and enrollment counters only after `end` |
| `disabled` | `voice.speaker_id.enabled` is off (sent right after `start`) |
| `unsupported_audio` | Format other than 16 kHz / 16-bit / mono / PCM (sent right after `start`) |
| `unavailable` | Embedding engine not loaded (still loading, missing model or dependency); reason `engine_not_ready` while a warm-up is pending. While enrolling, reason `vad_not_ready` while the voice-activity detector is still loading (nothing is stored) |
| `error` | See `reason` |

`error` reasons: `no_conversation_id`, `invalid_conversation_id` (sent
right after `start`), `aborted`, `idle_timeout`, `processing_failed`,
`embedding_failed`, `profiles_unavailable`, `sample_not_stored`,
`enrollment_not_armed` (enrollment cancelled or expired before `end`),
`enrollment_unconfirmed` (idle timeout before `end` while enrolling),
`no_session`. Protocol violations (`start_required`, `duplicate_start`,
`invalid_message`, `message_too_large`) send an `error` result and close
with `1008`. A result decided at `start` is sent immediately; the server
then drains frames until `end`/`abort`/disconnect.

Server side: `container/app/api/routes/voice.py`, `container/app/voice/`
(tests: `container/tests/test_voice_ws.py`, `test_voice_core.py`).

---

## AI Task

### POST /api/ai_task

Run one Home Assistant `ai_task.generate_data` call (the HA bridge's AI-task
entity) as a non-streaming orchestrator turn with request source `ai_task`.
Classification, routing and device actions work as for a conversation turn,
so a task may switch devices. The classifier gets a context hint that the
message is an automation task expecting a text result (an LLM hint, not a
routing rule). When a single-agent turn ends in a domain agent's clarifying
question (`voice_followup` set, no error, no executed action), the task is
re-dispatched once to the general agent and its answer is returned
(`routed_agent` is then `general-agent`; trace span
`stateless_clarification_redispatch` with `from_agent` and `redispatch_ok`).
If that re-dispatch fails or returns no speech, the original question is
returned. Multi-intent and sequential-send turns are not re-dispatched. Flow
and exemptions: [Architecture -- AI task flow](architecture.md#ai-task-flow).

**Auth:** Bearer token. Per-IP rate limit shared with `/api/conversation`
(30/minute, `429`). Total request cap: 48 MiB (50,331,648 bytes) of JSON
body, enough for 4 base64-encoded images of 8 MiB each (about 44.7 MB) plus
the other fields; larger bodies, including chunked bodies without
`Content-Length`, return `413` as soon as the limit is exceeded.

**Request body:**

```json
{
  "task_name": "Front door check",
  "instructions": "Is there a package at the front door?",
  "structure": {
    "type": "object",
    "properties": {"package_present": {"type": "boolean"}, "summary": {"type": "string"}},
    "required": ["package_present"]
  },
  "attachments": [{"mime_type": "image/jpeg", "data": "<base64>"}],
  "conversation_id": "optional-conversation-id",
  "language": "en",
  "user_id": "optional-ha-user-id",
  "device_id": "optional-ha-device-id"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `task_name` | string | yes | Task name (1-200 characters). |
| `instructions` | string | yes | Task instructions (1-4000 characters). |
| `structure` | object | no | JSON schema of type `object` the result `data` must validate against (HA's voluptuous-openapi conversion). |
| `attachments` | list | no | Up to 4 images: `mime_type` must be `image/*` (`image/jpg` is normalized to `image/jpeg`), `data` is base64, at most 8 MB decoded per image. |
| `conversation_id` | string | no | Conversation id; AI-task turns are never stored in its history. |
| `language` | string | no | Language hint (default `en`; the `language` setting still applies). |
| `user_id` | string | no | HA user id of the caller (visibility and personalization like a conversation turn). |
| `device_id` | string | no | HA device id, when the task has one. |

**Response (200):**

```json
{
  "conversation_id": "abc123",
  "data": {"package_present": true, "summary": "A package is at the door."},
  "text": "A package is lying on the doormat.",
  "routed_agent": "general-agent",
  "action_executed": false
}
```

| Field | Type | Description |
|-------|------|-------------|
| `conversation_id` | string | Conversation identifier of the task turn. |
| `data` | object or string | With `structure`: a JSON object validated against it. Without: the result text (same as `text`). |
| `text` | string | Unmediated agent result text (no personality, no Markdown stripping). |
| `routed_agent` | string or null | Agent(s) that handled the task (comma-joined for multi-agent tasks). |
| `action_executed` | bool | True when the turn reports a successful Home Assistant action. |

A task routed to a timer that the timer agent delegates to Home Assistant's
built-in assistant cannot be honored; it returns `200` with a `text` stating
that this is not supported in AI tasks and `action_executed: false`.
A sensitive action (unlock, alarm arm/disarm, opening a garage door, gate or
door cover) is refused the same way -- `200`, a `text` explaining that it
needs a spoken or typed confirmation, `action_executed: false` -- unless the
entity is in `approval.allowlist_entities` (see
[Configuration](configuration.md#approval-settings)).

**Errors** (`{"detail": "..."}`):

- `400`: invalid input -- missing or invalid fields, `structure` that is not a
  valid JSON schema of type `object` (`jsonschema` `check_schema`), more than
  4 attachments, a non-image mime type, invalid base64, an image over 8 MB.
- `401`: missing or invalid API key.
- `413`: request body over 48 MiB.
- `503`: `Service not ready` (dispatcher not initialized).
- `502`: the orchestrator turn ended in an error (canned failure, all agents
  failed; the detail is the error text and the formatter is skipped), the
  vision step failed (including a configured `vision-agent` model
  that litellm reports as not supporting images; the detail names the model
  and the setting to change), the structured-output step failed (including a
  result that still does not validate after one repair attempt), or the
  orchestrator dispatch failed.

Server side: `container/app/api/routes/ai_task.py`,
`container/app/agents/task_vision.py`, `container/app/agents/task_formatter.py`
(tests: `container/tests/test_ai_task.py`).

---

## OpenAI-compatible API

OpenAI chat-completions surface for clients such as Open WebUI
(`container/app/api/routes/openai_compat.py`). Each real turn is dispatched
to the orchestrator exactly like `POST /api/conversation`; the trace source
is `openai`. See [Deployment -- Open WebUI](deployment.md#open-webui).

### GET /v1/models

**Auth:** Bearer token (container API key)

Returns one model:

```json
{"object": "list", "data": [{"id": "ha-agenthub", "object": "model", "created": 1767225600, "owned_by": "ha-agenthub"}]}
```

### POST /v1/chat/completions

**Auth:** Bearer token (container API key). Real chat turns share the conversation rate limit (30 requests/minute per IP, `429` when exceeded); background-task requests are answered first and do not count against it.

**Request body:** OpenAI shape; only `messages` and `stream` are used, other fields are ignored.

- The text of the **last `user` message** is the turn (list content concatenates its `text` parts). System messages and earlier history are ignored; the server-side history keyed by the conversation id is authoritative.
- Errors raised by the endpoint use `{"error": {"message": "...", "type": ..., "code": ...}}`: empty text `400` code `empty_message`; text longer than the `POST /api/conversation` `text` limit (500 characters) `400` code `text_too_long` (type `invalid_request_error`); dispatcher not ready `503` code `service_unavailable` (type `server_error`). `401` and `429` use `{"detail": "..."}`.
- Language: the `language` setting, same as the dashboard chat (`auto` = detect from the user input; `en` when unset).

**Headers read (Open WebUI):**

| Header | Use |
|--------|-----|
| `X-OpenWebUI-Chat-Id` | Conversation id `owui-<chat id>` (truncated to 64 characters). Without it every turn gets a fresh id (`owui-<random hex>`) and runs without server-side history, and sensitive actions (unlock, alarm arm/disarm, opening a garage door, gate or door) are refused instead of asking for approval. |
| `X-OpenWebUI-User-Id` | Records the user in `external_user_mappings` (source `openwebui`) and passes the mapped Home Assistant user id as `user_id`; unmapped users run without `user_id`. Mapping errors never fail the request. |
| `X-OpenWebUI-User-Name`, `X-OpenWebUI-User-Email` | Stored as display metadata for the Persons page. |
| `X-OpenWebUI-Task` | Marks an Open WebUI background task (see below). Empty values, unrendered `{{...}}` placeholders and `none`/`null`/`false`/`undefined` (case-insensitive) mean "no task". |

**Background tasks** are answered with a stub and never reach the orchestrator. A request is a task when `X-OpenWebUI-Task` names a task or the last user message starts with `### Task:` (then the type is inferred from the task text: title, tags, follow-up, search queries).

| Task | Stub content |
|------|--------------|
| `title_generation` | `{"title": "<first 6 words of the chat request>"}` (`"Chat"` when not derivable or detected by prefix only) |
| `tags_generation` | `{"tags": []}` |
| `follow_up_generation` | `{"follow_ups": []}` |
| `query_generation` | `{"queries": []}` |
| other | empty string |

**Text-chat behavior:** `openai` turns never get a filler (no filler LLM call, no wait for the filler threshold before the first token) and never request a voice follow-up (`voice_followup` is `false` in the turn result and the trace); a clarifying question is still remembered so the typed answer is handled as a follow-up.

**Response (`stream: false`):** `chat.completion` object with `choices[0].message = {"role": "assistant", "content": <speech>}` (surrounding whitespace stripped), `finish_reason: "stop"` and zeroed `usage`.

**Response (`stream: true`):** `text/event-stream` of `chat.completion.chunk` events, ended by `data: [DONE]`. Errors detected before streaming starts (`400`, `401`, `429`, `503`) are returned as normal JSON error responses; once streaming has started the status is `200` and later failures are streamed as content. The first chunk carries `delta.role = "assistant"`; the last chunk has an empty delta and `finish_reason: "stop"`. Mapping from the internal stream: filler and status frames are skipped; leading whitespace is dropped (content starts at the first non-whitespace character, including `mediated_speech` and error fallbacks); `mediated_speech` is emitted only when no non-whitespace tokens were streamed; a terminal error is streamed as content only when nothing else was sent.

---

## Logs Ingest

### POST /api/logs/ingest

Accept a batch of log records shipped by the HA integration (opt-in `ship_logs` option). Records are appended to the in-memory log buffer with a `source: "ha"` marker and are visible via `GET /api/admin/logs`; WARNING and above are also persisted and restored after a container restart.

**Auth:** Bearer token

**Limits:** Max 100 records per request, max 256 KB request body, 120 requests/minute per IP.

**Request body:** JSON array of log records:

```json
[
  {
    "timestamp": "2026-01-01T12:00:00.123456+00:00",
    "level": "INFO",
    "name": "custom_components.ha_agenthub.conversation",
    "message": "Processing user request",
    "lineno": 380,
    "module": "conversation",
    "funcName": "_async_handle_message",
    "trace_id": "0123abcd5678ef01",
    "conversation_id": "01JABC"
  }
]
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `timestamp` | string | yes | ISO 8601, must be timezone-aware. |
| `level` | string | yes | One of `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` (uppercase). |
| `name` | string | yes | Logger name (max 128 chars). |
| `message` | string | yes | Formatted message (max 2000 chars). |
| `lineno` | int | no | Source line number (default 0). |
| `module` | string | no | Source module name (default `""`). |
| `funcName` | string | no | Source function name (default `""`). |
| `trace_id` | string \| null | no | Container per-turn trace id (max 64 chars). |
| `conversation_id` | string \| null | no | HA conversation id (max 64 chars). |

**Response:** `200 {"accepted": N}`

**Errors:** `401` invalid/missing Bearer token; `413` body over 256 KB; `422` schema validation failure; `429` rate limit exceeded; `503` log buffer unavailable.

---

## Admin -- Settings

### GET /api/admin/settings

Get settings grouped by category. The response omits `custom_openai_provider.headers` because
custom headers can contain credentials.

**Auth:** Admin session

**Response:**

```json
{
  "settings": {
    "cache": [
      {"key": "cache.routing.semantic_threshold", "value": "0.92", "value_type": "float", "category": "cache", "description": "..."}
    ],
    "embedding": [...],
    "entity_matching": [...]
  }
}
```

### PUT /api/admin/settings

Update multiple settings. All keys are validated before any write.

Both settings PUT routes reject `custom_openai_provider.base_url` and `custom_openai_provider.headers`
with HTTP 400. Use `PUT /api/admin/llm-providers/custom-openai` to update the endpoint and its credentials together.

**Auth:** Admin session

**Request body:** `items` is a non-empty map of existing setting keys (max 128 characters) to values.

```json
{
  "items": {
    "cache.routing.semantic_threshold": "0.90",
    "cache.action.semantic_threshold": "0.90"
  }
}
```

**Response:** `{"status": "ok"}`. An unknown key or an invalid value returns `400`; an empty or malformed `items` returns `422`. Values are checked against the stored `value_type` (`int`, `float`, `bool`; empty strings are rejected). `memory.scope` accepts `user` or `global`, `memory.wait_mode` accepts `best_effort` or `blocking`, `mediation.reasoning_effort` and `mediation.merge_reasoning_effort` accept empty (inherit the orchestrator agent config), `none`, `low`, `medium` or `high`, and the numeric `voice.speaker_id.*` keys are range-checked.

### PUT /api/admin/settings/{key}

Update a single existing setting. The type and category come from the stored row.

**Auth:** Admin session

**Request body:**

```json
{
  "value": "0.90"
}
```

**Response:** `{"status": "ok", "key": "<key>"}`. A missing `value` returns HTTP 200 with `{"status": "error", "detail": "Missing value"}`; an unknown key or an invalid value returns `400` (same validation as `PUT /api/admin/settings`).

---

## Admin -- Agents

### GET /api/admin/agents

List all registered agents with their configuration.

**Auth:** Admin session

**Response:**

```json
{
  "agents": [
    {
      "agent_id": "light-agent",
      "name": "Light",
      "description": "Lighting control",
      "enabled": true,
      "model": "openrouter/openai/gpt-4o-mini",
      "timeout": 5,
      "temperature": 0.2,
      "max_tokens": 1024
    }
  ]
}
```

### GET / PUT /api/admin/agents/{agent_id}

Read or partially update one `agent_configs` row. PUT accepts any of
`enabled`, `model`, `timeout`, `temperature`, `max_tokens`,
`max_iterations`, `description`, `reasoning_effort`; omitted fields are
unchanged. `reasoning_effort` is forwarded to the provider as given (not
validated); the dashboard offers `none`, `low`, `medium`, `high`, and
`""` (stored as null = Default, parameter not sent). See
[Agent Configuration](configuration.md#agent-configuration).

Auth: admin session.

### GET /api/admin/persons

List Home Assistant persons.

Auth: admin session.

### GET /api/admin/external-users

List users seen through the OpenAI-compatible API, most recently seen first.
Optional query `source` (e.g. `openwebui`). Each row: `source`,
`external_user_id`, `display_name`, `email`, `ha_user_id`, `first_seen_at`,
`last_seen_at`, `updated_at`.

Auth: admin session.

### PUT /api/admin/external-users/{source}/{external_user_id}

Body `{"ha_user_id": "<id>" | null}`. A non-null id must equal the `user_id`
attribute of a Home Assistant `person.*` entity (`400` otherwise); `null`
clears the mapping. Unknown user: `404`. Returns `{"ok": true, "ha_user_id": ...}`.

Auth: admin session.

### DELETE /api/admin/external-users/{source}/{external_user_id}

Forget the user and its mapping (`404` when unknown). The row is recreated on
the user's next request.

Auth: admin session.

### GET /api/admin/agents/{agent_id}/prompt

Read the prompt file `container/app/prompts/<agent_id without "-agent">.txt`. Returns `{"agent_id", "filename", "content"}`; `400` for an invalid id (allowed: letters, digits, `_`, `-`), `404` when the file does not exist.

### PUT /api/admin/agents/{agent_id}/prompt

Body `{"content": "<text>"}`. Writes the same prompt file (creating it when missing) and returns `{"status": "ok", "agent_id", "filename"}`; `400` for an invalid id.

Auth: admin session.

---

## Admin -- Custom Agents

### GET /api/admin/custom-agents

List all custom agents.

### POST /api/admin/custom-agents

Create a custom agent (`201`; `409` when the name exists; `422` for an invalid name or field). The stored name is normalized to a lowercase slug
and the runtime agent ID is `custom-{name}`. Creation also creates the
matching `agent_configs` row used by LLM calls, synchronizes MCP tool
assignments into `agent_mcp_tools`, and synchronizes entity visibility
rules into `entity_visibility_rules`.

**Request body:**

```json
{
  "name": "weather-agent",
  "description": "Weather information",
  "system_prompt": "You are a weather assistant...",
  "model_override": "openrouter/openai/gpt-4o-mini",
  "timeout_sec": 90,
  "mcp_tools": [{"server_name": "duckduckgo-search", "tool_name": "web_search"}],
  "entity_visibility": [{"rule_type": "domain_include", "rule_value": "weather"}],
  "intent_patterns": ["weather", "forecast", "temperature outside"]
}
```

If `model_override` is omitted, the custom agent copies practical LLM
defaults from `general-agent` so dispatch can use the normal config
lookup path without manual database edits.

`timeout_sec` is optional. When supplied on create or update it must be a
finite positive number; booleans, zero, negative, nonnumeric, and nonfinite
values return HTTP 422. On create, omission or `null` uses the loader's normal
default. On update, omission preserves the existing value and `null` removes
the override so the loader default applies.

### GET /api/admin/custom-agents/{name}

Get a single custom agent.

### PUT /api/admin/custom-agents/{name}

Update a custom agent. Partial updates are supported; include only fields
to change. Supplying `model_override`, `mcp_tools`, `entity_visibility`,
or `enabled` updates the matching runtime stores after the custom-agent
row is saved. Disabling an agent keeps its config row with
`enabled=false` and clears active MCP and visibility assignments until it
is enabled again.

### DELETE /api/admin/custom-agents/{name}

Delete a custom agent. Deletion removes the custom-agent row, the matching
`agent_configs` row, active MCP assignments, and active visibility rules,
then reloads the custom-agent registry.

---

## Admin -- MCP Servers

### GET /api/admin/mcp-servers

List all MCP servers with connection status.

### POST /api/admin/mcp-servers

Add a new MCP server. `transport` is `stdio` or `sse` (`400` otherwise); `409` when the name exists. Returns `201` with `{"name", "connected"}`.

**Request body:**

```json
{
  "name": "my-tools",
  "transport": "stdio",
  "command_or_url": "python my_mcp_server.py",
  "env_vars": {"API_KEY": "..."},
  "timeout": 30
}
```

### DELETE /api/admin/mcp-servers/{name}

Remove an MCP server. `404` when unknown; `403` for the built-in servers `duckduckgo-search` and `wikipedia-search`.

### GET /api/admin/mcp-servers/{name}/tools

List discovered tools for a specific MCP server.

## Admin -- MCP Agent Tools

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/mcp-servers/agent-tools-summary` | Summary of MCP tool assignments across all agents. |
| GET | `/api/admin/mcp-servers/agent-tools/{agent_id}` | List MCP tools assigned to a specific agent. |
| POST | `/api/admin/mcp-servers/agent-tools/{agent_id}` | Assign an MCP tool to an agent. |
| DELETE | `/api/admin/mcp-servers/agent-tools/{agent_id}/{server_name}/{tool_name}` | Remove an MCP tool assignment from an agent. |

Auth: admin session.

---

## Admin -- Entity Index

### GET /api/admin/entity-index/stats

Get entity index statistics with per-domain breakdown.

**Response:**

```json
{
  "count": 150,
  "last_refresh": "2025-01-15T10:30:00",
  "domains": {"light": 45, "switch": 30, "climate": 5},
  "embedding": {},
  "sync": {},
  "sync_interval_minutes": 30
}
```

`embedding` and `sync` are objects (embedding model info and status; sync counters). Without an index the response is `{"count": 0, "status": "not_initialized", "domains": {}, "embedding": null, "sync": {}}`.

### POST /api/admin/entity-index/refresh

Force a full entity index resync from a fresh Home Assistant snapshot. Like the periodic resync, it is a diff sync that keeps WebSocket updates applied while the snapshot was fetched. Response: `{"status": "ok", "count": <snapshot size>, "added", "updated", "removed", "unchanged"}`.

---

## Admin -- Entity Visibility

### GET /api/admin/entity-visibility/{agent_id}

Get visibility rules for an agent.

### PUT /api/admin/entity-visibility/{agent_id}

Set visibility rules for an agent. Valid `rule_type` values: `domain_include`, `domain_exclude`, `area_include`, `area_exclude`, `entity_include`, `device_class_include`, `device_class_exclude` (`422` otherwise). Returns `{"agent_id", "rules_count"}`.

**Request body:**

```json
{
  "rules": [
    {"rule_type": "domain_include", "rule_value": "light"},
    {"rule_type": "area_include", "rule_value": "bedroom"}
  ]
}
```

### GET /api/admin/entities

List all Home Assistant entities grouped by domain and area.

---

## Admin -- Cache

The action cache was named "response cache" in 0.20.x and earlier.
Current endpoints accept only the canonical tier values `routing` and
`action` (`export` additionally accepts `all`); the legacy `response`
alias is no longer accepted. The export envelope uses
`format_version: 4`; older envelopes (format_version 3 and below,
including `tiers.response` shapes) are rejected on import.

### GET /api/admin/cache/stats

Get cache statistics per tier: `{"routing": {...}, "action": {...}}`.
The `action` object additionally carries `deletions` (action-row
deletion counts by reason since process start, e.g. `registry_event`,
`entity_name_changed`, `visibility_rejected`, `validator`, `manual_delete`, `flush`,
`startup_legacy_schema`) and `deletions_deferred_index_not_ready`
(visibility rejections kept because the entity index had not loaded its
first snapshot).

### GET /api/admin/cache/entries

Browse/search cache entries.

**Query parameters:**
- `tier` -- `routing` or `action` (default: `routing`)
- `search` -- Text filter
- `page` -- Page number (default: 1)
- `per_page` -- Results per page (default: 50, max: 200)

### POST /api/admin/cache/flush

Flush cache entries.

**Request body:**

```json
{
  "tier": "routing"
}
```

Omit `tier` or set to `null` to flush all tiers. Accepted values:
`routing` or `action`.

### GET /api/admin/cache/export

Streams a JSON envelope (`format_version: 4`) of one or more cache
tiers.

**Query parameters:**
- `tier` -- `routing`, `action`, or `all` (default: `all`)

### POST /api/admin/cache/import

Multipart upload that restores cache entries from an envelope.

**Form fields:**
- `file` -- the JSON envelope (max 50 MiB, `413` above)
- `mode` -- `merge` (default) or `replace`
- `tiers` -- CSV of tier names (`routing`, `action`; default both)
- `re_embed` -- boolean, accepted and currently ignored

The envelope shape is `{"format_version": 4, "schema_version": 4,
"exported_at", "source_app_version", "embedding_model", "tiers":
{"routing": [<entry>, ...], "action": [<entry>, ...]}}`. Only
`format_version: 4` with `schema_version: 4` is accepted (`400`
otherwise); older exports must be regenerated. Action entries
must carry `schema_version: 6` with origin provenance; older action
entries are skipped. When the
embedding model recorded in the envelope differs from the active one,
the import emits a warning (routing semantic matching relies on
embeddings, so consider flushing the routing tier after a model
switch).

**Response:** `{"status": "ok", "mode", "format_version", "tiers": {"<tier>": {"imported", "skipped", "re_embedded", "warnings"}}, "warnings"}`. An invalid `mode`, no supported tier, an unreadable upload or an invalid envelope returns `400`.

### DELETE /api/admin/cache/entries/{entry_id}

Delete a single cache entry by its ID.

**Query parameters:**
- `tier` -- `routing` or `action` (default: `routing`; pass
  `tier=action` to delete an action-cache entry)

Auth: admin session. Added in 1.19.4.

### POST /api/admin/cache/validate

Trigger an on-demand validation sweep of the action cache.
The validator samples entries and uses an LLM judge to detect stale
or incorrect cached responses. Results are written to the validation
history.

### GET /api/admin/cache/validate/history

Return recent cache-validation results, including run time, sample
count, and any flagged entries.

### GET /api/admin/cache/validate/history/{run_id}/entries

Return the per-entry audit trail of one validation run, paginated.

Query params: `page` (default 1, min 1), `per_page` (default 50, 1-200).

Response: `{"status": "ok", "entries": [...], "total", "page", "per_page", "pages"}`.

Each audit entry records `run_id`, `entry_id`, `query_text`, `language`,
`agent_id`, `service`, `entity_id`, the final `verdict`
(`consistent | correct_response | keep_original | invalidate | no_action | error`;
`keep_original` = flagged, but no different reply could be produced, e.g.
the row's language is unknown, so the stored reply is kept unchanged), the raw
`llm_verdict` where available, `old_response_text` / `new_response_text`
and `old_original_response_text` / `new_original_response_text`, a `deleted`
flag, and `created_at`. Rows older than
`cache.validator.audit_retention_days` (default 90) are pruned after each run.

---

## Admin -- Home Assistant connection

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/ha-connection` | Read the current HA URL (token redacted). |
| PUT | `/api/admin/ha-connection` | Update HA URL and/or Long-Lived Access Token. |
| POST | `/api/admin/ha-connection/test` | Validate a candidate URL/token pair without persisting. |

Auth: admin session.

## Admin -- Container API key

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/container-api-key` | Report whether an API key is set. |
| PUT | `/api/admin/container-api-key` | Replace the stored API key with a caller-supplied value (body `{"api_key"}`, at least 16 characters, else `422`). |
| POST | `/api/admin/container-api-key/rotate` | Generate a new API key server-side and return it once. |

Auth: admin session.

## Admin -- Entity matching weights

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/entity-matching-weights` | Return `{"weights": {key: value}}` for the four signals `weight.levenshtein`, `weight.jaro_winkler`, `weight.phonetic`, `weight.alias`. |
| PUT | `/api/admin/entity-matching-weights` | Update weights from a flat `{key: value}` map (or under `items`); other keys are ignored. |

Auth: admin session.

## Admin -- LLM providers

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/llm-providers` | Read provider status (keys and headers are never returned; only configured flags, custom provider name/URL). |
| GET | `/api/admin/llm-providers/configured` | List provider ids that have stored credentials. |
| PUT | `/api/admin/llm-providers` | Set a standard provider's API key. |
| PUT | `/api/admin/llm-providers/custom-openai` | Create or update the custom provider: `name`, `base_url` required; `api_key` and `extra_headers` optional. |
| PUT | `/api/admin/llm-providers/ollama` | Update Ollama provider config (special endpoint for local inference). |
| GET | `/api/admin/llm-providers/{provider}/models` | List the models the provider offers (`?refresh=true` bypasses the cache). |
| POST | `/api/admin/llm-providers/test` | Validate credentials by listing the provider's models; nothing is persisted. |
| DELETE | `/api/admin/llm-providers/{provider}` | Delete the stored API key of `openrouter`, `groq`, `anthropic`, `cerebras` or `custom_openai` (other ids `400`); `custom_openai` also clears the custom provider name, base URL and headers. |

**Custom provider semantics (PUT `/api/admin/llm-providers/custom-openai`)**

The table applies when the base URL stays the same, ignoring trailing slashes.
Changing it removes the previous key and extra headers before saving the
new endpoint. Supply any credentials needed for the new URL in that request.

| Field | Omitted/empty | Nonempty | Null/invalid |
|------|---------------|----------|--------------|
| `api_key` | Stored key is kept; no secret write | Replaces the stored key | `null` rejected with 422 |
| `extra_headers` | Omitted or `null`: stored headers are kept | `{}` clears; any other map replaces the complete stored map (no merge) | A non-object value is rejected with 422 |

`name` and `base_url` are always written on success. GET never returns the stored key or headers; a provider is `configured` only when both a stored key and base URL exist.

**Model listing (GET `/api/admin/llm-providers/{provider}/models`):**

`provider` is one of `openrouter`, `groq`, `anthropic`, `cerebras`, `custom_openai`, `ollama`; any other value
returns 404. Provider-side failures always return HTTP 200 with `status: "error"`.

```json
{"provider": "anthropic", "status": "ok", "cached": false, "fetched_at": "2026-10-17T08:00:00+00:00",
 "models": [{"id": "claude-opus-5-5", "name": "Claude Opus 5.5", "model": "anthropic/claude-opus-5-5"}]}
{"provider": "anthropic", "status": "error", "error_kind": "auth", "detail": "Authentication failed (HTTP 401). Check the API key.", "models": []}
```

- `model` is the litellm model string to store in agent configs (`<provider>/<id>`, e.g.
  `openrouter/openai/gpt-4o-mini`, `ollama/llama3:latest`, `custom_openai/my-model`).
- Sources: Anthropic `GET /v1/models` (paginated, API order, newest first); Groq and Cerebras `GET /models`;
  OpenRouter `GET /api/v1/models` after validating the key via `GET /api/v1/key` (fallback `/api/v1/auth/key`);
  Ollama `GET {ollama_base_url}/api/tags`; custom provider `GET {base_url}/models` with the stored key and extra
  headers. All lists except Anthropic are sorted by `id`. Each HTTP call times out after 15 s.
- `error_kind`: `not_configured` (no stored key or base URL), `auth` (HTTP 401/403), `unsupported` (custom
  endpoint answers `/models` with 404/405), `unreachable` (connect error, DNS failure, timeout),
  `provider_error` (any other non-2xx or malformed response). `detail` never contains the key.
- Successful results fetched with the stored credentials are cached per provider for 1 hour (`cached: true`
  on a hit; `fetched_at` is the original fetch time). Storing or deleting a provider key, or changing
  `ollama_base_url` / `custom_openai_provider.*`, drops that provider's entry.

**Provider test (POST `/api/admin/llm-providers/test`):**

Body `{"provider": "...", "api_key": "<optional candidate key>", "model": "<optional>"}`. Without `api_key` the
stored key is used. The test lists the provider's models (uncached) instead of sending a completion; it always
returns HTTP 200.

```json
{"status": "ok", "detail": "Connection OK, 42 models available.", "model_count": 42}
{"status": "error", "error_kind": "auth", "detail": "Authentication failed (HTTP 401). Check the API key."}
```

`error_kind` uses the values above; an unknown `provider` returns `unsupported`. For `custom_openai` endpoints
without `/models` (`unsupported`), a given `model` (bare or `custom_openai/`-prefixed) triggers a one-token completion test instead (30 s timeout); its success response has
`model_count: null`. Without `model`, the `unsupported` error asks for one.

Auth: admin session.

## Admin -- Agents (visibility)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/agents/visibility-summary` | Per-agent counts of effective entity visibility rules. |

Auth: admin session. See also `/api/admin/agents` (above) and
`/api/admin/entity-visibility/{agent_id}` for editing rules.

## Admin -- Timers

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/timers` | Pending timers and alarms. Returns `{"timers": [...], "alarms": [...], "timezone": ...}`. `timers` entries: `id`, `logical_name`, `kind`, `duration_seconds`, `remaining_seconds`, `fires_at`, `origin_area`, `origin_device_id`, `origin_label`, `state`. `alarms` holds internal alarms (`source` `internal`, `entity_id` `agenthub_alarm:<id>`, `name`, `state`, `fires_at`, `briefing`, `is_recurring`, `recurrence`, origin fields) and legacy `input_datetime` helpers (`source` `ha_legacy`). `timezone` is the Home Assistant IANA zone (`null` when unknown); internal alarm times in `state` are formatted in that zone. |
| GET | `/api/admin/timers/history` | Finished timers and alarms (`fired`, `expired`, `cancelled`) of the last 30 days, newest first. Query `limit` 1-500 (default 100). Returns `{"history": [...], "retention_days": 30}`; each entry has `id`, `logical_name`, `kind`, `state`, `duration_seconds`, `fires_at`, `ended_at`, `origin_label`. |
| GET | `/api/admin/timers/recently-expired` | Compatibility endpoint (returns empty list). |
| GET | `/api/admin/timers/satellites` | Returns `{"satellites": [...]}` for origins visible to `timer-agent`, sorted by label and device ID. Each device has `device_id`, `label` and `assist_satellites` sorted by `entity_id`. Each satellite reports `entity_id`, nullable `area_id` and three nullable booleans `available`, `supports_announce`, `supports_start_conversation`. `null` means unknown. A failed state read leaves indexed devices eligible with unknown status. |
| POST | `/api/admin/timers` | Create a timer or internal alarm (`201`, `{"status": "ok", "id"}`). Body: `logical_name` (1-128 characters), `kind` (`plain`, `notification`, `delayed_action`, `sleep`, `snooze`, `alarm`), `duration_seconds` (required and positive unless `kind` is `alarm`), `fires_at` (future Unix timestamp, required for `alarm`), optional `origin_device_id`, `origin_area`. `422` for invalid input, `503` without a scheduler. |
| PATCH | `/api/admin/timers/{timer_id}` | Update a pending timer or alarm. Body (at least one): `logical_name` (1-128 characters), `fires_at` (future Unix timestamp), `duration_seconds` (positive); alarms only: `briefing`, `is_recurring`, `recurrence` (`freq` `daily` or `weekly`, `interval` >= 1, `byweekday` MO..SU, required for weekly; `is_recurring=false` clears it). Returns `{"status": "ok"}`; `404` when not found or not pending, `422` for invalid or empty bodies and alarm-only fields on timers, `503` without a scheduler. |
| DELETE | `/api/admin/timers/{timer_id}` | Cancel a pending timer or alarm. Returns `{"status": "ok", "cancelled": <count>}`; `404` when not found or already completed, `503` without a scheduler. |

Auth: admin session.

## Admin -- Memory

`/api/admin/memory/{section}` uses the [admin session](#admin-endpoints). `household` is shared. `personal` and `preferences` require a [deployment binding](configuration.md#environment-variables) for the signed login or return 403. Clients cannot supply an owner.

- `GET /api/admin/memory/{section}` returns `{items, personal_available}` with `Cache-Control: no-store`. Facts have `id`, `topic` and `value`. Preferences have `id`, `kind`, `room` and `value`.
- `PATCH /api/admin/memory/{section}/{entry_id}` accepts only `{"value":"..."}`. Supply a single nonblank line of plain text, up to 240 characters for a fact or 160 for a preference. Invalid input returns 422. Reload after saving to get the new ID.
- `DELETE /api/admin/memory/{section}/{entry_id}` removes one entry. Both writes return `{"ok":true}` on success or 409 when the ID is stale or unavailable in this scope.

## Admin -- Satellites

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/satellites` | Overview of Assist satellites for the Satellites page. Returns `{"registry_loaded", "satellites": [...], "unlinked_music_assistant_players": [...], "media_players": [...], "orphaned_profiles": [...]}`. `registry_loaded` is `false` until the HA entity registry has loaded once. One `satellites` entry per HA device that owns a visible `assist_satellite` entity, sorted by name: `device_id`, `name` (device name, else the ID), `area_id` (the satellite entity's area, else the device's), `area_name`, nullable `available` (`true` when any satellite entity is available, `false` when all are unavailable), `assist_satellites` (`entity_id`, `name`, `state`, nullable `available`, `supports_announce`, `supports_start_conversation`, `visible_to` with `timer-agent`), `players` (`entity_id`, `name`, `platform`, `state`, nullable `available`, `relation`, `source_entity_id`, `visible_to` with `media-agent` and `music-agent`), `assistant_volume` (ESPHome Assistant Volume numbers on the device: `entity_id`, `name`, `visible_to`) and `activity` (`last_at` as ISO 8601 UTC, `last_duration_ms`, `turns`, `window_days` = 7 and `agenthub` from `trace_summary`, or `null` when the query fails). `relation` is `device` (on the satellite's device), `linked` (the profile's `linked_player`, an indexed player not hidden in HA; `source_entity_id` names the device's own player when it has exactly one; never replaces `device`), `music_assistant` (a Music Assistant player linked to a player of the device, named in `source_entity_id`) or `room` (another indexed player in the satellite's area). Players are sorted by relation in that order. Each satellite also carries `profile` (nullable `preferred_player` and `linked_player`, plus `timer_escalation` when configured); a player named as `linked_player` is left out of `unlinked_music_assistant_players`. `media_players` lists every indexed `media_player` as a choice for the preferred player: `entity_id`, `name`, `area_name` (the entity's area, else its device's), `platform`, nullable `available`, `visible_to` with `media-agent` and `music-agent`; sorted by area (none last), then name. `orphaned_profiles` lists stored profiles whose device is no longer a satellite (`device_id`, `profile`); it is empty unless the registry was loaded and read on this request. `unlinked_music_assistant_players` lists visible Music Assistant players that are neither linked to an HA player nor on a satellite device: `entity_id`, `name`, `player_id` (registry unique ID), `reason`, `candidates`, `device_id`, `area_id`, `area_name`, `manufacturer`, `model`. `reason` is `source_hidden`, `source_not_registered`, `mac_ambiguous` (`candidates` lists the ESPHome players sharing the MAC), `mac_without_esphome_player` or `unrecognized_player_id`. `null` means unknown; HA, index and database failures degrade fields instead of failing the request. |
| GET | `/api/admin/satellites/timers?device_id=…` | Read a native timer snapshot for one satellite. Requires a device ID matching `[A-Za-z0-9_-]{1,64}`. |
| GET | `/api/admin/satellites/speaker-results` | On-demand comparison for visible Assist devices. Returns `window_days` (7) and `devices` with `device_id` and `counts` (`identified`, `unknown`, `too_short`, `timeout`, `other`). Null counts mean no retained results for the device. Only the last valid orchestrator `speaker_id` result on each HA trace counts. No names or recordings. Returns 503 on registry or database failure. |
| GET | `/api/admin/satellites/pipelines` | List Assist pipelines on demand. Returns `pipelines` with `id` and `name`, and nullable `preferred_pipeline` (ID). |
| GET | `/api/admin/satellites/pipeline-timings?pipeline_id=…` | Read recent Assist stages for one pipeline. Required `pipeline_id` is 1–128 characters. Returns `runs` and `partial` as described below. |
| PUT | `/api/admin/satellites/{device_id}/profile` | Replace one satellite's whole profile; a missing key means null. Body accepts nullable `preferred_player`, `linked_player` and `timer_escalation` (see below); unknown keys, a `device_id` outside `[A-Za-z0-9_-]{1,64}` or an ID that is not `media_player.<object_id>` return 422. A body that clears every field skips all further checks, so profiles of removed devices can be deleted. Otherwise, once the registry is loaded, a device without a visible `assist_satellite` entity returns 404; a player missing from the entity index or a `linked_player` on the same device returns 400; an unavailable entity index returns 503. A profile with every field unset deletes the stored row. Returns `{"device_id", "profile"}`. |

**Multiroom diagnostics.** In `GET /api/admin/satellites`, each `satellites[].players[]` entry with `platform` set to `music_assistant` includes a read-only `multiroom` snapshot.

- `grouping_supported` is a boolean or `null` when Home Assistant provides no capability information. Support alone cannot establish compatibility between players.
- `role` is `leader`, `member`, `solo` or `unknown`. `leader` and `members` use display names, including the leader in the member list. A solo player has `leader: null` and `members: []`. Hidden or unverifiable membership leaves both fields `null`.
- `active_queue` is the queue ID. `floor` and `labels` give the floor name and label names of the player's Home Assistant area. Unavailable values are `null`.
- `transfer` estimates the player's current eligibility as `source`, `destination`, `unavailable`, `hidden`, `grouped`, `busy` or `unknown`. Reading the snapshot never attempts a transfer.

**Timer reminders in the satellite profile.** Set `timer_escalation` to `{"target_device_id": "other_device", "delay_seconds": 30}` on the source. The target uses the same device ID format as the path. The delay is an integer from 5 to 600 seconds and defaults to 30. Invalid values or unknown fields return 422. Include both existing player settings on replacement. Omission or `null` disables reminders and the response then omits `timer_escalation`. Explicit `null` with unchanged player settings allows disabling even when a device is offline.

A new or changed reminder needs a unique source satellite and dedicated ringing sensor visible to `timer-agent`, plus a different visible satellite with announcement support. Self-targets, ambiguous or denied links and unsupported announcements return 400. Missing registry or index data and unverifiable or offline destination states return 503. A missing source device in the loaded registry returns 404.

**Native timer snapshot** (`Cache-Control: no-store`). The admin request checks one device against the timer agent's visibility rules and never presses a button or changes a timer.

- `device_id`, `satellite`, `timer_list`, `ringing_sensor` and `stop_button` describe the device and its four entity checks. Each check returns `entity_id` and `status` (`ready`, `missing`, `ambiguous`, `not_visible`, `unavailable`, `error` or `read_only` for a list without creation support). An unresolved or denied ID is `null`.
- `can_create` and `can_stop` indicate the available controls. `ringing` is a boolean or `null` when unknown.
- `timers` contains `name` (nullable), `status` (`active` or `paused`), `remaining` and `created_duration` in seconds rounded up. `[]` means no current countdowns. `null` means a reading was unavailable or failed.
- Invalid or missing device IDs return 422. No unique visible satellite returns 404. Missing dependencies, an untrusted registry, a failed satellite visibility check or an eight-second timeout return 503.

`activity.agenthub` contains `samples`, `p50_ms` and `p95_ms` for the originating device ID.
Each sample spans the earliest trace span start to the latest span end. Speech recognition,
synthesis and playback are outside this interval. Both percentiles use nearest rank on
finite, nonnegative durations, including zero. With no samples both percentiles are `null`.
`turns` includes requests without a duration. `last_duration_ms` stays `null` if the latest
request has no valid duration, even when earlier requests have one.

The timing endpoint inspects up to ten recent Home Assistant debug runs, with at most
three detail reads in flight per request. Each completed, error-free run with a measured
stage and visible satellite origin returns `device_id`, UTC `started_at` and the nullable
timings below, newest first. A supplied satellite entity must be visible.
Without one, the intent device ID must belong to a visible satellite. Conflicting identities
are skipped. `stt_ms`, `intent_ms` and `tts_ms` use each stage's start and end events.
The HA intent interval includes HA overhead.

Three additional durations use the top-level timestamp of a single `stt-vad-end` event
during STT as their common origin. Missing, invalid or ambiguous speech end leaves all
three `null`. Missing endpoints leave the corresponding value `null`. Zero is valid.

- `vad_to_stt_ms` ends at `stt-end`.
- `vad_to_stream_ms` ends at the first `intent-progress` with `data.tts_start_streaming`
  set to boolean `true` during intent processing. The stream can begin with filler.
- `vad_to_tts_end_ms` ends at `tts-end`. A TTS result can be a stream URL and does not
  confirm playback.

`partial` is true if some detail reads failed. An empty history or no matching runs yields
an empty list. Both diagnostic endpoints return 503 on an unavailable HA connection or
an eight-second timeout. The timing endpoint also returns 503 for unavailable registry or
debug history, including denied HA admin access or failure of all requested detail reads.

Auth: admin session.

## Admin -- Voice profiles

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/voice/status` | `enabled`, `engine` (`ready`/`loading`/`unavailable`), `engine_error`, `model`, `vad` (voice-activity detector state, same values), `vad_state` (`ready`, `pending` = not started or loading, `failed` = load failed or sherpa-onnx missing) and `vad_error`, armed `enrollment` (`profile_id`, `name`, `remaining`, `collected`, `rejected`, `last_rejection` (`reason`, `at`) or `null`, `warnings` (accepted samples of this session with a `warning`), `last_warning` (`warning`, `name`, `score`, `at`) or `null`, `replaced` (outlier samples of this session deleted and replaced, at most 3), `last_replaced` (`sample_id`, `score` = leave-one-out score, `at`) or `null`, `expires_at`) or `null`, and `recent` (last 20 results, newest first: `timestamp`, `status`, `profile_id`, `name`, `score`, `margin`, `second_name`, `second_score`, `scores`, `duration_s`, `speech_s`, `vad`, `reason`, `warning`, `warning_name`, `warning_score`, `compute_ms`, `latency_ms` (see `/ws/voice`); `name` is `null` for `unknown` turns, the nearest profile is `scores[0]`; `unsupported_audio` turns are included, `disabled` turns are not), `keep_audio`, `audio_retention_days`, `recorded_turns` (number of recorded voice turns; `null` when the count failed) and `reembed` (`running`, `last_run`: `trigger` (`startup` or `manual`), `model`, `started_at`, `finished_at`, `reembedded`, `skipped`, `failed`, or `null` before the first run since the container started; see `POST /api/admin/voice/reembed`). Starts an engine and VAD warm-up when enabled. |
| GET | `/api/admin/voice/profiles` | List profiles (`id`, `name`, `ha_user_id`, `created_at`, `updated_at`, `sample_count` for the current model). |
| POST | `/api/admin/voice/profiles` | Create `{"name", "ha_user_id"?}` (201). Name max 64 chars, unique (409 on conflict); `ha_user_id` max 128 chars. |
| PATCH | `/api/admin/voice/profiles/{profile_id}` | Update `name` and/or `ha_user_id` (400 when empty body, 404, 409). |
| DELETE | `/api/admin/voice/profiles/{profile_id}` | Delete a profile and its samples; disarms its enrollment. Query `delete_recordings=true` also deletes the recorded turns identified as or assigned to the profile (rows and audio; default `false`: they stay, unlinked). Returns `{"ok": true, "deleted_recordings": n}`; 404 for an unknown profile. |
| GET | `/api/admin/voice/profiles/{profile_id}/samples` | A profile's samples, oldest first: `{"profile_id", "model", "samples": [...]}` with `id`, `created_at`, `model`, `current_model`, `duration_s` (raw turn), `speech_s` (detected speech; `null` when stored without VAD), `loo_score` (cosine to the centroid of the profile's other current-model samples; `null` with a single sample), `best_other_name` / `best_other_score` (closest other profile; the dashboard flags a sample whose `best_other_score >= loo_score`), `pre_vad` (`true` when stored without silence trimming, `speech_s` NULL; re-enroll recommended). Scores are `null` for samples of another model. `overlap` lists `{"profile_id", "name", "score"}` per other profile, highest first: the cosine between the two profiles' current-model centroids (empty without a centroid). No embeddings are returned. 404 for an unknown profile. |
| DELETE | `/api/admin/voice/profiles/{profile_id}/samples` | Delete all samples of a profile (all models); returns `deleted`. |
| DELETE | `/api/admin/voice/profiles/{profile_id}/samples/{sample_id}` | Delete one sample of the profile; returns `{"ok": true}`. 404 when the profile or the sample (of that profile) does not exist. |
| POST | `/api/admin/voice/profiles/{profile_id}/enroll` | Arm enrollment, body optional: `samples` (`1-20`, default `10`), `timeout_s` (`30-1800`, default `600`). The next voice turns (any speaker, any satellite) are sample candidates until the count of accepted samples is reached or the timeout expires; candidates with too little speech or failing the consistency guard are rejected and do not count (see `rejected_sample` under `/ws/voice`); candidates that sound like another profile are stored with a `closer_to_other` warning. When the count is reached and the profile has at least 4 current-model samples, the session's worst sample is deleted when its leave-one-out score is below `voice.speaker_id.enroll_min_similarity`, and the enrollment stays armed for one more sample (same expiry, at most 3 replacements; see `replaced` in the status). One armed profile at a time; arming replaces the previous one. In memory only. 404 for an unknown profile; 409 `Speaker identification is disabled` while `voice.speaker_id.enabled` is off (nothing is armed). |
| DELETE | `/api/admin/voice/enroll` | Cancel the armed enrollment; returns `cancelled`. |
| GET | `/api/admin/voice/turns` | Recorded voice turns (`voice.speaker_id.keep_audio`), newest first. Query: `limit` (`1-200`, default `50`), `offset`, `status` (`identified`, `unknown`, `no_profiles` or `enrolled`; other values 422), `assigned` (`true`/`false`). Returns `{"turns", "total", "limit", "offset", "keep_audio", "audio_retention_days", "min_enroll_duration_s"}`; each turn has `id` (32 hex chars), `created_at`, `conversation_id`, `trace_id` (the trace linked by the speaker lookup, else the first trace of the same `conversation_id` from 5 s before to 60 s after the recording that no other recorded turn is linked to; `null` without either), `trace_match` (`lookup`, `time_window` or `null`), `transcript` (user input of that trace, `null` without one), `duration_s`, `speech_s`, `status`, `speaker_profile_id`, `speaker_name`, `score`, `margin`, `model`, `current_model`, `assigned`, `assigned_profile_id`, `assigned_name`, `assigned_sample_id`, `assigned_at` and `assignable` (`speech_s >= voice.speaker_id.min_enroll_duration_s`). No embeddings. Status `enrolled` is a recorded enrollment sample: `speaker_profile_id` is the enrolled profile, `score` its similarity to the profile's centroid before the sample was added, `margin` its lead over the closest other profile, and `assigned_*` link the sample (cleared when the sample is deleted, like an assigned turn). |
| GET | `/api/admin/voice/turns/{turn_id}/audio` | The recorded speech as `audio/wav` (16 kHz mono 16-bit, `Cache-Control: private, no-store`). 404 for an unknown turn or a missing file. |
| POST | `/api/admin/voice/turns/{turn_id}/assign` | Store the turn as an enrollment sample: body `{"profile_id", "force": false}`. Works without an armed enrollment and never changes it. Runs the enrollment guard against the target profile; the assignment declares the speaker, so a turn that sounds like another profile is stored with `guard.warning` `closer_to_other`. Errors carry `detail`; coded errors also carry `error`: 404 (unknown turn or profile, `detail` only, also when either is deleted during the assignment; `audio_missing` when a re-embedding needs the file), 409 `already_assigned` (also for an `enrolled` turn still linked to its sample), 422 `too_short`, 409 `guard_rejected` with `reason` (`rejected_inconsistent`) and `scores` (`own`, `best_other`, `best_other_name`, `lead`, `all`) unless `force` is true, 503 `engine_unavailable` when the turn was recorded with another speaker model and the engine is not ready to re-embed its audio, 500 `embedding_failed` when that re-embedding fails. Returns `{"ok", "turn_id", "profile_id", "sample_id", "forced", "recomputed", "guard": {"reason", "warning", "warning_name", "warning_score", "scores"}}`. Deleting the sample later makes the turn assignable again. |
| DELETE | `/api/admin/voice/turns/{turn_id}` | Delete one recorded turn and its audio (a sample made from it stays). 404 when unknown. |
| DELETE | `/api/admin/voice/turns` | Delete every recorded turn and its audio; returns `deleted`. |
| POST | `/api/admin/voice/reembed` | Re-embed recorded samples with the current speaker model: every recorded turn linked to a sample (`enrolled` recordings and assigned turns) whose sample is missing or of another model is embedded again from its audio (already silence-trimmed), stored as a new current-model sample of the linked profile, and the turn's `embedding`, `model` and `assigned_sample_id` move to it; older-model samples stay. Turns whose link was cleared (sample deleted) are not sources. Runs synchronously, one run at a time; also runs once in the background at startup after the engine is ready while `voice.speaker_id.enabled` is on. Returns `{"ok": true, "trigger": "manual", "model", "started_at", "finished_at", "reembedded", "skipped", "failed"}`: `skipped` = already on the current model or changed during the run, `failed` = audio missing or unreadable or embedding failed. Errors carry `detail` and `error`: 409 `reembed_running` while a run is in progress, 503 `engine_unavailable` while the engine is not `ready` (a warm-up is started). |

Auth: admin session. Settings live under `voice.speaker_id.*`
([configuration](configuration.md#voice--speaker-identification-settings)).
Samples are only collected while `voice.speaker_id.enabled` is on (the
voice socket answers `disabled` otherwise).

## Admin -- Calendar

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/calendar/users` | List calendar user mappings. |
| POST | `/api/admin/calendar/users` | Create a calendar user mapping. |
| PATCH | `/api/admin/calendar/users/{mapping_id}` | Update a calendar user mapping. |
| DELETE | `/api/admin/calendar/users/{mapping_id}` | Delete a calendar user mapping. |
| GET | `/api/admin/calendar/events?calendar_id=&start=&end=` | List events (from `GET /api/calendars/<entity_id>`, with `uid` / `recurrence_id`; `start`/`end` flattened to strings). |
| POST | `/api/admin/calendar/events` | Create an event (`calendar.create_event`). |
| DELETE | `/api/admin/calendar/events` | Delete an event; JSON body `{calendar_id, uid, recurrence_id?}`. Uses the HA WebSocket `calendar/event/delete` command; `503` without a WebSocket connection. |
| GET | `/api/admin/calendar/calendars` | List visible calendars with their enabled status. |
| GET | `/api/admin/calendar/entity-settings` | Get calendar entity settings. |
| PUT | `/api/admin/calendar/entity-settings/{entity_id}` | Enable/disable a calendar entity for reminders; body `{"enabled", "is_universal"?}` (`is_universal` defaults to `false`; `GET /calendars` returns it). |
| POST | `/api/admin/calendar/entity-settings/sync` | Add missing visible calendars (enabled by default). |
| GET | `/api/admin/calendar/settings` | Get calendar settings. |
| POST | `/api/admin/calendar/settings` | Update calendar settings. |
| DELETE | `/api/admin/calendar/reminder-state` | Clear reminder state. |

Auth: admin session.

## Admin -- Fernet key backup

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/admin/fernet-key-backup` | Export the current Fernet key encrypted with a passphrase. |

Auth: admin session (same-origin rule applies, see [Cross-Site Request Protection](#cross-site-request-protection)).

**Request:**

```json
{"passphrase": "<passphrase>"}
```

**Response:**

```json
{
  "status": "ok",
  "encrypted_key": "<base64>",
  "warning": "Store this key securely. Loss of this key makes all encrypted secrets unrecoverable."
}
```

- `encrypted_key` is base64 of `salt (16 bytes) + nonce (12 bytes) + AES-256-GCM ciphertext and tag`; the AES key is derived from the passphrase with PBKDF2-HMAC-SHA256 (600000 iterations, 32-byte key).
- The plaintext Fernet key is never returned.
- An empty or whitespace-only passphrase returns HTTP 200 with `{"status": "error", "detail": "Passphrase required for key backup"}`.

See [Restore the Fernet Key from an Export](backup-restore.md#restore-the-fernet-key-from-an-export) for the decryption and restore procedure.

## Admin -- Notification profile

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/notification-profile` | Read the current notification dispatcher profile. |
| PUT | `/api/admin/notification-profile` | Update notification routing profile fields. |

Auth: admin session.

## Admin -- Alarm monitor

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/alarm-monitor` | Read alarm-monitor agent state. |

Auth: admin session.

## Admin -- Rewrite agent

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/rewrite/config` | Read `model` and `temperature` from the `rewrite-agent` agent configuration (`{"model": str, "temperature": float}`; 404 if the agent row is missing). |
| PUT | `/api/admin/rewrite/config` | Update `model` and/or `temperature` in the `rewrite-agent` agent configuration; omitted fields are unchanged. Returns `{"status": "ok"}`. |

Auth: admin session. Both endpoints are a narrow view of
`GET/PUT /api/admin/agents/rewrite-agent`, which also covers timeout,
`max_tokens`, and `reasoning_effort`. The rewrite agent runs on every
action-cache hit; see [Configuration](configuration.md#rewrite-agent-settings).

## Admin -- Personality

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/personality/config` | Read the personality prompt, mediation and filler parameters. |
| PUT | `/api/admin/personality/config` | Update any of those fields; omitted fields are unchanged. Returns `{"status": "ok"}`. |

Auth: admin session.

GET returns `prompt`, `mediation_temperature`, `mediation_reasoning_effort`,
`mediation_merge_reasoning_effort`, `mediation_model`,
`mediation_model_supports_reasoning`, `filler_enabled`,
`filler_threshold_ms` and `filler_speculative_start`. PUT accepts the same
fields except `mediation_model` and `mediation_model_supports_reasoning`.

- `mediation_reasoning_effort` (setting `mediation.reasoning_effort`) and
  `mediation_merge_reasoning_effort` (`mediation.merge_reasoning_effort`)
  are empty (inherit the orchestrator agent config) or one of `none`,
  `low`, `medium`, `high`. PUT lower-cases and trims them; any other value
  returns `400` and nothing is saved.
- `mediation_model` is the effective mediation model: the `mediation.model`
  setting, else the `orchestrator` agent's model (`""` when neither is
  set). `mediation_model_supports_reasoning` is litellm's reasoning-model
  flag for it; `null` when no model is known or the lookup failed.

## Admin -- Wake Briefing

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/settings/wake-briefing` | Read wake briefing configuration. |
| PUT | `/api/admin/settings/wake-briefing` | Update wake briefing configuration. |
| POST | `/api/admin/settings/wake-briefing/test` | Test the wake briefing composer. |

Auth: admin session.

## Admin -- Dashboard chat

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/admin/chat` | Send a single command from the dashboard chat tester (non-streaming). |
| POST | `/api/admin/chat/stream` | Streaming variant returning the same StreamToken format as `/api/conversation/stream`. |

Auth: admin session. These bypass the HA conversation pipeline and
talk straight to the orchestrator.

## Admin -- Send devices

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/send-devices` | List configured send-device mappings. |
| POST | `/api/admin/send-devices` | Create a send-device mapping. |
| PUT | `/api/admin/send-devices/{id}` | Update a send-device mapping. |
| DELETE | `/api/admin/send-devices/{id}` | Remove a send-device mapping. |
| GET | `/api/admin/send-devices/available-targets` | List HA notify targets and assist satellites available for mapping. |

Auth: admin session.

## Admin -- Domain agent map

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/domain-agent-map` | Domains and device classes with entity counts and the agents that may see them: `{"domains": [{domain, entity_count, agents}], "all_agents", "device_class_agents", "device_classes": [{device_class, entity_count, agents}]}`. |
| PUT | `/api/admin/domain-agent-map` | Set the agents for one domain; body `{"domain", "agent_ids"}`. |
| PUT | `/api/admin/domain-agent-map/device-class` | Set the agents for one device class; body `{"device_class", "agent_ids"}`. |

Auth: admin session. The map controls entity visibility per agent (`domain_include` and `device_class_include` rules), not orchestrator routing.

## Admin -- Entity index (match preview)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/entity-index/match-preview` | Live-test the deterministic resolver + hybrid matcher against a query string and return the top candidates. |

Auth: admin session. Companion to the existing `/api/admin/entity-index/stats`
and `/api/admin/entity-index/refresh` endpoints documented above.

Query: `q` (required, 1-200 characters), `agent_id` (optional, applies that
agent's allowed domains and visibility rules), `domain` (optional hard
filter, max 64 characters). `503` when the entity index is not
initialized. Response keys: `query`, `agent_id`, `domain`,
`agent_allowed_domains`, `preferred_domains`, `deterministic`
(`entity_id`, `friendly_name`, `ha_friendly_name`, `speech`, `metadata`,
`domain_allowed`, `error`), `hybrid` (list of `entity_id`,
`friendly_name`, `ha_friendly_name`, `domain`, `area`, `score`,
`signal_scores`), `hybrid_error`, `visibility` (`agent_id`, `rules`,
`visible_entity_count`, `total_entity_count`) and, only when `hybrid` is
empty, `diagnostics` (`reason`: `unknown`, `no_entities_of_allowed_domains`
or `filtered_out`; `allowed_domains`; `domain_counts`).

`deterministic.friendly_name` and each `hybrid[].friendly_name` carry the
index name (the entity's own name for a device entity that has one, see
[Architecture](architecture.md#entity-names)); `ha_friendly_name` carries
Home Assistant's `friendly_name` attribute when it differs, else `null`.

Note: the runtime primary path for entity selection is agent-side keyword
recall + LLM selection from a closed candidate list; this endpoint previews
the deterministic/matcher FALLBACK that runs when the LLM emits a free-form
entity name. The matcher is embedding-less (alias + token preselection +
string signals).

## Admin -- Traces

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/traces/export` | Export traces in CSV form for offline inspection. |
| GET | `/api/admin/traces/labels` | List configured trace labels. |
| PUT | `/api/admin/traces/{trace_id}/label` | Set or clear the label on a trace. |

Auth: admin session. Companions to the existing `/api/admin/traces`
list and `/api/admin/traces/{trace_id}` detail endpoints.

## Admin -- Dashboard overview

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/overview` | Compact JSON used by the dashboard landing page. |
| GET | `/api/admin/overview/extended` | Extended dashboard overview (MCP, plugin status). |
| GET | `/api/admin/health/extended` | Extended health snapshot for the System Health page. |

Auth: admin session.

## Admin -- Live streams (SSE)

| Method | Path | SSE event | Purpose |
|--------|------|-----------|---------|
| GET | `/api/admin/overview/stream` | `overview` | Heartbeat every 30 s for the overview page. |
| GET | `/api/admin/health/stream` | `health` | Heartbeat every 5 s. |
| GET | `/api/admin/timers/stream` | `timers` | Heartbeat every 5 s. |
| GET | `/api/admin/traces/stream` | `traces` | Heartbeat every 5 s. |
| GET | `/api/admin/activity/stream` | `activity` | Live orchestrator and agent span activity. |
| GET | `/api/activity/stream` | `activity` | Same stream for server-to-server clients (Bearer API key). |

Auth: admin session (401 without one); `/api/activity/stream` takes the
container API key instead (see "Activity endpoints"). All streams are in-process (single
worker), send `: keep-alive` comments every 15 s, and set `Cache-Control:
no-cache` and `X-Accel-Buffering: no`. Each subscriber has a 32-event queue;
when it is full the oldest events are dropped. The `/api/admin/*` rate limit
(300 requests per minute per client IP) is checked once when the stream opens,
not per event, so an open stream is never throttled; a reconnecting
`EventSource` counts as one request per attempt.

### GET /api/admin/activity/stream

Emits one `activity` event when an allowlisted span starts and one when it
ends, while the request is still in flight. Events are produced by the tracer
(`SpanCollector.start_span`), so every traced turn (`ha`, `chat`, `api`,
`openai`, `ai_task`) is covered, including streaming turns. Nothing is
emitted while no client is connected, and discarded traces (voice enrollment)
are never emitted.

Allowlisted span names: `dispatch`, `dispatch_content`, `dispatch_send`,
`dispatch_fallback`, `classify` and `classify.*`, `cache_lookup`, `rewrite`,
`return`. On dispatch spans `agent_id` is the target agent that executes the
work (for example `light-agent`); phase spans carry `orchestrator` or
`rewrite-agent`.

Frame format:

```text
event: activity
data: {"type":"span_start","span_id":"3f9c1a7b2d4e","trace_id":"...","span_name":"dispatch","agent_id":"light-agent","ts":"2026-10-21T08:15:03.412+00:00","status":null,"duration_ms":null,"source":"chat"}
```

| Field | Type | Description |
|-------|------|-------------|
| `type` | `"span_start"` or `"span_end"` | Lifecycle edge. |
| `span_id` | string | Span id; pairs a start with its end. |
| `trace_id` | string | Trace (request) id. |
| `span_name` | string | One of the allowlisted names. |
| `agent_id` | string or null | Agent the span is attributed to. |
| `ts` | string | ISO-8601 UTC timestamp (span start or end time). |
| `status` | `"ok"`, `"error"` or null | Outcome; null on `span_start`. |
| `duration_ms` | number or null | Span duration; null on `span_start`. |
| `source` | string or null | Request source: `ha`, `chat`, `api`, `openai`, `ai_task`. |

Privacy: only ids, names, timing and status are sent. Span metadata (task
text, user text, entity names, responses) is never included. Start and end
events of one span can interleave with other spans of the same trace
(parallel dispatches).

### Activity endpoints

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| GET | `/api/admin/activity/stream` | Admin session cookie | Live activity SSE stream (browser dashboard). |
| GET | `/api/admin/activity/recent` | Admin session cookie | Recently used agents. |
| GET | `/api/activity/stream` | `Authorization: Bearer <container API key>` | Same SSE stream for server-to-server clients (HA bridge). |
| GET | `/api/activity/recent` | `Authorization: Bearer <container API key>` | Same recently-used list. |

The `/api/activity/*` routes use the same single container API key as
`/api/conversation` (there are no key scopes) and return the same payloads and
SSE headers as the admin routes; both variants share one implementation.
Missing, malformed or wrong credentials return 401 (also when the stored key
cannot be decrypted); the stream is not opened in that case. The `/api/admin/*`
rate limit (300 requests per minute per client IP) runs before the credential
check on both variants and is counted once per request, never per event, so an
open stream is not throttled or closed by it and the reconnect rate of a client
only matters per attempt. No request timeout is applied to an open stream; the
server sends `: keep-alive` every 15 s and clients should reconnect with their
own backoff (browsers retry `EventSource` after about 3 s by default). The
server sends no `retry:` field.

#### GET /api/activity/recent and GET /api/admin/activity/recent

Query: `limit` (integer 1 to 20, default 7; 422 outside that range). Response:

```json
{"agents": [{"agent_id": "light-agent", "name": "Light Agent", "last_used": "2026-10-21T08:15:03.412+00:00"}]}
```

| Field | Type | Description |
|-------|------|-------------|
| `agent_id` | string | Registered agent id (built-in, custom or plugin). |
| `name` | string | Agent card name from the A2A registry. |
| `last_used` | string or null | ISO-8601 UTC time of the agent's latest dispatch span start; null when only usage counts are known. |

Recency semantics:

- "Used" means the agent was the target of a dispatch-type span (`dispatch`,
  `dispatch_content`, `dispatch_send`, `dispatch_fallback`). The container keeps
  a bounded in-memory tracker (64 agents) updated on every such span start,
  whether or not a client is connected to the stream. Discarded traces (voice
  enrollment) are not counted.
- Result order is most recent first. Only agents that are currently registered
  in the A2A registry are returned, so disabled or removed agents drop out;
  internal ids (`orchestrator`, `rewrite-agent`, `filler-agent`,
  `vision-agent`, `task-formatter`) and the pipeline directives `noise` and
  `cancel-interaction` are never returned.
- When the tracker holds fewer than `limit` eligible agents (for example after
  a restart) the list is topped up, in this order, from persisted dispatch
  spans of the last 30 days (latest `start_time` per agent) and then from
  `request` analytics usage counts of the last 30 days (busiest first,
  `last_used` null). A database error only shortens the list.
- Only ids, names and timestamps are returned; no span metadata or user text.

---

## Errors and status codes

| Code | Meaning |
|------|---------|
| 400 | Rejected input (for example, malformed cache export envelope, unknown or invalid setting value). |
| 401 | Missing, malformed or wrong `Authorization: Bearer ...` key (also when the stored key cannot be decrypted), or missing/invalid admin session cookie for admin endpoints. |
| 403 | Cross-site request blocked by the CSRF guard; deleting a built-in MCP server; WebSocket connect rejected before the handshake (connection limit). Never returned for bad credentials. |
| 404 | Unknown resource (agent, trace, timer, profile, MCP server, ...). |
| 413 | Body over the route limit: 10 MiB on the settings, LLM-provider, HA-connection, timer, agent-list, API-key and voice admin routes (`Content-Length`), 256,000 bytes on log ingest, 48 MiB on `/api/ai_task`, 50 MiB on cache import. |
| 422 | Pydantic-level body validation failure. |
| 429 | Per-route rate limiter rejected the request. |
| 502 | AI task orchestrator, vision or structured-output failure. |
| 503 | Dispatcher not ready (`Service not ready`), Home Assistant unreachable from the container (REST or WebSocket), or the named subsystem is not initialized. |

Credential failures are always `401`; there is no separate status for a
rejected key.

## WebSocket close-error contract

`/ws/conversation` closes and rejections, and how the HA integration
reacts:

| Code | When | Integration behavior |
|------|------|----------------------|
| `4001` | Missing or invalid API key; rejected before the handshake completes. | Connect fails and the integration starts reauth (as does a REST `401`/`403`); the turn uses REST. |
| `1008` | Per-IP connection limit; rejected before the handshake completes. | Connect fails; the turn uses REST. |
| `1008` | Origin not in `app.state.allowed_ws_origins`; sent after accept with a reason. | Reconnects with backoff; turns use REST meanwhile. |
| `1011` | uvicorn keepalive ping timeout (`--ws-ping-interval 30 --ws-ping-timeout 10`) or an unhandled server error. | Idle socket: detached and reconnected. During a turn: before the first frame the turn is retried over REST, after it the turn ends with a dropped-connection message. |
| `1000` | Normal close (client or container shutdown). | Same as `1011`. |

The client logic lives in `custom_components/ha_agenthub/conversation.py`
(tests: `custom_components/tests/test_integration.py`,
`container/tests/test_ha_client.py`); the server side in
`container/app/api/routes/conversation.py`
(tests: `container/tests/test_conversation_ingress.py`).


---

## Admin -- Conversations

### GET /api/admin/conversations

List/search conversation history.

**Query parameters:**
- `agent_id` -- Filter by agent
- `search` -- Text search
- `start_date`, `end_date` -- Date range filter
- `page`, `per_page` -- Pagination

### GET /api/admin/conversations/{conversation_id}

Get all turns for the given conversation ID across devices. Each turn includes `device_id` or `null` for an unassigned origin.

---

## Admin -- Analytics

### GET /api/admin/analytics/overview

Summary metrics (total requests, avg latency, cache hit rate, total conversations).

`cache_hit_rate` is a per-request percentage: cache-hit events (`action_hit`,
`routing_hit`, `semantic_hit`) divided by `request` events in the window,
capped at 100. Raw miss events are not the denominator (one live turn emits a
miss per tier it consulted). `GET /api/admin/overview` and
`GET /api/admin/overview/extended` report `cache_hit_rate` the same way.

**Query parameters:**
- `hours` -- Time window (default: 24, max: 720)

### GET /api/admin/analytics/requests

Time-series request counts in Chart.js-compatible format.

**Query parameters:**
- `hours` -- Time window
- `bucket_minutes` -- Bucket size (default: 60)

### GET /api/admin/analytics/agents

Per-agent request counts and hit/miss summaries.

### GET /api/admin/analytics/cache

Cache hit rate time series in Chart.js format (`hours`, `bucket_minutes`):
one dataset `Cache Hit Rate (%)`, per bucket cache-hit events divided by
`request` events (the same per-request rate as the overview).

### GET /api/admin/analytics/tokens

Token-generation performance metrics, including `avg_latency_ms` (all
calls), plus `avg_ttft_ms` and `avg_tps` (streaming calls only).

**Query parameters:**
- `hours` -- Time window (default: 24)

### GET /api/admin/analytics/errors

Aggregated error counts by type/agent over the requested window.

### GET /api/admin/analytics/cache/tiers

Per-tier event counts for routing and action caches (`Routing Hits`,
`Action Hits`, `Misses`). These are raw events: one live turn can add several
misses (action tier, routing tier, combined).

### GET /api/admin/analytics/rewrite

Rewrite-agent usage statistics (how often cached responses were
rewritten for variety).

---

## Admin -- Traces

### GET /api/admin/traces

List recent traces with pagination and filters.

**Query parameters:**
- `page`, `per_page` -- Pagination
- `search` -- Substring match against `user_input`, `conversation_id` OR `user_name` (LIKE, case-insensitive for ASCII; `%`/`_` act as wildcards)
- `agent` -- Exact `routing_agent` match
- `label` -- Exact label match
- `from`, `to` -- Optional bounds on `created_at` (UTC calendar days for date-only values)

**Date bound semantics:** `created_at` is written as SQLite UTC `YYYY-MM-DD HH:MM:SS`
text. An exact `YYYY-MM-DD` value for `from`/`to` selects whole UTC calendar days
(`to` is inclusive of that entire day). Non-date-only bounds (for example
`2026-01-31 23:59:59` or an ISO timestamp) are compared verbatim as text. Recognized
date-only values that are impossible dates (for example `2026-02-30`) or an upper
`9999-12-31` overflow return HTTP 422; unrecognized strings are compared verbatim and
return whatever text ordering yields. Date-only filters therefore mean UTC calendar
days and may differ from the browser-local timestamps shown in the UI. The trace
detail page's conversation links use this same `search` parameter.

Each trace row also carries `user_name` (resolved requesting person: the
Home Assistant person name, else an identified voice speaker's name; `null`
when unknown or for traces recorded before schema migration 50),
`user_name_source` (where that name came from: `ha` | `voice`; `null` without a
name) and `identity_source` (personalization source -- whose memory and
calendar were used: `ha` | `voice` | `none`; `null` for older rows). The two
sources can differ: a Home Assistant user without a `person.*` entity who is
also identified by voice is named by voice but personalized as the HA user.
Action-cache replays get a name only from an already cached person map (HA
users); voice-only replays carry no name.

### GET /api/admin/traces/export

Export the filtered traces as CSV. Shares the identical `search`, `agent`, `label`,
`from`, and `to` filter contract and validation with `GET /api/admin/traces`
(see above), including HTTP 422 for invalid date-only bounds. Export is capped at
10,000 rows (newest first); list pagination applies before that cap. The last CSV
column, `User`, holds `user_name`.

### GET /api/admin/traces/{trace_id}

Get all spans for a specific trace (for Gantt visualization).

The origin fields `device_id`, `device_name`, `area_id` and `area_name` are
nullable. `action_targets` lists resolved Home Assistant targets in span order,
including repeated attempts. Each item contains `entity_id`, nullable `action`,
and `success` (boolean or `null` for missing, unverified or in-progress results).
`noop: true` marks an already satisfied request. Success describes the executor
or cache replay result. The list is empty when no target was recorded, including
older live traces with only an input label.

Identity fields (top level, all nullable):

- `user_id` -- the request's Home Assistant user id (root span attribute).
- `requester_person`, `requester_name` -- the `person.*` entity and name linked to `user_id`.
- `identity_source` -- personalization identity source `ha` | `voice` | `none` (root span attribute, else the summary row).
- `user_name`, `user_name_source` -- resolved requesting person and the name's source, stored on the summary row (see the list endpoint).
- `speaker` -- outcome of the first `speaker_id` span, or `null` when the turn had no speaker lookup: `status`, `speaker_name`, `profile_id`, `score`, `margin`, `duration_s`, `speaker_ha_user_id` (the matched profile's linked HA user; only for `identified`).

Session memory: a skipped search (AI-task turns) records a `memory_retrieval` span with
`skipped: true`, `skip_reason: "stateless_task"` and `match_count: 0`. Otherwise the
`memory_retrieval` span metadata carries `scope` (effective
`memory.scope`), `search_user_id` (personalization user id the search used, `null`
for the anonymous bucket) and, when the search matched, `memories` -- one entry per
match (at most 10): `conversation_id`, `session_id`, `turn_id`, `similarity`
(4 decimals), `last_turn_at` (epoch seconds), `snippet` (matched user text, single
line, at most 150 characters, trace-sanitized), `continuation_count` (copied turn
pairs) and `attached` (`true` only when the matches were placed in the task
context; `false` when the search timed out, was abandoned or the turn had no task
context). Snippets are redacted on the full matched text before truncation.

Trace redaction keeps these id keys verbatim (string of at most 128 characters
from `[A-Za-z0-9_.:@-]` that matches neither the API-key nor the bearer-token
pattern): `user_id`, `speaker_ha_user_id`, `search_user_id`, `conversation_id`,
`matched_conversation_id`. Other values are redacted as usual.

Error and retry metadata (added keys only; the payload shape is unchanged):

- A span that exited with an exception has `status: "error"` and metadata `error_type` (top-level package plus class, e.g. `litellm.RateLimitError`; builtins bare, e.g. `TimeoutError`), `error_message` (single line, secret-redacted and trace-sanitized, max 300 characters, omitted when empty) and `error_status` (integer HTTP status, only when the exception carries one). Keys the caller already set are not overwritten. Cache rewrite-failure spans do not carry these keys yet.
- Every `llm_provider_call` span (streamed or not, tool rounds included) carries `attempts` (provider attempts inside the span, at least 1), `backoff_ms` (time slept between those attempts) and `total_ms` (wall time of the whole span: failed attempts, backoff and the usage-record write; for streams also the time the consumer holds the generator). `latency_ms` stays the successful attempt only, so `total_ms` minus `latency_ms` is the time spent elsewhere in the span; a span that recorded token usage carries the usage-write share as `usage_track_ms`. A span that retried a transient provider error also carries `retry_count` (retries made) and `retried_error` (`ClassName(status)`, e.g. `RateLimitError(429)`).
- A provider timeout that exits a span sets `error: "timeout"` on it; when the first `complete()` attempt returns an empty completion, its span gets `error: "empty"` (an empty retry raises instead; tool and streaming paths do not tag empty output). The follow-up span of the single timeout/empty-response retry carries `retry` (`"timeout"` / `true`) and `retry_delay_ms` (the pause between the two spans); its own `attempts`/`backoff_ms`/`total_ms` cover only its own work.

---

## Admin -- Logs

### GET /api/admin/logs

List recent log entries with optional filtering and pagination.

Entries shipped by the HA integration via `POST /api/logs/ingest` carry a `source: "ha"` marker (and optional `trace_id` / `conversation_id` context keys); locally captured entries have no `source` key.

Entries restored at startup from the persisted warning log (WARNING and above from before the restart, local and shipped) keep their original timestamps and carry `"restored": true`.

**Query parameters:**
- `level` -- Minimum level: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`
- `logger` -- Substring match on logger name
- `since` -- ISO 8601 timestamp; only entries after this time are returned (invalid values return HTTP 400)
- `search` -- Substring search in the log message
- `limit` -- Max entries to return (default: 100, max: 1000)
- `offset` -- Pagination offset (default: 0)

**Response:**

```json
{
  "entries": [
    {
      "timestamp": "2026-01-01T12:00:00+00:00",
      "level": "INFO",
      "name": "app.core",
      "message": "Startup complete",
      "module": "main",
      "funcName": "lifespan",
      "lineno": 123
    }
  ],
  "total": 42
}
```

### GET /api/admin/logs/levels

Return the current root log level and all explicitly-set logger levels.

**Response:**

```json
{
  "root_level": "INFO",
  "loggers": {
    "root": "INFO",
    "app.api": "DEBUG"
  }
}
```

### POST /api/admin/logs/levels

Update a logger's level at runtime.

**Request body:**

```json
{
  "logger_name": "app.api",
  "level": "DEBUG"
}
```

Accepted levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`.

---

## Admin -- Plugins

### GET /api/admin/plugins

List all installed plugins with loaded status.

### POST /api/admin/plugins/{name}/enable

Enable a plugin.

### POST /api/admin/plugins/{name}/disable

Disable a plugin.

---

## Setup Wizard

The setup wizard endpoints are used during initial configuration. They are not intended for external API use.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/setup/` | Redirect to first incomplete step |
| GET | `/setup/step/{n}` | Render step template |
| POST | `/setup/step/1` | Save admin password |
| POST | `/setup/step/2` | Save HA connection |
| POST | `/setup/step/3` | Generate API key |
| POST | `/setup/step/4` | Save LLM provider keys |
| POST | `/setup/step/5` | Complete setup |
| POST | `/setup/test/ha` | Test HA connection |
| POST | `/setup/test/llm` | List models for the form's `provider`. OpenRouter and Groq require `api_key`. Ollama ignores the key. `custom_openai` requires `base_url` and accepts a blank key. Provider errors return an HTML alert. |
