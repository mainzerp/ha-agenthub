# Configuration Reference

## Configuration Tiers

HA-AgentHub uses three configuration tiers:

1. **Environment Variables** -- Infrastructure settings and deployment trust boundaries read at startup. Set in `docker-compose.yml` or a `.env` file.
2. **Setup Wizard** -- One-time configuration for secrets and connections (admin password, HA URL/token, API key, LLM keys). Stored encrypted in SQLite.
3. **Admin Dashboard** -- All runtime settings managed through the web UI at `/dashboard/`. Stored in SQLite. Most apply without a restart; the groups read only at startup are listed under [Reload Behavior](#reload-behavior).

## Environment Variables

These are the only settings that use environment variables. All other configuration is stored in SQLite. Environment variables are read at process start; changing one needs a container restart.

| Variable | Default | Description |
|----------|---------|-------------|
| `CONTAINER_HOST` | `0.0.0.0` | Listen address passed to uvicorn by the image `CMD`. Also a `Settings` field in `app/config.py`, which the app code does not read. |
| `CONTAINER_PORT` | `8080` | Listen port passed to uvicorn by the image `CMD`; also used by the compose port mapping and the healthcheck. |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `LOG_DIR` | `/data/logs` | Directory for the persistent rotating file logs: `app.log` (container log records) and `warnings.jsonl` (WARNING+ log-buffer entries, restored into the buffer at startup). Read directly with `os.environ`, not through `app/config.py`; the local compose file does not pass it. |
| `CHROMADB_PERSIST_DIR` | `/data/chromadb` | Legacy path name. Holds the sqlite-vec entity-vector database (`entity_vectors.db`) and the routing/action cache database (`cache.db`). |
| `HF_HOME` | `/data/hf_cache` | Hugging Face cache directory (set in the Dockerfile). |
| `HF_HUB_OFFLINE` | `0` | Passed through by both compose files to the Hugging Face libraries. |
| `HA_AGENTHUB_TAG` | `latest` | Compose-only variable: image tag of `ghcr.io/mainzerp/ha-agenthub`. |
| `SQLITE_DB_PATH` | `/data/agent_assist.db` | SQLite database file path. |
| `FERNET_KEY_PATH` | `/data/.fernet_key` | Path to the Fernet encryption key. Backup target. |
| `MIGRATION_BACKUP` | `true` | Before applying pending schema migrations to an existing database, write a `VACUUM INTO` snapshot to `backups/` next to the database file (newest 3 kept); startup aborts if the snapshot fails. `false` migrates without a snapshot. See [Backup and Restore](backup-restore.md#automatic-pre-migration-snapshots). |
| `COOKIE_SECURE` | `true` | Set to `true` when serving the dashboard behind HTTPS so the admin session and CSRF cookies are restricted to TLS. Setting it on plain HTTP silently breaks login (browser drops the cookie). Local development should override it to `false`. (Production compose defaults this to `true`; the in-app fallback is also `true` in `app/config.py`.) |
| `CORS_ORIGINS` | `""` | Comma-separated list of allowed CORS origins. Origins listed here (not `*`) are also exempt from the cross-site request guard for cookie-authenticated requests (see [API Reference](api-reference.md#cross-site-request-protection)). |
| `FRAME_ANCESTORS` | `'self'` | Source list for the `Content-Security-Policy: frame-ancestors` header sent on every HTTP response. Add the Home Assistant origin to embed the dashboard in an HA iframe panel, for example `'self' http://homeassistant.local:8123`. Values containing `;` or `,` are rejected and fall back to `'self'`. |
| `DASHBOARD_MEMORY_USERS` | `{}` | JSON object mapping exact dedicated dashboard login names to Home Assistant user IDs. Unmapped logins can manage household facts only. See [Memory in the dashboard](user-guide.md#memory-in-the-dashboard). |
| `ENABLE_API_DOCS` | `false` | Serve FastAPI's interactive API docs and schema at `/docs`, `/redoc`, and `/openapi.json`. Disabled by default so the API schema is not publicly exposed. |
| `TRUSTED_PROXIES` | `""` | Comma-separated list of trusted reverse-proxy IPs or CIDR networks (for example `172.18.0.0/16`) for correct client-IP extraction from `X-Forwarded-For`. Invalid entries are logged and ignored. |

Except `LOG_DIR`, `HF_*` and the compose-only variable, these are loaded by Pydantic `BaseSettings` in `app/config.py`, which supports `.env` file loading.

Docker build arguments (Dockerfile): `EMBEDDING_MODEL` (default `intfloat/multilingual-e5-base`), `SPEAKER_MODEL_URL`, `SPEAKER_MODEL_SHA256`, `VAD_MODEL_URL` and `VAD_MODEL_SHA256` select and verify the models baked into the image.

## SQLite Settings Reference

All runtime settings are stored in the `settings` table, organized by category. These are managed through the admin dashboard and seeded with defaults on first startup. `PUT /api/admin/settings` and `PUT /api/admin/settings/{key}` accept only keys that already exist in the table (unknown keys return HTTP 400), so a key marked "not seeded" below cannot be set through the API. Settings stored with `value_type` `number` (`cache.validator.interval_minutes`, `embedding.keepalive_interval_minutes`, `entity_sync.interval_minutes`, `filler.threshold_ms`, `mediation.temperature`, `mediation.max_tokens`) are not type-checked by the API; the `Type` column below shows the intended type.

### Reload Behavior

A settings write drops the cached value of that key (reads are otherwise cached for 60 seconds), so a key read per use applies on its next use.

- **Read per use (no restart):** `cache.validator.*`, `cache.compound_utterance_bypass`, `memory.*`, `filler.*`, `entity_matching.expansion.*`, `approval.*`, `wake_briefing.*`, `calendar.reminder_injection.enabled` and `.lookahead_hours`, `language`, `home.*`, `voice.speaker_id.*`, `voice.wake_words`, `general.conversation_context_turns`, `orchestrator.organic_followup_*`, `orchestrator.mediation_streaming_enabled`, `media.stream_prefer_cast`, `communication.ws_reconnect_interval` (read at each reconnect). `entity_sync.interval_minutes` and `embedding.keepalive_interval_minutes` are re-read each loop iteration, so a change applies after the current sleep. `alarm_monitor.label` applies after the monitor's 300 s label cache expires.
- **Reloaded on write:** `mediation.model`, `mediation.temperature`, `mediation.max_tokens` and both mediation reasoning keys; `voice.speaker_id.enabled` (engine warm-up) and `voice.speaker_id.num_threads` (model reload); LLM provider parameters.
- **Read only at startup (restart required):** `cache.enabled`, `cache.routing.*`, `cache.action.*`, `cache.lru.*`; `entity_matching.confidence_threshold`, `entity_matching.top_n_candidates`, `entity_matching.log_misses`, `entity_matching.token_preselection.*` and the `entity_matching_config` weights; `a2a.default_timeout` and `a2a.max_dispatch_timeout`; the `embedding.*` model settings. The per-agent dispatch timeout is cached per agent and cleared only at startup and when custom agents reload.
- **Cached 300 s:** the orchestrator reads `personality.prompt` through a 300 s cache that a write does not invalidate. A change reaches the orchestrator's mediation within five minutes; other readers (filler, rewrite) see it on their next use.

### Cache Settings

The action cache was named "response cache" in 0.20.x and earlier.
The v4 schema migration renamed the keys to canonical `cache.action.*`
form and migrated legacy `cache.response.*` rows (schema migration 23).
The export and import API surface uses the `action` tier name.

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `cache.enabled` | `true` | bool | Enable cache lookups and writes globally |
| `cache.compound_utterance_bypass` | `true` | bool | Bypass cache lookup for structurally compound utterances |
| `cache.routing.enabled` | `true` | bool | Enable the routing cache tier |
| `cache.routing.semantic_enabled` | `true` | bool | Enable the routing cache semantic similarity tier (k-NN cosine over stored query embeddings, consulted after an exact-hash miss). Semantic hits pass the same fail-closed validation as exact hits (agent registered, referenced entities visible) before classification is skipped; otherwise the entry is invalidated and the LLM classifies. The tier decides only the target agent. |
| `cache.routing.semantic_threshold` | `0.92` | float | Cosine-similarity threshold for a semantic routing hit. Conservative default reused from the project's historical routing threshold; no production data exists yet to tune it. Entries stored before the tier existed are re-embedded lazily on their next exact hit or re-store. |
| `cache.routing.max_entries` | `50000` | int | Maximum routing cache entries (LRU eviction) |
| `cache.action.enabled` | `true` | bool | Enable the action cache tier |
| `cache.action.semantic_threshold` | `0.95` | float | Legacy threshold setting; the action cache uses exact SHA-256 hash match lookup. This value is retained for backward compatibility. |
| `cache.action.max_entries` | `50000` | int | Maximum action cache entries (LRU eviction) |
| `cache.lru.trigger_fraction` | `0.95` | float | Early-eviction trigger fraction of `max_entries` (seeded by migration 24) |
| `cache.lru.eviction_interval` | `100` | int | Operations between LRU eviction sweeps (seeded by migration 24) |

`cache.enabled`, `cache.routing.*`, `cache.action.*` and `cache.lru.*` are read once at startup; a change needs a container restart. `cache.compound_utterance_bypass` and `cache.validator.*` apply without a restart.

### Cache Validator Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `cache.validator.enabled` | `true` | bool | Enable periodic action-cache validation |
| `cache.validator.interval_minutes` | `60` | int | Minutes between validation scans (`0` = disabled) |
| `cache.validator.model` | (empty) | string | LLM model for the validator. Non-empty enables LLM consistency validation (single-entry and batch) and response regeneration in the row's stored language. Empty = rule-based validation only, and the English template for regeneration of English rows; non-English rows needing a correction are deleted |
| `cache.validator.temperature` | `0.2` | float | Temperature of the validator LLM calls. Consistency checks cap it at 0.2; regeneration uses the value as stored |
| `cache.validator.reasoning_effort` | `low` | string | Reasoning effort for cache validator LLM calls (`none`, `low`, `medium`, `high`) |
| `cache.validator.max_tokens` | `1024` | int | Max tokens for response regeneration. The single-entry consistency check reads the same key with a code fallback of 32; the batch check ignores it and uses 16 tokens per entry |
| `cache.validator.batch_size` | `10` | int | Number of cache entries to validate in a single LLM batch call; clamped to 1-50 |
| `cache.validator.audit_retention_days` | `90` | int | Days to retain per-entry validator audit records (`0` = keep forever) |

### Embedding Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `embedding.provider` | `local` | string | Embedding provider. `local` uses `embedding.local_model`; any other value (the seed description lists `openrouter`, `groq`, `anthropic`, `ollama`, `custom_openai`) uses `embedding.external_model` through litellm. The value is not validated |
| `embedding.local_model` | `intfloat/multilingual-e5-base` | string | Local embedding model name |
| `embedding.external_model` | (empty) | string | External model (e.g., `openai/text-embedding-3-small`) |
| `embedding.dimension` | `768` | int | Embedding vector dimension; the session-memory service uses it as a fallback when the engine reports none |
| `embedding.keepalive_interval_minutes` | `15` | number | Interval of a dummy encode that keeps the local embedding model warm; `0` disables it (rechecked every 300 s). Values below 6 are ineffective (embedding cache TTL is 300 s). No effect for external providers |

Changing the embedding model requires a container restart; the entity index and session memory are re-embedded automatically. Routing-cache vectors are tagged with the model that produced them: vectors from a previous model are dropped when the semantic tier encounters them, and each entry is re-embedded on its next exact hit. A failed embedding-engine initialization is retried after a 30 s cooldown; until then embedding callers fail fast (the routing cache degrades to exact-hash only).

### Session Memory Settings

Retention is unlimited by design (no auto-delete). Memory data is
stored unencrypted, like `conversations`. Requests served from the
cache (routing or action hit) receive no memory injection and pay no
embedding cost.

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `memory.enabled` | `true` | bool | Master toggle for session memory lookup (read path) and turn indexing (write path) |
| `memory.scope` | `user` | string | Match visibility: `user` (per-user) or `global`. Rows without a user form an anonymous bucket: visible in global scope and to anonymous requests in per-user scope. The user is the request's Home Assistant user, else the user linked to a voice-identified speaker. |
| `memory.wait_mode` | `blocking` | string | `blocking` = wait up to `memory.wait_timeout_ms` for the lookup (default; with cached routing or fast LLM providers `best_effort` rarely finishes in time); `best_effort` = zero added latency (matches used only if the lookup finished during classification). An anonymous voice turn with speaker identification on starts its search only after the speaker result (to search the speaker's memory), so with `best_effort` it often finishes too late and the turn gets no memory |
| `memory.wait_timeout_ms` | `800` | int | Timeout in milliseconds for blocking memory lookups |
| `memory.similarity_threshold` | `0.85` | float | Minimum cosine similarity for a session memory match. Deliberately below the routing cache threshold (0.92): injected context is not executed, so recall matters more. Matches are injected with visible similarity scores; the General Agent answers recall questions from them but never executes actions based on them. |
| `memory.max_matches` | `3` | int | Maximum number of past sessions injected as context |
| `memory.max_snippet_chars` | `300` | int | Per-snippet character cap for injected memory matches |
| `memory.max_continuation_turns` | `5` | int | Maximum turns copied from a matched previous session on continuation |

### Entity Matching Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `entity_matching.confidence_threshold` | `0.60` | float | Minimum confidence score for entity match |
| `entity_matching.top_n_candidates` | `3` | int | Number of candidates for LLM disambiguation |
| `entity_matching.expansion.enabled` | `true` | bool | Enable on-demand LLM expansion of cold query tokens |
| `entity_matching.expansion.ttl_seconds` | `2592000` | int | Query synonym cache TTL in seconds (default 30 days) |
| `entity_matching.expansion.max_cache_rows` | `5000` | int | Query synonym cache LRU cap |
| `entity_matching.log_misses` | `true` | bool | Emit structured matcher-miss diagnostics |
| `entity_matching.token_preselection.enabled` | `true` | bool | Enable token-based candidate preselection |
| `entity_matching.token_preselection.max_df_ratio` | `0.5` | float | Ignore query tokens appearing in more than this fraction of indexed entities |
| `entity_matching.token_preselection.max_candidates` | `20` | int | Maximum candidates added by token preselection |

`entity_matching.expansion.*` apply without a restart. `confidence_threshold`, `top_n_candidates`, `log_misses`, `token_preselection.*` and the signal weights (see [Entity Matching Configuration](#entity-matching-configuration)) are read once at startup; a change needs a container restart.

### Rewrite Agent Settings

The rewrite agent (seeded disabled) runs on every action-cache hit while it is enabled. It rephrases the raw
agent response in the turn language and applies `personality.prompt`
(see [Personality](#personality-settings)) when one is set. Model,
timeout, temperature, `max_tokens`, and reasoning effort come from the
`rewrite-agent` row in [Agent Configuration](#agent-configuration)
(dashboard **Agents** page). Seeded defaults: disabled, `groq/llama-3.1-8b-instant`,
timeout `2` s, temperature `0.5`, `max_tokens` `1024`, reasoning effort `none`.

If the rewrite is disabled, or the call fails, times out, or returns no
text, the stored original agent speech of the cache entry (the
unmediated agent response; mediated speech is never cached) is returned
unchanged. The trace marks the `rewrite` span as
failed (`success: false`, `fallback: cached_response`) and rewrite
analytics count the call as a failure.

There are no `rewrite.*` settings keys. `GET/PUT /api/admin/rewrite/config`
reads and writes the model and temperature of that same `rewrite-agent`
agent configuration. The former `rewrite.model` / `rewrite.temperature`
settings were never used by the rewrite call; schema migration 47 deletes
them.

> **Recommendation:** Use `llama-3.1-8b-instant` for fast, low-cost rewrite passes.

### Communication Settings

These keys remain in the settings table; most live streaming controls
have moved to per-route logic in `container/app/api/routes/conversation.py`
and are no longer the canonical knob. Verify behaviour against the
relevant route before tuning.

> **Note:** `communication.streaming_mode` is deprecated and no longer read at runtime; streaming behavior is controlled per-route in the conversation handlers. This setting remains in the database for backward compatibility but no longer affects routing.

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `communication.streaming_mode` | `websocket` | string | Streaming mode: `websocket`, `sse`, or `none` |
| `communication.ws_reconnect_interval` | `5` | int | Upper bound in seconds of the exponential reconnect backoff of the Home Assistant WebSocket client (read at each reconnect) |
| `communication.stream_buffer_size` | `1` | int | Currently has no effect: seeded, but no code reads it |

### A2A Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `a2a.default_timeout` | `10` | int | Default agent timeout in seconds. Seeded database default is `10`; code fallback if the DB setting is absent is `5`. Read once at startup. |
| `a2a.max_iterations` | `3` | int | Currently has no effect: seeded, but no code reads it |
| `a2a.max_dispatch_timeout` | not seeded | int | Hard upper bound (seconds) on a single A2A dispatch, regardless of per-agent overrides. Code fallback `60`. Not seeded, so the settings API rejects it; it takes effect only if a row exists in the `settings` table. Read once at startup. |
| `agent.dispatch_timeout.<agent_id>` | not seeded | int | Per-agent dispatch timeout override; falls back to the agent's `AgentCard.timeout_sec` and then to `a2a.default_timeout`. Capped by `a2a.max_dispatch_timeout`. Not seeded, so the settings API rejects it; it takes effect only if a row exists in the `settings` table. The resolved value is cached per agent until restart or custom-agent reload. |

### Entity Sync Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `entity_sync.interval_minutes` | `30` | int | Background entity-index resync interval. `0` disables periodic syncing (entity index is still primed at startup). |

### Filler Agent Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `filler.enabled` | `false` | bool | Emit a short interim "thinking" sentence (`filler_push` frame) while the real answer is being generated. The HA integration speaks it as an in-stream preamble to the response. Never applied to the OpenAI-compatible `/v1` API (source `openai`). |
| `filler.threshold_ms` | `1000` | int | Minimum elapsed milliseconds before the filler agent is allowed to emit. |
| `filler.speculative_start` | `true` | bool | Start filler generation on streaming turns in parallel with intent classification instead of at dispatch, so the filler is ready by the threshold. The filler is pushed as soon as routing confirms a high-latency target and `filler.threshold_ms` (counted from request start) has passed -- the agent gets no extra head start beyond the threshold. For any other target the speculative call is discarded (one extra filler LLM call per streaming turn while `filler.enabled` is on). Set `false` when one single-slot local backend (e.g. Ollama or llama.cpp with one parallel slot) serves both the classifier and the filler model: the speculative call would queue against classification and delay routing. `false` restores the dispatch-time start. |

> **Recommendation:** Use `llama-3.1-8b-instant` for fast, low-cost filler generation.

### Mediation Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `mediation.model` | (empty) | string | LLM model used by the mediation pass, the multi-agent merge and system-line localization. Empty uses the orchestrator agent model. |
| `mediation.temperature` | `0.3` | float | Sampling temperature for the mediation call. |
| `mediation.max_tokens` | `2048` | int | Maximum tokens for the mediation reply. |
| `mediation.reasoning_effort` | (empty) | string | Reasoning effort of the personality mediation calls (blocking and streamed) and of the localization of system lines (canned error, timeout and status lines and executor templates translated into the turn language). Empty inherits the `reasoning_effort` of the orchestrator agent config and sends no override (the shipped behavior); otherwise one of `none`, `low`, `medium`, `high`. An invalid stored value inherits and logs one warning. Some models reject `none`; the call then fails and mediation falls back to the unmediated text (localization to the English text). |
| `mediation.merge_reasoning_effort` | (empty) | string | Reasoning effort of the call that merges the replies of several agents into one answer. Same values and fallback as `mediation.reasoning_effort`; independent of it. If the merge call fails, the bracket-prefixed per-agent replies are returned. |
| `mediation.stream_first_token_timeout_sec` | `15` | float | Streamed mediation: seconds to wait for the first content token (includes connection setup and any reasoning phase). Must be > 0; invalid values use the default. |
| `mediation.stream_idle_timeout_sec` | `10` | float | Streamed mediation: maximum silence between content tokens before the stream is aborted. Must be > 0; invalid values use the default. |
| `orchestrator.mediation_streaming_enabled` | `true` | bool | With a personality configured, stream the mediated reply as token frames (asides, `[FOLLOWUP]` and Markdown markers removed) for earlier TTS start. If nothing was emitted yet, a stall (see `mediation.stream_first_token_timeout_sec` / `mediation.stream_idle_timeout_sec`) sends the agent speech plus any reminder without a second mediation call; a stream error or empty output falls back to blocking mediation. `false` always uses blocking mediation (reply in the terminal frame). |

`mediation.model`, `mediation.temperature`, `mediation.max_tokens` and both reasoning keys are re-read on every settings write and apply to the next call without a restart. The Personality page edits the two reasoning keys as **Mediation reasoning** and **Merge reasoning** (default Inherit) and warns when the mediation model is not reported as a reasoning model.

### Personality Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `personality.prompt` | (empty) | string | Personality system prompt for the response mediation/rewrite pass. When non-empty, finalised speech is run through the mediation pipeline and the rewrite agent applies it on action-cache hits. |

Managed via `GET/PUT /api/admin/personality/config` and the dashboard
"Personality" page.

### Language Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `language` | `auto` | string | Conversation language. `auto` enables per-turn language detection; an ISO code (`en`, `de`, ...) pins all replies. The detected/forced language is injected into each agent's system prompt as a directive (see `container/app/agents/actionable.py`). |

### Home Context Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `home.timezone` | (empty) | string | Override timezone for time/date references in agent prompts. Empty falls back to HA's configured timezone. Changing it via the admin settings API applies on the next request (the cached home context is dropped). |
| `home.location_name` | (empty) | string | Friendly home name surfaced in prompts and the personality pipeline. Empty falls back to HA's configured location name. Applies on the next request, like `home.timezone`. |

Precedence per field: a non-empty override always wins over HA `/api/config`; without an override the HA value is used, then the last value fetched from HA, then `UTC` / empty. The resolved home context is cached for 1 hour after a successful HA fetch and retried after 60 seconds when HA was unreachable. Override changes apply on the next refresh.

### Voice / Speaker Identification Settings

Identifies the speaker of Assist voice turns teed in by the bridge STT wrapper (integration option `stt_entity_id`, see [Home Assistant Integration Options](#home-assistant-integration-options)). A recognized speaker is personalization context only (name, sender of sent messages and, when the profile is linked to a Home Assistant user and the request carries none, session memory and calendar user mapping): it never changes `user_id`, entity visibility, or authorization. A misidentified or spoofed voice (similar voice, recording) of a linked profile gets that person's memory and calendar data read out on a shared speaker; the profile's link to a Home Assistant user is what enables this, so leave the profile unlinked if that is unacceptable. Edited on the dashboard **Voice Profiles** page or via `PUT /api/admin/settings`; numeric values outside the listed ranges are rejected by the settings API and clamped at runtime. Migration 51 moved `margin` (0.05 to 0.12), `min_duration_s` (1.5 to 1.0) and `min_enroll_duration_s` (2.0 to 1.5) to the new defaults only where the stored value still equaled the old default; customized values were kept. Migration 57 sets `threshold` to 0.45, `margin` to 0.15 and `enroll_min_similarity` to 0.5 for every stored row, customized values included (a missing row falls back to the default), because the values are calibrated for the ERes2Net speaker model and values tuned for the previous CAM++ model do not carry over (one info log line per changed key).

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `voice.speaker_id.enabled` | `false` | bool | Master toggle. When off, `/ws/voice` answers `disabled` and no enrollment sample is stored. Switching it on (any settings write, e.g. the Voice Profiles page or `PUT /api/admin/settings`) and starting the container while it is on warm up the embedding engine and the voice-activity detector (Silero VAD) in the background (at startup followed by one re-embedding of recorded samples of an older speaker model, see the user guide); voice turns arriving before the engine is ready report `unavailable` instead of waiting, identification turns before the VAD is ready are embedded whole (`vad=false`), and enrollment turns while it is still loading report `unavailable` (`vad_not_ready`) and store nothing. |
| `voice.speaker_id.threshold` | `0.45` | float | Minimum cosine similarity (`0.0-1.0`) between the turn embedding and a profile centroid |
| `voice.speaker_id.margin` | `0.15` | float | Minimum score gap (`0.0-1.0`) between the best and second-best profile (second-best counts as `0` with one profile). A turn whose best profile leads by less reports `unknown` |
| `voice.speaker_id.min_duration_s` | `1.0` | float | Minimum seconds of detected speech for identification (`0-30`). Counts detected speech (summed speech segments, without pauses or padding; the whole turn when the VAD is unavailable); shorter turns report `too_short` (reason `no_speech` when no speech was detected) |
| `voice.speaker_id.min_enroll_duration_s` | `1.5` | float | Minimum seconds of detected speech for an enrollment sample (`0.5-30`); shorter samples are rejected (`rejected_too_short`) and do not count |
| `voice.speaker_id.enroll_min_similarity` | `0.5` | float | Enrollment consistency guard (`0.0-1.0`): once a profile has at least two accepted samples of the current model (from the third sample on), a sample whose cosine similarity to the centroid of all accepted samples is below this value is rejected (`rejected_inconsistent`); the second sample is not checked against the first alone, so one poor first sample cannot block an enrollment. When a session reaches its sample count and the profile has at least four samples of the current model, the session's worst sample is deleted and replaced by one more sample when its similarity to the centroid of the profile's other samples (leave-one-out) is below this value; at most three replacements per session, older samples are never removed. A sample that does not lead the closest other profile by at least half of `voice.speaker_id.margin` (this includes scoring higher against another profile), or a first sample that would be identified as another profile, is never rejected for that: the enrollment declares the speaker, so it is stored with the warning `closer_to_other` |
| `voice.speaker_id.wait_ms` | `500` | int | Wait budget (`0-3000` ms) of the conversation turn for a speaker result, counted from the start of the lookup (which runs concurrently with classification; the memory search of an anonymous voice turn waits for the speaker within this budget). A result that arrives before dispatch is always used; at dispatch the turn blocks at most the rest of the budget |
| `voice.speaker_id.num_threads` | `2` | int | CPU threads for the speaker-embedding model (`1-8`). A change reloads the model in the background; voice turns keep using the loaded model until the new one is ready |
| `voice.speaker_id.keep_audio` | `false` | bool | Record voice turns for later assignment to a profile (Voice Profiles page, **Recorded Turns**). When on, every identification turn with at least `min_duration_s` of speech that produced an embedding (`identified`, `unknown`, and `no_profiles` while no profile exists) keeps its silence-trimmed speech as a 16 kHz mono WAV in `<data dir>/voice_turns/` plus a `voice_turns` row (result, embedding, linked trace). Every stored enrollment sample (armed enrollment, confirmed by the bridge) is recorded the same way with status `enrolled`, linked to its sample. Rejected or unconfirmed enrollment turns, turns without an embedding and turns the bridge aborts (no transcript, disconnect) are not kept. Checked again when the recording is written, so turning it (or `enabled`) off also skips turns in flight; existing recordings expire or are deleted on the page |
| `voice.speaker_id.audio_retention_days` | `30` | int | Days a recorded voice turn is kept (`1-365`). Expired recordings and orphaned audio files (older than one hour) are deleted one minute after startup and then hourly, also while `keep_audio` is off |

### Voice Wake Word Setting

For voice setups that pass the whole utterance including the wake word to speech-to-text (so short commands are not clipped), the wake phrase is removed at the Home Assistant conversation boundary (`/api/conversation`, `/api/conversation/stream`, `/ws/conversation`). Dashboard chat, AI tasks, wake briefings and the OpenAI-compatible endpoint are not affected. Edited on the dashboard **Settings** page (category **Voice**) or via `PUT /api/admin/settings`; migration 56 adds the key to existing databases.

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `voice.wake_words` | `""` (off) | string | Comma-separated wake phrases (up to 500 characters; a phrase may have several words, for example `alexa, hey jarvis, ok nabu`). A phrase is removed only from the very start of the utterance (after leading whitespace and punctuation), case-insensitively and on word boundaries (`alexa` does not match `Alexander`); punctuation between the phrase words (`Hey, Jarvis`) and separators after it (`, . ! ? : ; -`) are tolerated and removed. At most one phrase is removed, the longest matching one wins, and the remaining text keeps its casing. An utterance that consists only of a wake phrase (plus whitespace and punctuation, for example `Alexa?`) is not stripped: it is finalized as a silent `noise` turn without any LLM call (trace `noise_reason: wake_word_only`; root attribute `wake_word_only`). Only configured phrases count, no spelling variants. The stripped text is what the action and routing caches, classification, stored turns and agents see; the trace root span records the removed phrase as `wake_word_stripped` |

### Approval Settings

Approval of sensitive actions (unlock/open a lock, arm or disarm an alarm,
open/position/toggle a cover with device class `garage`, `gate` or `door`);
behavior per channel in the [User Guide](user-guide.md#sensitive-actions-need-approval).
Changed via `PUT /api/admin/settings`; changes apply within the 60-second
settings cache. A failed settings read keeps approval on with an empty
allowlist.

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `approval.enabled` | `true` | bool | Ask for a spoken or typed yes before a sensitive action runs and refuse sensitive actions from AI tasks, delayed actions (delayed alarm arming excepted) and other non-interactive callers. `false` disables the approval gate and the write backstop entirely. |
| `approval.allowlist_entities` | (empty) | string | Entity ids whose sensitive actions run without a question, also from AI tasks and delayed actions. Comma-separated (`lock.shed, cover.garage_door`) or a JSON list (`["lock.shed"]`); case-insensitive; invalid JSON counts as empty. |

### General Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `general.conversation_context_turns` | `3` | int | Number of prior conversation turns retained for recent runtime context; honored by the orchestrator and clamped to `1..20` |
| `agents.actionable.primary_text_source` | `original_when_translated` | string | Currently has no effect: seeded (`original_when_translated` or `description_first`), but no code reads it |
| `orchestrator.organic_followup_enabled` | `false` | bool | Offer a follow-up prompt after successful voice responses |
| `orchestrator.organic_followup_probability` | `0.08` | float | Probability (0.0-1.0) of appending a follow-up offer to successful responses |

### Other Settings Keys

| Key | Default | Seeded | Description |
|-----|---------|--------|-------------|
| `ha_url` | (empty) | yes | Home Assistant base URL (http/https); set by the setup wizard, read by the REST and WebSocket clients. |
| `ollama_base_url` | `http://localhost:11434` (code fallback) | no | Ollama API URL; written by the setup wizard and the Ollama provider endpoint. |
| `custom_openai_provider.name`, `.base_url`, `.headers` | (empty) | yes (migration 33) | Custom OpenAI-compatible provider: display name, base URL and extra headers (JSON, default `{}`). |
| `notification.profile` | JSON, created at startup when absent | at startup | Notification profile for timers and alarms (`PUT /api/admin/notification-profile`). Fields: `tts_enabled`, `tts_engine`, `persistent_enabled`, `push_enabled`, `push_targets`, `voice_followup_enabled`, `tts_to_listen_delay`, `chime_enabled`, `chime_url`, `ring_sounds_enabled`, `sound_base_url` (the last three under [Home Assistant helper alarms](#home-assistant-helper-alarms)). |
| `orchestrator.voice_followup_delay` | (unset) | no | Overrides the profile's `tts_to_listen_delay` (seconds) for voice follow-ups. Not settable through the API. |
| `tts.engine` | `tts.google_translate_say` (code fallback) | no | TTS entity used by `send-agent` for TTS delivery. Not settable through the API. |
| `state_verify.ws_timeout_sec` | `1.5` (code fallback) | no | Seconds the action executor waits for the state-change event after a service call. Not settable through the API. |
| `state_verify.poll_interval_sec` | `0.25` (code fallback) | no | Poll interval of the state verification fallback. Not settable through the API. |
| `state_verify.poll_max_sec` | `1.0` (code fallback) | no | Maximum polling time of the state verification fallback. Not settable through the API. |
| `entity_index.schema_version`, `entity_index.embedding_model` | (internal) | no | Runtime state written by the entity-index bootstrap; do not edit. |

## Agent Configuration

Each agent has per-agent settings stored in the `agent_configs` table:

| Field | Default | Description |
|-------|---------|-------------|
| `enabled` | `1` (column default; seeded rows differ, see below) | Whether the agent is active |
| `model` | Varies per agent | LLM model identifier (e.g., `groq/llama-3.1-8b-instant`, `openrouter/openai/gpt-4o-mini`) |
| `timeout` | `5` (column default) | Per-call LLM provider timeout in seconds. Non-domain agents retry once after a timeout when the dispatch budget still allows it; domain agents never retry a timed-out call. Transient provider errors (rate limit, overload, 5xx) are retried once on every agent when the call's time budget allows it, without a setting ([Architecture](architecture.md#dispatch-failures-and-timeouts)) |
| `max_iterations` | `3` | Maximum LLM-to-tool rounds in an MCP tool-calling loop (general and custom agents); afterwards the agent is forced to answer without tools |
| `temperature` | `0.2` (column default) | LLM sampling temperature |
| `max_tokens` | `1024` (column default) | Maximum tokens per LLM response |
| `reasoning_effort` | (empty); `none` for `rewrite-agent` | Reasoning-effort hint: empty (dashboard "Default") sends no parameter; `none`, `low`, `medium`, or `high` is sent as `reasoning_effort` with `drop_params=True`, so litellm drops it for models it does not list as reasoning-capable. Reasoning models that do not accept the value (for example `none` on gpt-oss or gpt-5) can reject the call. |

> **Model recommendation:** For **routable agents**, use `openai/gpt-oss-120b` and set `reasoning_effort` to `Low`. For **filler and rewrite agents**, use `llama-3.1-8b-instant`.

Seeded `agent_configs` rows (timeout in seconds / temperature / `max_tokens`):

| Agent | Seeded | Model | Timeout / temperature / max tokens |
|-------|--------|-------|------------------------------------|
| `orchestrator` | enabled | `groq/llama-3.1-8b-instant` | 10 / 0.3 / 4096 |
| `light-agent`, `music-agent` | enabled | `openrouter/openai/gpt-4o-mini` | 5 / 0.2 / 2048 |
| `general-agent` | enabled | `openrouter/openai/gpt-4o-mini` | 5 / 0.5 / 2048 |
| `wake-briefing-composer` | enabled | `openrouter/openai/gpt-4o-mini` | 5 / 0.5 / 2048 |
| `filler-agent` | enabled | (none) | 3 / 0.7 / 1024 |
| `timer-agent`, `calendar-agent`, `climate-agent`, `media-agent`, `cover-agent`, `vacuum-agent`, `scene-agent`, `automation-agent`, `security-agent`, `lists-agent` | disabled | `openrouter/openai/gpt-4o-mini` | 5 / 0.2 / 2048 |
| `send-agent` | disabled | `openrouter/openai/gpt-4o-mini` | 5 / 0.2 / 512 |
| `presence-agent` | disabled | `openrouter/openai/gpt-4o-mini` | 5 / 0.2 / 2048 |
| `rewrite-agent` | disabled | `groq/llama-3.1-8b-instant` | 2 / 0.5 / 1024 |
| `vision-agent`, `task-formatter` | enabled | see [AI task helper models](#ai-task-helper-models) | see there |

Enable the agents you want routable on the Agents page. `send-agent` delivers
messages to phones, satellites, and notification targets.

`presence-agent` (who is home, read-only) is seeded disabled because it reads
personal location data; enable it on the Agents page. Its default visibility
rules include the `person` and `device_tracker` domains; narrow them there to
limit which people it may report.

### AI task helper models

Two `agent_configs` rows configure the models of the AI-task endpoint
(`POST /api/ai_task`, used by Home Assistant `ai_task.generate_data`). They
appear on the dashboard Agents page (model, timeout, temperature, prompt) but
are never routing targets.

| Agent | Default model | Default timeout / temperature / max tokens | Purpose |
|-------|---------------|--------------------------------------------|---------|
| `vision-agent` | `openrouter/openai/gpt-4o-mini` (same as the seeded `general-agent`) | 30 s / 0.2 / 1024 | Describes image attachments before the task is routed. Must be an image-capable model: a model litellm reports as non-vision makes image tasks fail with HTTP 502. Prompt: `vision.txt`. |
| `task-formatter` | `openrouter/openai/gpt-4o-mini` | 15 s / 0.1 / 2048 | Turns the task result into a JSON object for the requested `structure` (JSON mode where the provider supports it, one repair attempt). Prompt: `task-formatter.txt`. |

Disabling `vision-agent` rejects tasks with attachments, and disabling
`task-formatter` rejects tasks with a `structure` (HTTP 502). Both rows are
seeded on fresh installs and added by schema migration 52 on upgrades.

### Wake briefing for internal alarms

Internal AgentHub alarms created through `set_datetime` can now opt into
an additional spoken wake briefing by including
`parameters.briefing=true`. This applies only to AgentHub-managed
internal alarms, not HA native plain timers and not the deferred
security sentinel work.

- Configure the feature from the Timers dashboard card labeled
  **Wake Briefing**.
- The composer can include date/weekday/time facts, weather, news,
  visible calendar events, and optional user-selected sensor entities.
- Weather and news are gathered through the orchestrator's A2A gateway;
  calendar events and sensor states come from the HA REST client.
- If a briefing source fails or times out, the remaining sources still
  compose. If the overall composition fails, the system falls back to
  the plain alarm message.
- The wake-briefing admin endpoints validate `news_count` (1-10), `timeout_seconds` (1-60) and require a non-empty `composer_prompt`.
- `wake_briefing.sensor_entities` must use `domain.object_id` values.
  Visibility rules still apply, so hidden entities are skipped.

The orchestrator uses a lower temperature (0.3) for consistent intent classification.

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `wake_briefing.enabled` | `true` | bool | Enable LLM-composed wake briefings for internal alarms |
| `wake_briefing.sources.weather` | `true` | bool | Include weather summary in wake briefings |
| `wake_briefing.sources.date` | `true` | bool | Include current date and weekday in wake briefings |
| `wake_briefing.sources.news` | `true` | bool | Include news headlines in wake briefings |
| `wake_briefing.sources.calendar` | `true` | bool | Include calendar events for the next 24 hours in wake briefings |
| `wake_briefing.sources.sensors` | `false` | bool | Include configured sensor states in wake briefings |
| `wake_briefing.sensor_entities` | `[]` | json | List of sensor `entity_id`s to read for wake briefings |
| `wake_briefing.news_query` | `top news today` | string | User text dispatched to general-agent for news |
| `wake_briefing.news_count` | `3` | int | Requested number of news headlines |
| `wake_briefing.timeout_seconds` | `10` | int | Total budget for composing a wake briefing before falling back |
| `wake_briefing.composer_prompt` | (see seeded default) | string | System prompt for the wake-briefing composer LLM |

### Home Assistant helper alarms

The alarm monitor rings an `input_datetime` helper (with a time part) only
when the helper carries the HA label named by `alarm_monitor.label` AND is
visible to `timer-agent`. Unlabeled helpers are ignored; when helpers exist
but none carries the label, a warning is logged once after startup.

The default `timer-agent` visibility rules include the `input_datetime` and
`assist_satellite` domains (with `timer_list`, `persistent_notification` and
`media_player`), so on a default install only the label is needed. If you
restricted the `timer-agent` rules yourself, keep `input_datetime` (alarm
helpers) and `assist_satellite` (announcements) allowed. `timer-agent` never
offers `input_datetime` helpers to its LLM as action candidates; the rule
only lets the alarm monitor ring them.

For [native countdowns](user-guide.md#native-satellite-countdowns), schema 60
adds `timer_list` only to the exact previous factory rules. Custom rules need
visibility of the satellite and its list. To allow silencing an Echo's timer,
include its specific Timer ringing sensor and Stop ringing button using
`entity_include`. The defaults grant neither domain.

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `alarm_monitor.label` | `agenthub_alarm` | string | HA label id or name that opts a helper in as an alarm. Letters, digits, `_`, `-`, and spaces only. Empty disables helper alarms. |

Notification targets for timers and alarms (assist satellites and media
players found through the origin device or the origin room) must be visible
to `timer-agent`. Deferred device actions (`delayed_action`, sleep timers)
are checked against the visibility rules of the agent that owns the target
domain (for example `light-agent` for `light.*`, `security-agent` for
`lock.*`), and only argument-free services on a per-domain allow-list can be
scheduled; unlocking and disarming are never schedulable.

Ring sounds: timers play a three-chime sound (about 6 s) and alarms their own
four-beep sound (about 7.5 s) before the spoken announcement. They are the
files `timer.wav` and `alarm.wav` under `/dashboard/static/sounds/` (rebuilt
by `scripts/gen_ring_sounds.py`; static files need no login). The notification
profile (`PUT /api/admin/notification-profile`) controls them:

| Key | Default | Description |
|-----|---------|-------------|
| `sound_base_url` | empty | URL under which the satellite can reach the container, for example `http://192.168.1.5:6081`. Empty keeps the satellite's own announce sound. Plain `http` on the LAN is the safe choice for small ESPHome satellites. |
| `ring_sounds_enabled` | `true` | Switch for the ring sounds. |
| `chime_url` | `media-source://media_source/local/notification.mp3` | Media-player fallback chime. Left at the default it is replaced by the ring sound; any other value is played as given. |

Internal helper agents (`filler-agent`, `rewrite-agent`,
`wake-briefing-composer`) participate in the pipeline but are not
user-routable intent targets and are not listed in the dashboard's
intent-routing configuration. `notification-dispatcher` is only the LLM
agent id of the timer/alarm TTS message call; it has no `agent_configs` row.
`cancel-interaction` and `noise` are pipeline directives of the classifier,
not agents.

### Calendar Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `calendar.reminder_injection.enabled` | `true` | bool | Enable proactive calendar reminder injection into orchestrator responses |
| `calendar.reminder_injection.offsets` | `[1440, 60, 15]` | json | Currently has no effect on reminders: only `GET/POST /api/admin/calendar/settings` reads and writes it. The injector uses each user mapping's own offsets, or `[15, 60, 1440]` when no user matches; per event only the closest applicable offset fires, once |
| `calendar.reminder_injection.lookahead_hours` | `24` | int | How many hours ahead to look for upcoming calendar events |

### Media Agent Settings

| Key | Default | Type | Description |
|-----|---------|------|-------------|
| `media.stream_prefer_cast` | `true` | bool | Send camera pictures, videos, images and HLS streams requested on a player that is not a Google Cast entity to the one visible Cast entity of the same device (same manufacturer, model and device name). Audio and music are never redirected. `false` always streams to the named player. Seeded on startup; not on the dashboard Settings page. See [User Guide](user-guide.md#camera-on-a-tv-or-screen). |

## Per-Satellite Settings

Settings for one Assist satellite are stored in the `satellite_profiles` table, one JSON profile per Home Assistant device ID, not in the `settings` table. They are edited on the dashboard **Satellites** page or via `PUT /api/admin/satellites/{device_id}/profile` ([API Reference](api-reference.md#admin----satellites)); a profile with every field unset is deleted. Changes apply to the next request without a restart.

| Field | Default | Type | Description |
|-------|---------|------|-------------|
| `preferred_player` | unset | `media_player` entity ID | Player the media and music agents mark as `preferred for music` for requests from this satellite. Only used when the agent may see the player; a named destination in the request still takes precedence. See [User Guide](user-guide.md#satellites). |
| `linked_player` | unset | `media_player` entity ID | Player that plays through this satellite's speaker, typically its Music Assistant player when no automatic link exists. The agents treat it as linked to the listening device and as one playback with the device's own player. Must not be a player of the same device. |

## Custom Agents

Custom agents are stored in the `custom_agents` table and registered at
runtime as A2A agents with IDs shaped as `custom-{name}`. Names supplied
through the admin API are normalized to stable lowercase slugs and cannot
include the `custom-` prefix.

Creating or updating a custom agent synchronizes the runtime stores used
by the rest of the system:

- `agent_configs` gets a matching `custom-{name}` row, so LLM calls use
  the same real configuration lookup as built-in agents. `model_override`
  becomes the config model; when it is omitted, the custom agent copies
  practical defaults from `general-agent`.
- `mcp_tools` is mirrored into `agent_mcp_tools`, which is the runtime
  source used by the MCP tool manager for both built-in and custom agents.
- `entity_visibility` is mirrored into `entity_visibility_rules` using
  the same rule types as the entity visibility API.
- `enabled=false` keeps the config row disabled and clears active MCP and
  visibility assignments. Deleting a custom agent removes the config row
  and clears those assignments.

Entity visibility for custom agents applies to entity-resolution helpers
and HA-facing action paths that a custom agent uses through AgentHub's
container runtime. LLM-only prompt text is not an entity access-control
boundary by itself, and MCP tools must still be treated as trusted
in-process capabilities scoped by their own tool behavior: tool calls
that name a hidden `entity_id` are rejected, but name- or area-based
tool arguments are not mapped to entities (see the MCP section below).

## Entity Matching Configuration

Entity matching signal weights are stored in the `entity_matching_config` table and can be adjusted from the admin dashboard; the weights are read once at startup, so a change needs a container restart (the embedding signal was removed; a stale `weight.embedding` row is deleted by schema migration 42):

- **Levenshtein distance** -- Fuzzy string matching
- **Jaro-Winkler similarity** -- String similarity favoring prefix matches
- **Phonetic matching** -- Soundex/Metaphone for sound-alike names
- **Alias lookup** -- Exact match from the aliases table

Aliases live in the `aliases` table; there is no dashboard alias editor. Home Assistant voice aliases are not read today (see [Architecture](architecture.md#entity-names) for the limitation). Example: alias "nightstand lamp" resolves to `light.bedroom_nightstand`. Optional user aliases from `/data/entity_aliases.yaml` are written to the same table during the entity-index prime, and the alias cache is reloaded afterwards. A query that equals an alias (after the shared folding) is an exact deterministic match; visibility rules and the executor's allowed domains still apply.

## Cache Configuration

Cache thresholds and max entries are managed as SQLite settings (see Cache Settings above). The cache tier settings (`cache.enabled`, `cache.routing.*`, `cache.action.*`, `cache.lru.*`) are read once at startup and need a container restart; `cache.validator.*` and `cache.compound_utterance_bypass` apply without one (see [Reload Behavior](#reload-behavior)).

The routing cache and action cache use separate SQLite tables. Each entry stores the SHA-256 hash key, metadata (agent ID, timestamp, hit count), and the cached decision or response.

Cache can be flushed per tier or entirely from the admin dashboard or via the API (`POST /api/admin/cache/flush`).

## Analytics

Stored traces and dashboard trace detail expose per-span whole-call latency (`latency_ms`) and, on streaming LLM calls, time-to-first-token (`ttft_ms`) and tokens-per-second (`tps`). Non-streaming calls record only `latency_ms` (first-chunk timing does not exist there).
The `cache_lookup` span carries a numeric `cache_tier` metadata field: `0` = miss (neither tier) or skipped lookup (`hit_type` `skipped` plus `skip_reason`), `1` = routing hit, `3` = action hit. (Tier 2 -- exact routing hit with cached entity bindings -- was removed; agents recall entities themselves.)
The `/api/admin/analytics/tokens` endpoint aggregates average latency, TTFT, and TPS across requests, grouped by agent and provider.

## MCP Server Configuration

MCP (Model Context Protocol) servers are managed through the admin dashboard or API (`/api/admin/mcp-servers`):

- **Transport**: `stdio` (subprocess) or `sse` (HTTP/Server-Sent Events). The legacy `http` alias was removed in 0.13.0; see `VERSION.md`.
- **Command/URL**: The subprocess command or server URL
- **Environment variables**: Key-value pairs passed to the subprocess
- **Timeout**: Connection timeout in seconds (default: 30)

MCP tools are discovered automatically after connection and can be assigned to specific agents.

Tool-calling runtime limits (`app/agents/tool_calling.py`, `app/llm/client.py`):

- **Exact tool names only:** a tool call is executed only when its name matches an assigned tool exactly (a leaked `<|...|>` control-token suffix is stripped). Unknown or misspelled names are never remapped to another tool; the LLM receives an error listing the valid names.
- **Round limit:** the agent's `max_iterations` config bounds the LLM-to-tool rounds.
- **Whole-loop deadline:** the loop is bounded by the agent's dispatch budget (`agent.dispatch_timeout.<agent_id>`, else the agent card's `timeout_sec`, capped by `a2a.max_dispatch_timeout`, minus 0.5 s). Provider timeouts and tool calls are clamped to the remaining budget, one second is reserved for the final answer, and the loop forces the final answer when less than one second remains.
- **Result size:** each tool result is truncated to 8000 characters before it is fed back to the LLM.
- **Entity visibility guard:** before a tool runs, every entity-id-shaped token in its arguments that exists in the entity index is checked against the agent's visibility rules; a reference to a hidden entity rejects the call. See [plugin-development.md](plugin-development.md) for the limits of this guard.

## Security Configuration

- **API Key**: Generated during setup, used for HA integration <-> container authentication. Stored Fernet-encrypted in the `secrets` table.
- **Admin Accounts**: Username + bcrypt-hashed password in the `admin_accounts` table. Session-based authentication for the dashboard using signed cookies.
- **HA Token**: Long-Lived Access Token stored Fernet-encrypted in the `secrets` table.
- **LLM API Keys**: Stored Fernet-encrypted in the `secrets` table.
- **Live Input Sanitization**: REST, SSE, WebSocket, and dashboard chat turns are sanitized once at ingress before they become `AgentTask` text. The sanitizer strips null/control characters, applies the configured length bound, and preserves normal entity and room names, including non-English characters such as German umlauts.
- **Prompt-Injection Detection**: Known prompt-injection patterns are detected on the sanitized live text and propagated as additive task context metadata. Detection is not a hard rejection; deterministic routing, entity resolution, cache lookup, service execution, and action verification continue to use the sanitized plain text.
- **Prompt Delimiting**: Free-form user content is wrapped with explicit user-input delimiters before it is placed in LLM prompt messages. The delimited form is only used at LLM message boundaries; cache keys, verbatim terms, entity matching, and Home Assistant service payloads use the sanitized plain text.

## Home Assistant Integration Options

These options live in the HA integration's options dialog (Settings -> Devices & Services -> HA-AgentHub -> Configure), not in the container. Changing them reloads the config entry. Container URL and API key are changed with **Reconfigure** (same menu), and a rejected key triggers HA's **Re-authenticate** flow; see [Deployment](deployment.md).

| Option | Default | Description |
|--------|---------|-------------|
| `ship_logs` | `false` | Ship the integration's own log records (`custom_components.ha_agenthub` package logger) to the container's log buffer via `POST /api/logs/ingest`, batched every 5 seconds. |
| `ship_logs_level` | `DEBUG` | Minimum level for shipped records: `DEBUG`, `INFO`, `WARNING`, or `ERROR`. Gated by a handler-level filter only; the HA logger's own level still applies, so records below the effective HA log level never reach the shipper. |
| `ws_receive_timeout` | `120` | Response timeout in seconds (UI label "Response timeout"): bounds each bridge WebSocket receive wait and the whole REST fallback request. The options flow accepts finite positive numbers, including decimals. `0`, negative values, booleans, nonnumeric values, `NaN`, and infinities are rejected. Invalid legacy stored values use the default at runtime. |
| `stt_entity_id` | (empty) | STT entity wrapped by the "HA-AgentHub STT" entity (UI label "Speaker identification STT entity"), e.g. Home Assistant Cloud or a Wyoming STT. When set, the bridge adds the wrapper entity; it mirrors the inner entity's capabilities, passes audio and transcript through unchanged, and tees a best-effort copy of 16-bit mono PCM audio to the container's `/ws/voice`. The wrapper itself is rejected. Clearing the field removes the wrapper entity. |

Notes:

- Log content is shipped **as-is**; secret scrubbing is the shipper's responsibility (the container does not redact ingested records). Only the integration's own package logger is captured.
- Shipped logs live in the container's in-memory log buffer; only WARNING and above survive a container restart (persisted to `$LOG_DIR/warnings.jsonl`, see [Troubleshooting](troubleshooting.md#remote-logs-not-visible)).
