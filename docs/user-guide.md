# HA-AgentHub User Guide

This guide walks through the HA-AgentHub admin dashboard and explains how to use each page day-to-day. It assumes the Docker container is already running and the setup wizard has been completed. For installation and first-time setup, see the [Deployment Guide](deployment.md) and [README](../README.md).

## What HA-AgentHub Is

HA-AgentHub is a multi-agent AI assistant for Home Assistant. It has two main parts:

1. **Docker container** -- the AI backend that runs orchestration, agents, caching, entity matching, and the dashboard.
2. **Home Assistant custom integration** -- a thin bridge that forwards voice or text turns to the container and streams responses back.

All runtime configuration is managed through the admin dashboard at `/dashboard/`.

You can ask the assistant about itself, for example "What can you do?" or "How do I add an MCP server?". The general agent answers from the live list of agents, plugins, and MCP servers, and from this guide, the configuration reference, the troubleshooting guide, and the README, which are bundled into the container image. Answers cover only what these sources describe.

## First Launch / Setup Wizard

On first launch, every route redirects to the setup wizard at `/setup/`. The wizard has five steps:

1. **Admin account** -- create the username and bcrypt-hashed password used to log in to the dashboard.
2. **Home Assistant connection** -- enter the HA URL and a Long-Lived Access Token. Use the **Test Connection** button to verify connectivity.
3. **Container API key** -- an API key is generated automatically. Copy it immediately; it is shown only once. This key is needed when you configure the HA integration.
4. **LLM providers** -- enter API keys for OpenRouter or Groq, an Ollama URL, or a custom OpenAI-compatible endpoint (name, base URL, API key; a filled custom field requires a valid `http(s)://` base URL, and a blank name defaults to "Custom Provider"). Use the **Test** buttons (OpenRouter, Groq, custom provider); they list the provider's models (no tokens are used) and report how many are available or why the check failed. Cerebras and Anthropic keys and custom provider headers are configured later under **Settings > LLM** in the dashboard.
5. **Review** -- confirm the settings and complete setup. The container initializes the entity index, cache, and agents, then redirects to the dashboard.

![Login page for admin session access](screenshots/01_login_page.png)

After setup is complete, visiting `/dashboard/` shows the login page. Log in with the admin account created in step 1. The password is stored as a bcrypt hash in SQLite and the session uses a signed cookie.

If you need to rerun the wizard, clear the `setup_state` table in SQLite and restart the container. See [Troubleshooting](troubleshooting.md) for the exact command.

## Dashboard Navigation

After setup, the dashboard is available at `/dashboard/`. The left sidebar is organized into five collapsible groups:

| Group | Purpose | Pages |
|-------|---------|-------|
| **Operate** | Day-to-day monitoring and testing | Overview, Chat, System Health, Analytics, Traces, Logs |
| **Configure** | Agent and runtime configuration | Agents, Custom Agents, Personality, Entity Index, MCP Servers, Plugins |
| **Domain Data** | Home Assistant entity mappings, satellites, schedules and voice profiles | Send Devices, Satellites, Timers, Calendar, Persons, Voice Profiles |
| **Performance** | Cache inspection and tuning | Cache |
| **System** | Advanced runtime settings | Settings |

Group expand/collapse state is saved in the browser. Open the global command palette with **Cmd+K** (macOS) or **Ctrl+K** (Windows/Linux) to jump quickly to any page.

## Operate

The **Operate** group contains the pages you will use most often to monitor and test the system.

### System Overview

The **System Overview** page at `/dashboard/` is the landing page. It shows:

- **Primary metrics** -- requests, average latency, and cache hit rate for the current window; active agents, indexed entities, and conversations appear below. The page refreshes every 30 seconds and falls back to the last seven days when no recent data is available.
- **Warnings** -- a banner appears when agent timeouts or rewrite failures occurred in the window.
- **Health badges** -- a quick color-coded summary of subsystem health.
- **Agent Activity** -- a live activity orb for the agents currently working.
- **Request-trend chart** -- requests over the last 24 hours (seven days in the fallback).
- **Agent-distribution chart** -- horizontal bars compare request counts by agent.
- **Cache-tier chart** -- a stacked bar shows routing hits, action hits, and misses.
- **Recent activity table** -- the latest requests, agents, and latency; **View all** opens Request Traces.

Use this page to confirm the system is active and to spot sudden changes in cache hit rate or latency.

### Chat Test Interface

The **Chat** page at `/dashboard/chat` lets you send test commands directly to the orchestrator without using Home Assistant. It is useful for checking how a command will be interpreted before you rely on it from a voice assistant.

- Choose a sample prompt to fill and focus an empty composer, or type your own command. Suggestions preserve existing drafts and never send a request.
- Review the command and press **Send**.
- Watch the streamed response appear in the chat panel.
- Click **Clear** to reset the conversation. Filler phrases are shown as separate "Filler" bubbles.

**Tip:** If a command fails to match the right entity, use the Entity Index page to preview the match, give the entity a clearer name in Home Assistant, or tune the matching weights under **Settings > Entity Matching**, then test again here.

### System Health

![System Health page showing subsystem status cards](screenshots/04_system_health.png)

The **System Health** page at `/dashboard/system-health` displays one card per subsystem and refreshes automatically every 15 seconds:

- Home Assistant
- Entity Index
- Cache System
- MCP Servers
- Task Queue
- Container Uptime

Each card uses a color to indicate status. Green means healthy; yellow means warning; red means the subsystem is down or failing. Start here when the dashboard feels slow or commands stop working.

### Analytics

![Analytics page showing request metrics and latency percentiles](screenshots/05_analytics.png)

The **Analytics** page at `/dashboard/analytics` provides deeper operational metrics:

- **Time-range selector** -- choose from 1 hour to 30 days.
- **Summary cards** -- total requests, average latency, cache hit rate, and conversations.
- **Requests over time** -- a chart of requests in the selected range.
- **Cache tier breakdown** -- a chart of hits and misses per tier.
- **Errors by type** -- shown only when errors occurred in the range.
- **Per-agent performance** -- requests, average latency, and p50, p95, p99 latency per agent.
- **Token usage by agent** -- input tokens, output tokens, and calls.
- **Rewrite stats** -- total rewrites, average latency, successes, and failures.

Use this page to identify trends, measure the impact of a settings change, or decide whether an LLM provider is too slow.

### Request Traces

The **Request Traces** page at `/dashboard/traces` lists every processed request:

- **Request links** -- the utterance opens trace detail; timestamp, agents, duration, source, device, identified user (Home Assistant person name, else the voice-identified speaker; cache-replayed requests show a name only for Home Assistant users whose person was already cached), confidence, and label remain visible beside or below it. Phone layouts stack this information.
- **Search and filters** -- search user input, identified user names, or conversation IDs, then narrow by agent, label, or date. **Reset filters** clears the active selection. Dates are UTC calendar days (`To` includes that whole day); displayed timestamps are browser-local.
- **Paging and export** -- page controls appear above and below results; **Export CSV** exports the filtered list.
- **Refresh states** -- existing results remain visible during refresh. Errors offer Retry; an empty dataset is distinguished from no filter matches.

Trace detail starts with the request summary and input/response panels. The summary's **Identity** group appears whenever the turn has a Home Assistant user, a person name, a speaker lookup, or a voice identity: resolved name with a badge for where the name came from (**HA account**, **Voice**, **None**), **Personalization** (whose memory and calendar were used; can differ from the name source, for example an HA user without a person entity who was recognized by voice), linked person entity, HA user id (shortened; full id in the tooltip), the voice result (speaker name, status, score, margin) and the speaker profile's linked HA user. The span timeline shows parent/child nesting and elapsed offsets, including parallel work. Select a span with pointer or keyboard to inspect **Overview**, **Input / Output**, and **Metadata**. For a `memory_retrieval` span, **Loaded memories** lists each matched past session (session link to its traces, similarity, last turn date, snippet, continuation turn count, and whether it was attached to the request) with the search scope and user. Use **Fit**, zoom, and **Expand** to inspect dense traces; narrow screens scroll within the timeline.

For a request from a satellite, compare **Origin device** and **Origin area** with **Action targets**. A request from the kitchen can target a living room player. Each recorded action shows its entity ID and result. **Already set** means no change was needed. **Outcome unknown** means the result was missing or unconfirmed. **None recorded** can also appear on older traces.

Expand routing/communication, agent executions, or the complete trace record for diagnostic payloads. In agent communication, **Conversation history** shows the live session turns passed to an agent. Cache tier, hit type, skipped-span details, and unknown metadata remain reachable. Missing state or memory context is shown neutrally; recorded errors remain explicit.

Cache metadata includes the numeric tier (0 = miss, 1 = routing hit, 3 = action replay), the hit type, and skipped-span information.

Trace previews and stored summaries are sanitized before persistence; secrets, tokens, and short verification codes are redacted.

### Logs

![Logs page showing remote log viewer](screenshots/07_logs.png)

The **Logs** page at `/dashboard/logs` shows the recent in-memory ring buffer of log entries. It is separate from the persistent file logs written to `LOG_DIR`/app.log.

- View log entries by level, logger, or message text.
- Change the root log level or any per-logger level at runtime without restarting the container.
- Search and paginate through the buffer.

**Note:** After a container restart only WARNING and higher entries come back (restored from `LOG_DIR`/warnings.jsonl, marked `restored`); lower levels are lost from the buffer. For full history, use `LOG_DIR`/app.log or your log-shipping stack.

## Configure

The **Configure** group is where you manage agents, runtime behavior, tools, and entity resolution.

### Agents

The **Agents** page at `/dashboard/agents` lists all built-in agents and their settings:

- Filter locally by agent ID or description; clear the filter to restore the full list.
- Enable or disable each agent, or use **Edit** and **Prompt** to inspect its configuration.
- Set the LLM **model**, **timeout**, **temperature**, **max tokens**, and **reasoning effort**.
- The **Model** dropdown lists the models the selected provider currently offers (use **Refresh list** to reload). If the list cannot be loaded, it shows built-in defaults instead. Choose **Custom model...** to type any model ID. A saved model that the provider no longer offers stays selected, marked "(not offered by provider)", with a warning to pick another model. Changing the provider clears the model selection.

Changes are saved in SQLite and take effect immediately without a restart. The orchestrator only routes to enabled agents.

### Custom Agents

![Custom Agents page for creating LLM agents](screenshots/09_custom_agents.png)

The **Custom Agents** page at `/dashboard/custom-agents` lets you create LLM-powered agents that are registered alongside the built-in ones. For each custom agent you can define:

- **Name** -- normalized to a lowercase slug; the runtime ID becomes `custom-{name}`.
- **System prompt** -- the agent's instructions.
- **Model** -- optional LLM model override: pick a provider and a model from the same dropdown as the Agents page, or leave the provider on **Default** to use the general agent's model.
- **MCP tools** -- tools from registered MCP servers that the agent can use, entered as a JSON array. On the **Agents** page, **Edit** assigns whole connected MCP servers to an agent.
- **Intent patterns** -- phrases that help the orchestrator decide when to route to this agent.

Each custom agent also has an **Enabled** switch in its edit form. The page has no entity visibility field; visibility rules are described under [Entity Index](#entity-index).

### Personality

![Personality page for setting the system prompt and rewrite pipeline](screenshots/10_personality.png)

The **Personality** page at `/dashboard/personality` configures the personality system prompt and the rewrite/mediation pipeline.

- Set a **personality prompt** to give the assistant a consistent tone.
- When the personality prompt is non-empty, final responses are run through the mediation pipeline. Action-cache hits are always rephrased by the rewrite agent, which applies the personality prompt when one is set.
- Tune the mediation temperature. The mediation model is the orchestrator agent's model unless `mediation.model` is set (not on the dashboard).
- Configure **Filler / Interim / Cancel Responses**: enable filler phrases, the delay before one is spoken, and speculative start.
- Optionally set **Mediation reasoning** (personality rephrasing and translated system lines) and **Merge reasoning** (combining several agent replies) independently of the orchestrator; the default **Inherit** keeps the orchestrator setting. See [Configuration](configuration.md#mediation-settings).

The personality prompt affects all final spoken responses.

### Entity Index

![Entity Index page showing index status and match preview](screenshots/11_entity_index.png)

The **Entity Index** page at `/dashboard/entity-index` shows how Home Assistant entities are indexed and matched:

- **Index status** -- the number of indexed entities, number of domains, last refresh time, last sync (duration, changes, countdown to the next sync) and the embedding provider, model and state.
- **Refresh** -- **Refresh from HA** triggers a manual refresh (`POST /api/admin/entity-index/refresh`).
- **Match preview** -- type a phrase, optionally pick an agent and domain, and see the entity the resolver picks, the ranked candidates, and the agent's visibility rules. Each candidate shows the name it is matched by; when it differs from Home Assistant's friendly name, the friendly name is shown underneath.
- **Domain Agent Mapping** and **Device Class Agent Mapping** -- choose which agents handle which entity domains and device classes.

Where the rest lives:

- **Aliases** -- the page does not edit aliases. Matching uses the optional user file `/data/entity_aliases.yaml`; an alias that equals the phrase is an exact match. Aliases set in Home Assistant (entity settings > Voice assistants > Aliases) are read from the entity registry and count like the friendly name when an agent builds its candidate list; aliases in `/data/entity_aliases.yaml` are used only when an agent resolves a free-form name.
- **Matching signal weights** -- Levenshtein, Jaro-Winkler, phonetic and alias weights are under **Settings > Entity Matching**.
- **Per-agent visibility rules** -- the dashboard shows each agent's rules as badges on the **Agents** page and in Match Preview but cannot edit them. Rules are read only through `GET` and replaced as a whole list only through `PUT /api/admin/entity-visibility/{agent_id}` (see the [API reference](api-reference.md)).

Use this page when commands match the wrong device or no device at all.

**Naming entities** -- give the entities you talk to their own name in Home Assistant (entity settings, *Name*). An entity with its own name (the one you set, or the one the integration gives it, as shown in the entity settings) is matched and spoken by that name, whatever its device is called: Home Assistant 2026.11 shows it as "device name + entity name", but HA-AgentHub drops the device name again. A device's main entity is called by the device name, so name the device well for those. If an entity's own name would equal the name of another entity of the same kind (two media players, two lights), it keeps Home Assistant's full name with the device name so the two stay distinguishable; give them distinct names. Names Home Assistant froze in the 2026.11 upgrade and names set with `customize` are used as they are.

### MCP Servers

![MCP Servers page for registering tool servers](screenshots/12_mcp_servers.png)

The **MCP Servers** page at `/dashboard/mcp-servers` registers external tool servers via the Model Context Protocol:

- **Transport** -- choose `stdio` for a local subprocess or `sse` for a remote HTTP/SSE server.
- **Command or URL** -- the subprocess command or server URL.
- **Environment variables** -- key-value pairs passed to the subprocess.
- **Timeout** -- connection timeout in seconds.

After a server is connected, assign it to an agent with **Edit** on the **Agents** page, or list its tools in a custom agent's **MCP tools**. Each server row has a **Tools** button that lists the discovered tools.

### Plugins

![Plugins page for enabling Python plugins](screenshots/13_plugins.png)

The **Plugins** page at `/dashboard/plugins` lists Python plugins found in `container/plugins/`:

- Enable or disable each plugin; each card shows its description, version, file, load time, and a Loaded, Error or Disabled badge.
- The page has no plugin settings editor. Plugin settings are read and written by the plugin itself (see [Plugin Development](plugin-development.md)). Plugin files are discovered at container start.

Plugins run in-process and can add routes, subscribe to events, dispatch work through the orchestrator, and read or write settings. One plugin failing does not affect others.

## Domain Data

The **Domain Data** group holds mappings and schedules used by the domain agents.

### Send Devices

![Send Devices page for mapping notification targets](screenshots/14_send_devices.png)

Use **Send Devices** at `/dashboard/send-devices` to give each phone or speaker a distinct display name and Home Assistant target. Choose **Smartphone** for a `notify.*` service or **Satellite** for TTS on a `media_player` entity. You can also link a phone to a person with **Linked Person**. Try “Send Anna's phone the shopping list.”

For native announcements, a compatible Assist satellite visible to the Send Agent needs no manual mapping, kiosk or extra plugin. AgentHub uses `assist_satellite.announce`.

- “Tell the kitchen that dinner is ready” addresses the kitchen.
- “Announce everywhere except the bedroom that dinner is ready” excludes the bedroom. Household broadcasts also skip the requesting satellite by default when AgentHub can identify it.

The language model interprets the destination and exclusions. AgentHub checks the selection against configured mappings and visible satellites. If the destination is ambiguous or invalid, nothing is sent. A successful action means Home Assistant accepted the request. It cannot confirm that someone heard it.

### Satellites

The **Satellites** page at `/dashboard/satellites` shows what AgentHub knows about each Home Assistant Assist satellite, for example an Echo Show running ESPHome firmware, and holds its settings. It refreshes every 30 seconds while the tab is visible; a setting you are editing is kept across refreshes. Each device that has an `assist_satellite` entity gets a card with:

- Its room, availability and capabilities: announcements, starting a conversation, and a separate assistant volume.
- The media players a voice request from this device considers local: players on the same device, Music Assistant players linked to one of them, and other players in the same room. Each shows its state and whether the media and music agents may see it.
- Expand **Multiroom** on a Music Assistant player to check grouping support, the group leader and members, the active queue ID, and the floor and labels of the player's Home Assistant area. The transfer status indicates whether the player could send or receive a queue. These read-only details refresh with the page. They cannot guarantee that two speakers will play in sync or a transfer will succeed.
- The ESPHome Assistant Volume control, if the device has one, and the requests from this device in the last 7 days with the time of the newest one.
- **AgentHub processing time** for the same 7 days. P50 shows a typical request. At least 95% of measured requests finished within the P95 time. A much higher P95 means some requests took longer than usual. Check the sample count when comparing devices. Requests without a recorded duration still count as requests. These times exclude speech recognition, speech synthesis and playback on the speaker.
- **Settings**, saved together with one button:
  - **Preferred music player**: when you ask this device for music without naming a player or room, the assistant prefers this player; naming a destination still wins, and the assistant decides from the full request. Choose **No preference** to remove it.
  - **Linked player**: a player that plays through this device's speaker, typically its Music Assistant player when it stays under **Music Assistant players without a device link**. The assistant then treats it and the device's own player as one playback, for music and volume. Choose **None** to remove it.
  - The page warns when the media or music agent is not allowed to see a chosen player, because the setting then has no effect for that agent.

Settings of devices that are no longer satellites in Home Assistant appear under **Profiles for removed devices**, where **Remove** deletes them.

Links come from the Home Assistant device and entity registries. A Music Assistant player counts as linked when Home Assistant places it on the satellite's device, when its player ID is the entity ID of a Home Assistant player, or when its player ID is a MAC address that exactly one ESPHome media player carries. The section **Music Assistant players without a device link** lists the other Music Assistant players with the reason, except players chosen as a satellite's **Linked player**. An unlinked player is not treated as a satellite's own player; voice requests can still reach it by name or room.

#### Compare Assist timings across devices

On **Satellites**, choose **Load pipelines**, select the Assist pipeline used by your speakers and choose **Load timings**. Repeat **Load timings** after another voice request. Automatic page refreshes leave this snapshot alone. The Home Assistant account used by AgentHub needs administrator access to read pipeline debug data.

The table checks up to ten recent runs of that pipeline across all devices. It shows completed, successful runs that can be matched to a visible satellite. Use the local start time and device name to compare with Home Assistant's debug view. A dash means the measurement is unavailable.

- **STT** includes listening, so longer commands can increase this time.
- **HA intent** includes Home Assistant overhead and the selected conversation agent. The separate seven-day AgentHub figures measure backend processing only.
- **TTS** covers the Home Assistant text-to-speech stage. Streaming audio may still be loading when it ends. The table cannot tell when the speaker became audible.

**After speech end** shows how long it took Home Assistant to report the transcript, release the stream and finish the TTS stage. All three times start when Home Assistant signals the end of speech. For example, a transcript at 200 ms and a stream release at 700 ms mean that another 500 ms elapsed between them. The stream can start with a filler phrase. Some pipelines omit the speech-end signal or skip streaming.

AgentHub reads the selected pipeline's debug events on demand. It discards the raw events after extracting timings and sends no transcripts or audio links to the dashboard.

### Native music view on an Echo Show

With [Echo Dot Assist and Music Assistant](https://github.com/Gamer92000/echo-dot-assist/blob/main/docs/wiki/Echo-Show-music.md), the Show receives track information over Sendspin. Play on the Show's Music Assistant player. A preferred speaker in another room plays there instead. If needed, use **Linked player** above to associate the Show with its Music Assistant player.

For automatic artwork on the built-in face, choose **Screen → Music on the screen while it plays → In place of the face** in the [Echo settings](https://github.com/Gamer92000/echo-dot-assist/blob/main/docs/wiki/Echo-Show.md#music-on-the-screen). Automatic opening is off by default. A voice request can briefly bring back the face. The Show controls the screen itself.

To check the setup, play the same track directly in Music Assistant and then by voice from another room. If the screen differs, compare the selected player with the Show's linked player.

### Identify the current music

Ask “What's playing?” for the title and artist, “Who sings this?” for the artist, or “What's the song called?” for the title. The assistant checks the player again each time. It can identify a paused track and tells you when information is missing.

Name the room to check a particular player, for example “What's playing in the kitchen?” Without a location, the assistant prefers active playback near the satellite. If it cannot tell which session you mean, it asks for the room.

### Move music to another room

With music playing in the kitchen, say “Move the music to the living room.” If several players are playing, name both rooms, for example “Move the music from the kitchen to the living room.” Both players must be visible to the music agent and belong to Music Assistant. Use an idle destination. The transfer replaces its queue, including any paused music, but leaves an actively playing destination alone.

Music Assistant moves the queue and starts playback on the destination. If the assistant cannot confirm the move, check both players before repeating the request.

### Play music in several rooms

While music plays in the kitchen, say “Play this in the living room too.” The kitchen stays in the group and keeps playing. If more than one queue is playing, name the source as well. Choose ungrouped speakers that are not already playing.

- To create a group before starting music, say “Group the kitchen and living room speakers.” The first named speaker leads unless you specify another leader.
- To remove a follower, say “Remove the living room from the kitchen group.”
- To dissolve the group, say “Play only in the kitchen” when the kitchen leads. The assistant removes each known follower separately. Check the group in Music Assistant if any change cannot be confirmed.

The music agent needs access to the speakers. They must support synchronized grouping with one another in Music Assistant. Two working individual players may use incompatible playback protocols.

### Select a floor or a named set of rooms

Assign each Music Assistant player to its Home Assistant area. Assign the areas to a floor, or give several areas the same label, such as “Living spaces”. Apply the label to the areas themselves. A label on a device alone does not group its room.

- “Play this on the ground floor too” adds rooms to current playback.
- “Play jazz in Living spaces” starts a new selection on the speakers in areas with that label.

For new playback across multiple rooms, start with idle, ungrouped speakers. The assistant checks the new group before starting music. If the music fails to start, the group can remain in place. If several speakers in a room could be meant, name the players explicitly.

### Timers

![Timers page for managing alarms and wake briefing](screenshots/15_timers.png)

The **Timers** page at `/dashboard/timers` lists pending AgentHub scheduler timers and alarms, plus Home Assistant `input_datetime` helpers as read-only rows, and refreshes every 5 seconds. Timers and alarms are created by voice or chat, not on this page. You can:

- Edit or cancel timers and alarms: timers by name and fire time, alarms also by wake briefing and recurrence (once, daily, weekly with interval and weekdays). Paused timers are not listed here; manage them by voice or chat.
- Review the **History** section: timers and alarms of the last 30 days that rang, were missed (container down, or Home Assistant unreachable for more than 5 minutes) or were cancelled. Older entries are removed automatically.

Times on this page and in missed-timer notices are shown in the Home Assistant time zone, not the container's (UTC). The edit dialog still uses the browser's time zone.
- Configure the **Wake Briefing** card to compose a spoken morning briefing for internal alarms. The briefing can include weather, news, calendar events, date/time, and selected sensor states.

Wake briefings apply only to AgentHub-managed internal alarms, not to HA native plain timers.

### Native satellite countdowns

On Home Assistant 2026.12 or later, a compatible Assist satellite can display and ring a plain countdown itself. AgentHub uses the satellite you speak to or one you explicitly name. It needs one available, visible [timer list](https://www.home-assistant.io/integrations/timer_list/) on that device. Without a suitable list, new countdowns use AgentHub's scheduler. Reminders, alarms, snoozes and scheduled actions always use the scheduler.

- For Echo Dot Assist, enable **Timers on screen** in the [Echo Show settings](https://github.com/Gamer92000/echo-dot-assist/blob/main/docs/wiki/Echo-Show.md#timers-on-screen). Native timers are managed on the device and in HA. The AgentHub Timers page shows no duplicate entry.
- Try “Set a tea timer for five minutes”, “Pause the tea timer”, “Resume it”, “Add a minute to the tea timer” and “How long is left?”. If a change cannot be confirmed, check the device's timers before repeating it.
- “Cancel the tea timer” cancels a countdown. “Silence the ringing timer” stops **all current timer rings on that Show**. To enable this, grant `timer-agent` access to that Show's **Timer ringing** sensor and **Stop ringing** button individually in its visibility settings.

To verify the setup, open **Satellites**, find the device and select **Native timers → Check timers**. The report shows its timer list, ringing sensor, stop button and the time left on active or paused native timers. Active timers count down in the browser. Paused timers keep their remaining time.

While the report lists timers and the tab is visible, the dashboard checks that device every 30 seconds, when a countdown reaches zero and when you return to the tab. The ringing sensor confirms whether the device is ringing. **Hide** closes the report and stops updates. If the list is empty or a check fails, use **Refresh timers** or **Check timers** to check again.

If a control says **Not visible**, check that device's [timer-agent visibility rules](configuration.md). A failed list read leaves the timer count unknown. This check never starts a countdown or silences a ring.

### Timer reminders on another satellite

To hear a reminder in another room when a native timer keeps ringing, open **Satellites** and find the device that rings. Under **Settings → Timer reminder on another satellite**, select a different satellite, set the delay (5–600 seconds, default 30) and save. Choose **Off** to disable reminders. This is the default.

- Give `timer-agent` access to both satellites and the source's **Timer ringing** sensor. The stop button is optional for reminders. Enable spoken notifications and choose a destination that supports announcements.
- The delay starts when AgentHub observes ringing. Stopping it early cancels the reminder. Multiple simultaneous rings on that device share one reminder. The original timer continues independently.
- A busy or unavailable destination is skipped. AgentHub never redirects or retries the announcement. Restarting AgentHub clears pending reminders. Scheduler alarms and reminders are unaffected.

### Timers in other rooms

- Ask “Which timers are running in the bedroom?” or “How long is left on the tea timer in the kitchen?” Use the room name from Home Assistant.
- Ask “Which timers are running in the whole house?” for active and paused native and AgentHub timers linked to visible satellites. The answer groups them by device and mentions any incomplete readings. Timers without a satellite are outside this list.
- Say “Pause the tea timer in the kitchen” or “Silence the timer ringing in the bedroom” to control one satellite. If several satellites share the room, name the specific satellite when asked. A household request cannot change multiple devices.

### Timer and alarm behavior by voice or chat

- **Unnamed references.** A timer set without a name ("a timer for 5 minutes") is labelled by its duration ("5 minutes timer") and can be addressed that way ("the 5-minute timer", "den Fünf-Minuten-Timer"). "Cancel the timer" or "add 5 minutes" acts on the only running timer; with several, the assistant asks which one and lists each with its time left. This applies to cancel, pause, resume, finish and extend. Without an explicit destination, a satellite checks only its own timers. With no device or destination, AgentHub searches scheduler timers in the current room first, then other rooms. Timer commands never change alarms.
- **Pause and resume.** Pausing keeps the remaining time; resuming continues from there. Paused scheduler timers stay paused across AgentHub restarts until resumed or cancelled.
- **Snooze.** Snoozing rings once after the snooze time (default 5 minutes). It never ends a recurring alarm series, and snoozing without a name never stops other running timers; snoozing a named scheduler countdown replaces that countdown. Snooze leaves native timers untouched.
- **Alarm dates.** "Wake me tomorrow at 7" or "Monday at 6:30" ring on that day in the Home Assistant timezone, including across daylight-saving changes. A weekly alarm, also every other week, first rings on its next listed weekday. A day without a time ("set an alarm for tomorrow") makes the assistant ask for the time. "Cancel my alarm for tomorrow" considers only that day's alarms, and asks when there are several.
- **After a restart.** Scheduler timers and alarms that came due while AgentHub was down do not ring late: they are reported once, together, as missed (within one minute of the due time they still ring). A missed recurring alarm keeps its series. Delayed device actions run if at most 5 minutes late and are otherwise dropped and logged.
- **Home Assistant unreachable.** A scheduler timer or alarm that comes due while Home Assistant cannot be reached (restart, update) is retried every 15 seconds and rings late, up to 5 minutes after its due time. After that it is marked missed and one missed notice is sent once Home Assistant is back. An error answer from Home Assistant or a timeout after the request was sent is not retried, so nothing rings twice.
- **Language.** Announcements are generated in the configured language; fixed fallback texts are translated through the rewrite agent, with English as the last resort.

**Optional: alarm times kept in Home Assistant.** AgentHub's scheduler needs no HA helpers. Only if you keep wake-up times in HA `input_datetime` helpers and want AgentHub to announce them, add the HA label `agenthub_alarm` (setting `alarm_monitor.label`) to those helpers in **Settings > Devices & services > Helpers**; they must also be visible to the timer agent. Helpers without the label (for example automation schedule helpers) never ring. With the default visibility rules nothing else is needed; if you restricted the `timer-agent` visibility rules, keep the `input_datetime` domain (or the helper itself) allowed, and `assist_satellite` for spoken announcements on satellites. If you do not use HA helper alarms, set `alarm_monitor.label` to empty to turn the alarm monitor off.

### Calendar

![Calendar page showing events and reminder settings](screenshots/16_calendar.png)

The **Calendar** page at `/dashboard/calendar` shows calendar events and configures proactive reminder injection. The orchestrator can include upcoming calendar reminders in its replies when `calendar.reminder_injection.enabled` is true. The page has tabs for **User Mappings** (add or delete calendar users), **Calendars** (**Sync from HA**, per-calendar settings), **Events** (load and delete events of a calendar and date range; events are created by voice or chat, not on this page), **Settings** (reminder injection) and **Reminder State** (**Clear All**).

Calendar behavior in conversation:

- **Reminders** -- per event and user, only the closest applicable offset fires, once (an event 10 minutes away gets the 15-minute reminder, not also the 1-hour and 1-day ones). All-day events only use offsets of one day or more. Events are tracked by summary plus start time, because Home Assistant does not return event ids for `calendar.get_events`.
- **Reading** -- without a named calendar, the calendar agent reads all of the user's visible default calendars (or all visible calendars when none are configured) and merges the events by start time.
- **Creating** -- events default to one hour; a day without a time creates an all-day event. When no calendar is named and several are available, the agent asks which one to use.
- **Changing or deleting** -- the agent finds the event by summary and day (or time), asks when several events match, and needs the Home Assistant WebSocket connection (it uses the `calendar/event/update` and `calendar/event/delete` commands and re-reads the calendar to confirm).

### Persons

![Persons page showing HA person-entity mapping](screenshots/17_persons.png)

The **Persons** page at `/dashboard/persons` lists the Home Assistant `person.*` entities (name, entity id, state, linked user id, device trackers, location) and the Open WebUI users mapped to them. Agents use these entities to resolve references to people ("tell John", "when Sarah gets home"). Questions about who is home are answered by the presence agent (see [Common Workflows](#common-workflows)).

When a request carries a Home Assistant user (Companion App, the Assist dialog in Home Assistant, a mapped Open WebUI user), the person linked to that user (the person's **User** setting in Home Assistant) names the requesting user: the general agent and the timer agent know the name ("who am I?", a personal greeting, a reminder label), a personality reply may address the user by name, and a sent message is titled "Message from <name>". This name wins over a recognized voice. A user without a linked person stays unnamed. The name is wording only and never changes what the user may see or control; an answer that names the user is never replayed from the cache to someone else: cached answers keep only the agent's own reply (never the personality reply), and commands handled by the general or timer agent (or another agent that knows the name) are not stored as cached answers, only their routing. A renamed or relinked person is picked up on the next request; otherwise the name list is refreshed every 5 minutes in the background.

The **Open WebUI Users** section lists users seen through the OpenAI-compatible API (name, email, shortened external id, last seen). Pick a person in **Mapped Person** to run that user's chats as the person's Home Assistant user; the change is saved immediately. Only persons linked to a Home Assistant user appear in the list; **Not mapped** clears the mapping. **Delete** forgets the user until their next request. The persons table shows the Open WebUI users mapped to each person. Setup: [Deployment -- Open WebUI](deployment.md#open-webui).

### Voice Profiles

The **Voice Profiles** page at `/dashboard/voice-profiles` recognizes who is speaking in an Assist voice turn and personalizes the reply for that person. It holds the speaker-identification settings, the profiles with their sample counts and per-sample quality, enrollment, the recent results and the recorded turns. The feature is off by default.

What a recognized speaker personalizes:

- **Name** -- the general agent and the timer agent know the speaker's name (for example for a personal greeting or a reminder label); with a personality configured, the reply may address the speaker by name. Device, security, lists, calendar and custom agents never see the name.
- **Sent messages** -- "send Anna a message: I am running late" is written from the speaker's perspective; a phone notification is titled "Message from <name>", a satellite announcement names the sender.
- **Memory and calendars** (profile linked to a Home Assistant user, see step 4) -- when the request itself carries no Home Assistant user (typical for satellites), the speaker's linked user selects their session memory and their calendar user mapping: their default calendars and reminders. Calendars follow the existing calendar user mapping of the Home Assistant person that belongs to that user (Calendar page). A request that already carries a Home Assistant user keeps using that user; if the speaker's profile is linked to a different user, the speaker is ignored for that turn (the name then comes from the request user's person, see [Persons](#persons)). Saying "this is <name>" still selects that person's calendars. Replayed cached answers are not personalized.

Setup:

1. **Integration options** -- in Home Assistant open **Settings > Devices & services > HA-AgentHub > Configure** and pick the speech-to-text entity to wrap in **Speaker identification STT entity** (for example Home Assistant Cloud or a Wyoming STT). This adds the **HA-AgentHub STT** entity. Requires the current bridge version from HACS.
2. **Assist pipeline** -- in **Settings > Voice assistants**, select **HA-AgentHub STT** as speech-to-text for each pipeline that should identify speakers. Transcription is still done by the wrapped entity; it keeps working when the container is down.
3. **Enable** -- turn on speaker identification on the Voice Profiles page (`voice.speaker_id.enabled`). The engine status should change to `ready`.
4. **Enroll** -- create a profile per person (optionally linked to a Home Assistant user id; link it to enable memory and calendar personalization) and start enrollment. The next accepted voice turns (default 10, within 10 minutes) become samples for that profile. When the count is reached, the worst new sample is replaced automatically if it does not fit the profile's other samples (below `voice.speaker_id.enroll_min_similarity`, once the profile has at least four samples; at most three per enrollment): the banner then shows e.g. "1 outlier replaced - keep speaking", so keep speaking until the banner disappears. Older samples are never removed this way. Each person enrolls alone: while an enrollment is armed, every voice turn on every satellite is taken as a sample candidate, so nobody else may talk to a satellite meanwhile. Say varied, natural sentences (different commands and lengths, normal speaking distance), each with at least `voice.speaker_id.min_enroll_duration_s` (default 1.5 s) of speech; silence before and after the command does not count and is cut off before the voice is compared, while short pauses inside the sentence are kept. Enroll on each satellite the person uses, since microphones differ. Enrollment can only be started while speaker identification is enabled (step 3); otherwise the **Enroll** button is disabled. Enrollment turns are not identified and not carried out: the satellite only answers "OK" (sample taken, also with a warning, or its result was not ready in time) or "Not saved" ("Nicht gespeichert" in German; the sample was rejected or could not be analysed), so you can say the sentences in quick succession. Nothing said to a satellite is executed, cached, remembered or traced while enrolling (typed chat is answered normally); voice commands work again once the enrollment is complete or cancelled. A turn only counts once speech-to-text returned a non-empty transcript; failed or empty recognitions are discarded. The satellite never reopens the microphone after an enrollment reply (a follow-up turn starts without wake word right after the reply and could record the assistant's voice as a sample); start each sentence with the wake word.
5. **Check the samples** -- **Samples** on a profile lists every stored sample with its speech and turn length, **Own fit** (similarity to the profile's other samples) and **Closest other** (the best score against another profile). A sample whose own fit is below `voice.speaker_id.enroll_min_similarity` or whose closest other profile scores at least as high is highlighted: it was probably recorded from someone else or from noise. **Profile overlap** above the list is the cosine similarity between this profile's centroid and each other profile's; a value at or above `voice.speaker_id.threshold` is highlighted and means the two profiles are easily confused. A sample marked **pre-VAD** was stored without silence trimming (enrolled before trimming existed, or while voice activity detection was unavailable); reset and re-enroll that profile. Delete it with its **Delete** button and enroll a few more samples. **Reset samples** deletes all samples of a profile.
6. **Calibrate** -- use the recent results to adjust `voice.speaker_id.threshold` and `voice.speaker_id.margin` on this page. Each row shows the status, the identified name (only for `identified`), the **Nearest candidate** of a turn that was not identified (a candidate, not an identification), the score and margin, **Speech** (detected speech / whole turn; "no VAD" when the voice-activity detector did not run) and **All scores** (every profile's score for that turn). Defaults: threshold 0.45, margin 0.15 (calibrated for the ERes2Net speaker model). Raise the margin if the wrong person is recognized or two people score close to each other; lower the threshold or add samples if a known person stays `unknown`. **Compute** is the time voice-activity detection, embedding and matching took; **Latency** runs from the end of the audio until the result was ready for the conversation ("-" when nothing was computed).

7. **Assign recorded turns (optional)** -- instead of (or in addition to) a live enrollment, turn on **Record voice turns** (`voice.speaker_id.keep_audio`, off by default). Every identified or unknown voice turn whose speech-to-text produced a transcript is then kept, and so is every stored enrollment sample (status `enrolled`, shown as **Sample of** its profile, so you can listen to what was enrolled) (the speech that was compared, without leading and trailing silence) and listed under **Recorded Turns** with its time, the transcript (linked to its trace), the identified speaker and score, and the speech length. While no profile exists yet, turns are recorded too (status `no_profiles`), so the first profile can be built entirely from recordings: create the profile, then assign its turns. Turns that speech-to-text discarded (for example a false wake on TV audio) are deleted again right away. A transcript shown in a tooltip as matched by time was taken from the nearest request of the same conversation because the speaker result arrived too late for the request. Play a turn, pick a profile and click **Assign** to store it as a sample of that profile; the identified speaker is preselected. The enrollment guard checks every assignment like a live sample: when it rejects the turn, the reason and scores are shown and **Assign anyway** stores it regardless; a turn that sounds like another profile is stored with a warning. An enrollment recording is already a sample and cannot be assigned again while that sample exists. Turns with less than `voice.speaker_id.min_enroll_duration_s` of speech cannot be assigned. Assigning works without an armed enrollment and does not affect one. Filter the list by **Unassigned**, **Unknown only**, **Recorded without profiles** or **Enrollment samples**; **Delete** removes one recording, **Delete all recordings** all of them (samples made from them stay). Recordings are deleted after `voice.speaker_id.audio_retention_days` (default 30). Deleting a sample makes its recorded turn (also an enrollment recording) assignable again.

Speaker model change: every sample belongs to the speaker model that computed it (**Model** in the status card), and only samples of the current model are compared; samples of an older model are listed as "old model". When an update changes the model, the container embeds the recording of every stored sample (enrollment recordings and assigned turns) again with the new model once at startup, as soon as the engine is ready (only while speaker identification is enabled), and stores the result as a new sample of the same profile, so recorded profiles keep working without re-enrolling. **Re-embed recordings** in the status card starts the same run by hand and shows its result: re-embedded, skipped (already on the current model, or changed during the run) and failed (recording missing or unreadable, or embedding failed). The button is disabled while the engine is not ready. The profile table counts current-model samples only, so a profile without recordings shows "not enrolled" after a model change. A sample deleted earlier is not re-created. Profiles whose samples have no recording (recording was off during enrollment, or the recordings expired after the retention period) must be reset and enrolled again.

Enrollment sample rejections (`rejected_too_short`, `rejected_inconsistent`; shown in the enrollment banner and the recent results once speech-to-text confirmed the turn; a rejected sample is not stored and does not count, so enrollment continues until the requested number of samples was accepted or it times out). While voice activity detection is still loading, enrollment turns are skipped (`unavailable`, reason `vad_not_ready`); if it is unavailable, the banner warns and samples are stored untrimmed and flagged pre-VAD.

- **too little speech** (`rejected_too_short`) -- the turn had less detected speech than `voice.speaker_id.min_enroll_duration_s`. Speak a longer sentence.
- **does not match this profile's earlier samples** (`rejected_inconsistent`) -- checked from the third sample on (once two samples were accepted): the similarity to the centroid of the profile's accepted samples is below `voice.speaker_id.enroll_min_similarity` (default 0.5). The second sample is never rejected for this reason, so one poor first sample does not block the enrollment. Check that the right person is speaking; if the earlier samples are the bad ones, delete them in the sample list.

Enrollment sample warning: a sample that does not lead the closest other enrolled profile by at least half of `voice.speaker_id.margin` (or scores higher against it), or, for a profile's first sample, would be identified as another profile, is not rejected: starting the enrollment declared who speaks, so the sample is stored and counts. The banner counts such samples ("with warning") and shows the last one as "sounds like <profile> <score>"; the recent results show the same next to `enrolled_sample`. Check that only the enrolled person spoke; when someone else did, delete the highlighted sample in the sample list (listen to it under **Recorded Turns** when recording is on).

Limits:

- Short commands ("lights off") often have less than `voice.speaker_id.min_duration_s` (default 1.0 s) of detected speech and report `too_short` instead of guessing; no speaker is attached then. Only speech counts: silence before and after the command is cut by voice-activity detection before the voice is compared (pauses inside the sentence stay in the compared audio but do not count as speech).
- A voice match is unverified context only. It never changes the Home Assistant user, entity visibility, or what a request is allowed to do; personalization selects whose memory, calendars, preferences and name shape the reply. Do not use it as a security check.
- Only 16 kHz, 16-bit mono PCM audio is analyzed; other pipeline formats skip identification.

Risk of linking a profile: a voice match is not proof of identity. A misidentified speaker (a similar voice) or a spoofed one (a recording played to the satellite) gets the linked person's session memory and calendar events and reminders, read out on a shared speaker. The link to a Home Assistant user is what enables memory and calendar personalization; leave a profile unlinked if that is unacceptable (name and sender personalization still work).

Privacy: voice embeddings and voice recordings are biometric data. Embeddings are stored only in the local AgentHub database; deleting a profile or resetting its samples removes the profile's samples. Audio is kept only while **Record voice turns** is on (opt-in): the recordings stay in the container's data directory, are never sent anywhere, and are deleted after the retention period, with **Delete** or **Delete all recordings**. Deleting a profile also deletes the recorded turns identified as or assigned to that person when **Also delete the recorded turns** stays checked in the confirmation (the default); unchecked, they stay until they expire. Recorded turns of that person that were never identified or assigned (for example `unknown` turns) are not linked to the profile and are not deleted with it. Recordings are part of the data directory, so a file-level backup of it includes them. Get the consent of every household member before enrolling them or recording their voice.

### Compare speaker identification across devices

Open **Satellites → Speaker identification → Compare devices** to see the last seven days of retained results. Use **Refresh comparison** after trying the same sentences on each device. The report uses existing traces. You can leave **Record voice turns** off.

- **Match rate** is the share of identified results among identified and unknown results. Compare the counts as well. A match can name the wrong person or arrive too late for personalization. Check the actual names in **Voice Profiles → Recent Results** as you test.
- **No decisions** means only short turns, timeouts or other outcomes such as unavailable profiles were recorded. **No results** means there are no usable speaker traces for that device. Enrollment and some cached replies produce no speaker result.
- If one microphone has many unknown results for the same person, add samples from that device to the existing profile. For many short turns, try longer sentences first. Repeat with another person and a guest to check for mistaken matches.

### Memory in the dashboard

Open **Domain Data > Memory** to review household facts. **Edit** changes a value while keeping the topic or preference and room. **Delete** asks for confirmation. Changes to household facts apply to everyone. If someone changes an entry while you are editing, cancel and refresh before retrying.

Personal facts and playback or lighting preferences load only when selected. To enable them, add a binding under the container service's `environment` in Compose and recreate the container. Replace `alex` with the exact dedicated dashboard login and the example ID with that person's Home Assistant user ID.

```yaml
environment:
  DASHBOARD_MEMORY_USERS: '{"alex":"0123456789abcdef0123456789abcdef"}'
```

Anyone using that dashboard login can read and change the linked personal entries. Leave shared logins unlinked. Removing a binding disables access after redeployment and keeps the stored entries. This page does not manage conversation history, calendars or reminders.

### Personal and household facts

Ask AgentHub to remember information that stays useful across conversations. Entries are personal by default. Explicitly say when you want to share a fact with the household.

- “Remember that my spare glasses are in my desk.” Then ask “Where are my spare glasses?”
- “Remember for the whole household that the spare batteries are in the kitchen drawer.” Another linked person can ask “Where are the spare batteries?”
- “Update the household entry for spare batteries. They are in the garage now.”
- “Which topics have we saved for the household?” or “Forget the household entry for spare batteries.”

Use a separate request for each fact. For dated visits, specify the calendar you want. For example, “Remember in the Family calendar that we have visitors next Saturday.” Shopping items, reminders and [lighting or music preferences](#personal-lighting-and-playback-defaults) go to their respective tools. They do not need a second entry here.

Access requires a recognized voice linked to a compatible Home Assistant account or a mapped Open WebUI account. Every eligible user on this installation can read, change and delete shared facts. Guests and unmapped dashboard chat sessions have no access. Each person has space for 32 personal facts and the household has 32 shared entries. New writes beyond that limit replace the oldest entry in that scope.

Keep secrets out of voice memory. A voice can be misidentified, replies can be overheard and normal request traces can contain the wording. Forgetting a fact removes the saved entry only.

### Personal lighting and playback defaults

Link your voice profile to your Home Assistant user and enable speaker identification on each Assist pipeline. Open WebUI can use the same preferences with a mapped user. Dashboard chat has no personal account mapping. An unknown speaker, a late match or a conflicting account gets the ordinary device defaults.

Use a separate request for each preference. The model interprets your wording.

- “My favorite radio station is SWR3.” Then try “Play radio.”
- “In the kitchen, I prefer Kitchen Sonos for music.” Use a visible player's name or alias.
- “Remember that cozy lighting in the living room means warm white at 30%.” Then try “Make the living room cozy.”
- “What preferences have you saved for me?” or “Forget my favorite radio station.”

A one-time command does not change your preferences. An explicit request takes priority, followed by a matching room preference, your general preference, satellite defaults and automatic selection. A player preference does not redirect an active session or change which device speaks.

Each account can keep one station, playlist, player, other music preference and lighting preset per room, plus general defaults. Saving the same category in the same room replaces it. The 33rd entry removes the oldest. Preferences survive restarts and are independent of session memory. Forgetting removes the selected default. Earlier traces and conversation records have their own retention rules.

Voice recognition can make mistakes. A person mistaken for you could hear or change these settings. Keep sensitive information out of preferences.

## Performance

### Cache

![Cache page for inspecting and clearing cache entries](screenshots/18_cache.png)

The **Cache** page at `/dashboard/cache` inspects the two-tier cache:

- **Routing cache** -- cache of intent-to-agent routing decisions; an exact match or, when enabled, a semantic match above the threshold.
- **Action cache** -- cache of full agent responses; exact match, with a semantic threshold in Settings.

From this page you can:

- Browse entries per tier with search and pagination. Routing entry details show the `entity_ids` used for visibility validation and invalidation.
- Flush the entire routing or action tier.
- Delete a single entry without clearing the whole tier.
- Export and import cache tiers as a JSON envelope.
- Run the action-cache validator and view its history. Each history row has a Details button showing the per-entry audit trail (verdict, LLM verdict, old/new response text) with pagination.

Clearing the cache is useful when behavior feels stale or an entity has changed and old responses are no longer correct. See [Troubleshooting](troubleshooting.md) for more cache debugging steps.

## System

### Settings

The **Settings** page at `/dashboard/settings` is a unified editor for advanced runtime settings stored in SQLite. Choose a category in the left navigation; on narrow screens the category navigation sits above the form. Provider credentials and test/save controls remain in their category. Categories include:

- **LLM** -- provider keys and the custom OpenAI-compatible endpoint. **Test** lists the provider's models (no tokens are used) and reports how many are available, or the error reason such as an invalid key or an unreachable endpoint. For a custom endpoint that cannot list models, enter a **Test model** to test with one tiny completion instead.
  Save changes to the custom connection or Ollama URL before testing. Changing the custom base URL removes the previous API key and headers. Enter any new credentials when saving. A keyless endpoint shows **URL saved**.
- **Embedding** -- local or external embedding provider, model and dimension.
- **Entity Matching** -- confidence threshold, top-N candidates, and the signal weights (Levenshtein, Jaro-Winkler, phonetic, alias).
- **Cache** -- enable/disable the cache, the routing and action tiers (semantic tier and thresholds, max entries), compound-utterance bypass, and the validator configuration. The validator model dropdown uses the same live provider model list, fallback defaults, **Custom model...** entry, and stale-model warning as the Agents page.
- **Communication** -- the Home Assistant URL and token, the container API key for the integration, streaming mode, WebSocket reconnect interval and stream buffer size.
- **Agents** -- A2A default timeout and max iterations.
- **Home Context** -- conversation context turns and the language: pin one (`en`, `de`, `fr`, ...) or leave `auto` for per-turn detection.
- **Orchestrator** -- organic follow-up (enable and probability) and mediation streaming.
- **Memory** -- session memory: enable, scope, wait mode and timeout, similarity threshold, and match, snippet and continuation limits.

A search box above the categories filters the settings. Settings that live elsewhere: filler phrases and mediation temperature and reasoning on **Personality**; the wake briefing on **Timers**. The timezone override and home name (`home.timezone`, `home.location_name`) and `mediation.model` have no dashboard field; see [Configuration](configuration.md).

Most settings take effect immediately; a few (such as embedding provider changes) may require an entity-index refresh.

## Common Workflows

These short procedures link the dashboard pages described above.

1. **Test a voice command before using it in HA**
   - Go to **Chat** (`/dashboard/chat`).
   - Type the command and send it.
   - Inspect the streamed response and check for errors or wrong entity matches.

2. **Check whether the system is healthy**
   - Open **System Health** (`/dashboard/system-health`).
   - Verify all subsystem cards are green.
   - If any card is yellow or red, open **Logs** (`/dashboard/logs`) for details.

3. **Inspect a slow or failed request**
   - Open **Request Traces** (`/dashboard/traces`).
   - Search the request text or conversation ID, or filter by agent, label, or date.
   - Open the request link, select a span in the timeline, and inspect its timing and diagnostic payloads.

4. **Add an alias for a device**
   - Add the alias in Home Assistant (entity settings > Voice assistants > Aliases). Aliases in `/data/entity_aliases.yaml` only help when an agent resolves a free-form name.
   - Click **Refresh from HA** on **Entity Index** (`/dashboard/entity-index`).
   - Use Match Preview to check the match and test the command in **Chat**.

5. **Tune entity matching when the wrong device is selected**
   - Use Match Preview on **Entity Index** (`/dashboard/entity-index`) to see the ranked candidates.
   - Adjust the signal weights under **Settings > Entity Matching** (`/dashboard/settings`).
   - Re-test the command in **Chat**.

6. **Create a custom agent**
   - Open **Custom Agents** (`/dashboard/custom-agents`).
   - Set name, system prompt, and model.
   - Add MCP tools and define intent patterns.
   - Save the agent; use its **Enabled** switch to turn it on or off.

7. **Register an MCP server and assign tools**
   - Add the server in **MCP Servers** (`/dashboard/mcp-servers`).
   - Wait for tool discovery to complete.
   - Assign the server to the desired agent(s) with **Edit** on the **Agents** page, or list its tools in a custom agent's **MCP tools**.

8. **Set or cancel a timer or alarm**
   - Ask by voice or chat to create a timer or alarm; use **Timers** (`/dashboard/timers`) to edit or cancel one.
   - For internal alarms, configure the **Wake Briefing** card to add a spoken briefing.

9. **Clear the cache when behavior seems stale**
   - Open **Cache** (`/dashboard/cache`).
   - Flush the routing or action tier, or delete a specific entry.
   - Test the command again to confirm the fresh response.

10. **Change runtime language or filler/mediation settings**
    - Language: open **Settings** (`/dashboard/settings`) and edit **Home Context**.
    - Filler and mediation temperature or reasoning: open **Personality** (`/dashboard/personality`). Mediation streaming is under **Settings > Orchestrator**.
    - Save and test in **Chat**.

11. **Create, change, or delete an automation by voice or chat**
    - Ask for the change (for example "create an automation that turns on the living room light at sunset").
    - The automation agent describes the change and asks "Shall I save this?" (or "Shall I delete it?"). Nothing is written yet.
    - Answer within 5 minutes in the same conversation: a clear yes saves it, a no discards it, and a different instruction replaces the proposal. A late answer is told that the proposal expired.
    - Every referenced entity must exist in the entity index and be visible to the automation agent, and only common device services are allowed; otherwise the agent names what it rejected. Device, area, floor, and label targets are not supported. The default visibility rules limit the automation agent to the `automation` domain, so add include rules for the domains your automations should control (for example `light`) with `PUT /api/admin/entity-visibility/automation-agent`; the dashboard cannot edit rules (see [Entity Index](#entity-index)).
    - Changes to an existing automation are applied as a patch to its current configuration; if the automation was edited in Home Assistant before you confirmed, nothing is saved.
    - Enabling, disabling, and triggering an automation still happen immediately.

12. **Work with to-do lists**
    - Name the list ("add milk to the shopping list"); without a name the only visible list is used, and with several lists the agent asks which one.
    - Items match exactly first, then by a unique partial match; if several items match ("milk" with "oat milk" and "almond milk"), the agent asks which one.

13. **Ask who is home**
    - Enable **presence-agent** on the **Agents** page (it is disabled by default because it reads personal location data).
    - Ask "who is home?", "how many people are home?", "is Laura home?" or "where is Patric?". The answer comes from the live state of the Home Assistant `person` entities: at home, not at home, or the name of the zone the person is in (for example Work). A named device tracker ("is my phone at home?") works too.
    - Counts include only people with a `person` entity; guests without one are not counted. Answers reflect the current state only, not who was home earlier today.
    - The agent never changes anything and never speaks coordinates. Its visibility rules decide which people it may report: a hidden person gets the same answer as an unknown name ("I could not find a person named ...").

## Use HA-AgentHub from Automations

The HA integration adds an AI Task entity, so automations and scripts can
call HA-AgentHub with `ai_task.generate_data` (Home Assistant 2025.8 or
later). The task runs through the normal routing: it can answer questions,
read states and also switch devices, exactly like a typed command. Results
are not spoken, not stored in conversation history or memory, and never
served from or added to the cache.

```yaml
action: ai_task.generate_data
data:
  task_name: Front door check
  entity_id: ai_task.ha_agenthub_ai_task  # check the AI Task entity id shown in Home Assistant
  instructions: Is there a package in front of the door? Describe it briefly.
  structure:
    package_present:
      description: True when a package is visible
      required: true
      selector:
        boolean:
    summary:
      description: One short sentence
      selector:
        text:
  attachments:
    - media_content_id: media-source://camera/camera.front_door
      media_content_type: image/jpeg
response_variable: door_check
```

- **Result** -- `door_check.data` holds an object with the `structure`
  fields (unknown values are `null`); without `structure` it is the answer
  text.
- **Attachments** -- up to 4 images (camera snapshots via
  `media-source://camera/<entity_id>`, or image files), at most 8 MB each.
  The `vision-agent` model describes them first, so it must support images;
  set it on the **Agents** page (see
  [Configuration](configuration.md#ai-task-helper-models)).
- **Structure** -- the `task-formatter` model fills the requested fields
  from the answer and never invents values; a result that does not fit the
  structure makes the action fail.
- **Timers** -- timers that the HA built-in assistant handles cannot be set
  from a task; the result says so.
- **Sensitive actions** -- unlocking, arming or disarming an alarm and
  opening a garage door, gate or door cover are refused (no question is
  asked); the result text says so. The delayed-alarm-arming exemption does
  not apply to AI tasks. See
  [Sensitive Actions Need Approval](#sensitive-actions-need-approval).

## Device Command Behavior

- **Relative requests** -- "a bit brighter", "two degrees warmer", and "turn it up" change the current value instead of guessing an absolute one.
- **Several devices** -- "turn off all lights in the kitchen" runs one action per matching light (at most 8 per turn; name a room when more lights match). If an agent ever plans more than 8 actions, only the first 8 run and the answer says how many were not executed.
- **Conditions** -- only lights support "do X if Y". Other agents say they cannot run the action conditionally and ask whether to do it now.
- **Unsupported features** -- when Home Assistant reports that a device lacks a capability (tilt, position, volume, dimming, color), the agent says so instead of sending the command. Blinds whose slats only accept a position (no separate open/close for the slats) open and close the slats by setting the slat position to 100 or 0.
- **Already in that state** -- a plain on/off/open/close request for a single device that is already in that state is answered without a service call; requests with values (brightness, color, position) and group entities always run.

### Camera on a TV or Screen

"Show the doorbell camera on the living room TV" (also "turn on the TV and show the doorbell camera") is handled by the media agent:

- The camera and the TV are resolved like any other device; an unknown camera name gets a question that lists the available cameras, and a name that matches several cameras gets a question that names them.
- The picture is sent with Home Assistant's `camera.play_stream` action (HLS). Home Assistant needs the `stream` integration, the camera must offer a stream, and the player integration must accept the HLS stream URL in `play_media`; not every media player that reports `PLAY_MEDIA` does. Checked on a real Android TV box: the Google Cast entity plays the stream as video, the Android TV Remote entity of the same box rejects it (`Invalid media type: application/vnd.apple.mpegurl`) and a Music Assistant wrapper plays only its audio. A device class of `tv` does not tell which entity can show video.
- **Google Cast is preferred.** When the TV you name is not a Google Cast entity but its device (same manufacturer, model and device name in Home Assistant) also has exactly one Google Cast entity the media agent may see, the picture is sent to that Cast entity. The answer still names your TV. This also applies to videos, images and HLS stream URLs played with "play ... on the TV", never to music or other audio. With several Cast entities for the same device, or none, the TV you named is used. Turn it off with `media.stream_prefer_cast` (see [Configuration](configuration.md#media-agent-settings)).
- When the TV is off or in standby it is turned on first; if it does not report being on within about 4 seconds, nothing is streamed and the answer says so. If the box's Cast entity is unavailable while the box sleeps, the TV entity you named wakes the box and the agent waits (within the same 4 seconds) for the Cast entity to come back.
- When a player answers `Invalid media type`, the answer says it does not accept the stream format and names the Cast player of the same device, or says that a Cast player would work if none was found.
- The agent refuses instead of trying when Home Assistant reports that the target is unavailable, is an audio-only speaker (device class `speaker`), or cannot play media (no `PLAY_MEDIA` feature), or that the camera offers no stream. When `camera.play_stream` itself fails, the answer names the usual causes.
- A camera stream is never replayed from the action cache.
- Cameras are visible to the media agent by default (visibility rule `domain_include camera` for `media-agent`). To keep cameras off screens, add a `domain_exclude camera` rule (or narrower entity rules) for the media agent with `PUT /api/admin/entity-visibility/media-agent`; the dashboard cannot edit rules (see [Entity Index](#entity-index)).

"Play `http://example.com/clip.mp4` on the kitchen display" plays a URL or a `media-source://` item with `media_player.play_media` after the same target checks (the speaker check applies to video and image content only).

## Sensitive Actions Need Approval

Some actions open the home to people, so HA-AgentHub never runs them on the
first request:

- `lock.unlock` and `lock.open`;
- every alarm panel disarm and arm service (home, away, night, vacation,
  custom bypass);
- `cover.open_cover`, `cover.set_cover_position` and `cover.toggle` on covers
  with the device class `garage`, `gate` or `door` (blinds, shutters and
  tilt services are not affected; a cover whose Home Assistant state has no
  device class, such as a cover group, is not affected either; when the
  device class cannot be read at all, the cover is treated as a garage door).

How it works per channel:

- **Voice (Assist), dashboard chat, REST/WebSocket API** -- the agent asks
  "Should I unlock Front Door?" (in your language; on a voice satellite the
  microphone reopens). Answer within 60 seconds in the same conversation:
  a clear yes runs exactly that action, a no cancels it, an unclear answer
  is asked once more, and a different request cancels it and is handled
  normally. Only the same channel and Home Assistant user that made the
  request can approve it; an answer from another channel or user cancels it
  without running anything. A late yes is told "That request expired, nothing was done."
  Several sensitive actions in one request are asked for in one question;
  the other actions of that request run right away.
- **Open WebUI (OpenAI-compatible API)** -- asks like the chat when Open
  WebUI sends the `X-OpenWebUI-Chat-Id` header; without it the action is
  refused.
- **AI Task, delayed actions, timers and other background work** -- never
  asked; the action is refused with a short explanation. A delayed sensitive
  action ("open the garage in 10 minutes") is refused when you schedule it
  unless the entity is allowlisted (unlocking and disarming cannot be
  delayed at all).
- **Delayed alarm arming** -- "arm the alarm in 10 minutes" (home, away,
  night, vacation, custom bypass) is scheduled and runs when the delay ends
  without a question and without an allowlist entry. Arming right away in a
  conversation still asks; arming from an AI task is still refused unless
  allowlisted.
- **Automations created by the automation agent** -- may close or stop a
  garage door, gate or door cover but never open, position or toggle it; a
  cover the entity index does not know and a templated or indirect cover
  target are refused the same way. Arming the alarm (home, away, night,
  vacation, custom bypass) stays allowed in such automations; disarming and
  unlocking are not available to them.

Entities listed in `approval.allowlist_entities` run without a question, also
from AI tasks and delayed actions (delayed alarm arming needs no entry); `approval.enabled = false` turns the
approval off entirely (see [Configuration](configuration.md#approval-settings)).
The approval is not tied to a voice profile: anyone who can talk to the
assistant can answer yes. Scenes, Home Assistant scripts or automations, and
external MCP tool servers that unlock or open something themselves are not
covered.

## Troubleshooting from the UI

Many common problems can be diagnosed without opening a terminal. The dashboard pages most useful for troubleshooting are:

| Problem | Dashboard page | What to look for |
|---------|----------------|------------------|
| Commands not working at all | **System Health** | HA Connection or Entity Index card status |
| Wrong entity matched | **Entity Index** | Match Preview candidates and visibility rules; weights under Settings > Entity Matching |
| Slow responses | **Analytics** | Per-agent latency percentiles, cache hit rate, per-agent load |
| A specific turn failed | **Request Traces** | Recorded errors, span timing, and inspector payloads |
| Strange runtime errors | **Logs** | Error-level entries and recent exceptions |
| Stale or incorrect responses | **Cache** | Cache hit rate, individual entries to delete |

For terminal-based commands and more detailed remediation steps, see [Troubleshooting](troubleshooting.md).

## Appendix: Screenshot Index

| Screenshot | Section | File |
|------------|---------|------|
| Login page | First Launch / Setup Wizard | `screenshots/01_login_page.png` |
| System Health | Operate -- System Health | `screenshots/04_system_health.png` |
| Analytics | Operate -- Analytics | `screenshots/05_analytics.png` |
| Logs | Operate -- Logs | `screenshots/07_logs.png` |
| Custom Agents | Configure -- Custom Agents | `screenshots/09_custom_agents.png` |
| Personality | Configure -- Personality | `screenshots/10_personality.png` |
| Entity Index | Configure -- Entity Index | `screenshots/11_entity_index.png` |
| MCP Servers | Configure -- MCP Servers | `screenshots/12_mcp_servers.png` |
| Plugins | Configure -- Plugins | `screenshots/13_plugins.png` |
| Send Devices | Domain Data -- Send Devices | `screenshots/14_send_devices.png` |
| Timers | Domain Data -- Timers | `screenshots/15_timers.png` |
| Calendar | Domain Data -- Calendar | `screenshots/16_calendar.png` |
| Persons | Domain Data -- Persons | `screenshots/17_persons.png` |
| Cache | Performance -- Cache | `screenshots/18_cache.png` |
