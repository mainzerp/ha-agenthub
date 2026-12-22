# Assist satellites

Scope for the seven [roadmap](roadmap.md) cards. IDs retain the original
priorities. These are proposed outcomes, including checks of existing features.
Keep the voice path usable with a plain Assist satellite. For Echo Shows use
native features without Kiosk Satellite, a resident browser or a required fork.

## 1. Satellite context and discovery

- P1 SAT-01 Discover Assist satellites from HA.
- P1 SAT-02 Derive capabilities from available entities and features.
- P1 SAT-03 Associate the HA device, area, display and players. Leave ambiguous associations unset.
- P1 SAT-04 Resolve room-relative commands such as “turn the lights on here”.
- P1 SAT-05 Resolve device-relative commands such as “turn yourself down”.
- P1 SAT-06 Separate identical concurrent requests from distinct devices.
- P1 SAT-07 Isolate each satellite's conversation and pending questions.
- P2 SAT-08 Support per-satellite settings.
- P2 SAT-09 Detect unavailable satellites.

## 2. Voice performance and reliability

- P2 VOI-01 Use whisper detection where available.
- P2 VOI-02 Lower reply volume when appropriate.
- P2 VOI-03 Apply room-specific night settings.
- P2 VOI-04 Set response length per satellite.
- P1 VOI-05 Keep responses short enough for the native display.
- P2 VOI-06 Allow visual-only success feedback on capable screens.
- P1 VOI-07 Distinguish voice, media, timer and call volume.
- P1 VOI-08 Preserve native follow-ups without a second wake word.
- P1 VOI-09 Prevent duplicate microphone activation.
- P1 VOI-10 Improve streaming TTS startup.
- P1 PERF-01 Measure latency per satellite.
- P1 PERF-02 Separate STT, AgentHub and TTS timings.
- P1 PERF-03 Measure time to audible reply where observable.
- P1 PERF-04 Cache satellite context locally.
- P1 PERF-05 Avoid redundant HA reads during a request.
- P1 PERF-06 Keep display delivery off the speech path.
- P1 PERF-07 Exercise concurrent requests from multiple satellites.
- P2 PERF-08 Inspect wake-word arbitration and answered_elsewhere events.
- P2 PERF-09 Analyse false wakes and cancelled requests.
- P1 PERF-10 Trace origin, room and selected target.
- P2 PERF-11 Log failed announcements and alternate delivery targets.
- P1 PERF-12 Measure and minimise additional device resource use.

## 3. Native timers and reminders

Feasibility check (2026-12-21). [HA timer lists](https://www.home-assistant.io/integrations/timer_list/)
let supported ESPHome satellites manage multiple countdowns from HA 2026.12.
[Echo Show](https://github.com/Gamer92000/echo-dot-assist/blob/main/docs/wiki/Echo-Show.md#timers-on-screen)
can show names, remaining time and paused state when **Timers on screen** is enabled.
[Stopping a ring](https://github.com/Gamer92000/echo-dot-assist/blob/main/docs/wiki/Timers.md#stopping-a-ringing-timer)
is a device operation. One stop ends all simultaneous rings on that Show.

The container implements TIM-01/03/04/05/08/10 for a single selected satellite.
TIM-06/07 add explicit room selection and household queries across visible satellites.
Check `python -m pytest -q tests/test_timer_cross_room.py tests/test_timer_destinations.py tests/test_timer_multi_read.py` from `container/`.
TIM-09 adds an [optional reminder on another satellite](../docs/user-guide.md#timer-reminders-on-another-satellite).
From `container/`, check `python -m pytest -q tests/test_timer_escalation.py tests/test_timer_escalation_lifecycle.py`.
TIM-02 depends on the device display setting and still needs hardware verification.
See [timer usage](../docs/user-guide.md#native-satellite-countdowns) and the
[HA creation response](https://www.home-assistant.io/actions/timer_list.create_timer/).
From `container/`, run `python -m pytest -q tests/test_native_timers.py tests/test_native_timer_target.py tests/test_timer_device_scope.py tests/unit/ha_client/test_native_timer_service.py`.
Check two Shows in one room with identical timer names and confirm that stopping
one Show's ring leaves the other's timers and music alone.

- P1 TIM-01 Support native HA Assist timers.
- P1 TIM-02 Show native countdowns on capable displays.
- P1 TIM-03 Support named and concurrent timers.
- P1 TIM-04 Pause, resume and extend timers.
- P1 TIM-05 Stop ringing timers on the intended device.
- P2 TIM-06 Query and control timers across rooms.
- P2 TIM-07 List active timers across devices.
- P1 TIM-08 Choose one owner per timer, HA or AgentHub Scheduler.
- P2 TIM-09 Escalate unanswered timers to configured satellites.
- P1 TIM-10 Prevent duplicate timers and notifications.

## 4. Announcements and intercom

- P1 COM-01 Deliver native announcements to visible Assist satellites.
- P1 COM-02 Select devices, rooms, combinations or all satellites with exclusions via the LLM.
- P1 COM-03 Verify broadcast source exclusion across devices and registry changes.
- P1 COM-04 Enforce quiet hours, do-not-disturb and microphone privacy.
- P2 COM-07 Ask a remote question and return the answer to the origin.
- P3 COM-09 Show delivery status and failures on the dashboard.
- P2 COM-11 Support authorised alternate delivery for unreachable devices.
- P1 COM-12 Resolve named groups and floors from Home Assistant metadata.

Deferred with native Drop In left to Echo Dot Assist: COM-05 discovery,
COM-06 call control, COM-08 playback resumption and COM-10 call permissions.

## 5. Music Assistant and multiroom

- P1 MUS-01 Associate ESPHome players with Music Assistant players.
- P1 MUS-02 Default playback to the requesting device.
- P1 MUS-03 Support Sendspin players.
- P2 MUS-04 Create and dissolve synchronised groups.
- P2 MUS-05 Transfer playback to another room.
- P2 MUS-06 Add a room to current playback.
- P2 MUS-07 Target floors or room groups.
- P1 MUS-08 Adjust music and voice volumes independently.
- P2 MUS-09 Report current title and artist.
- P2 MUS-10 Preserve the Show's native music view.

## 6. Native display integration

Check availability and contract of [upstream cards](https://github.com/Gamer92000/echo-dot-assist/pull/177)
before committing to an adapter. Keep action buttons bound to approved operations.

- P1 DSP-01 Carry structured display data from executed results.
- P1 DSP-02 Separate display content from spoken text.
- P1 DSP-03 Evaluate an optional hassmic_cards adapter.
- P1 DSP-04 Target only the requesting Show. Never broadcast on missing origin.
- P2 DSP-05 Weather with forecast.
- P2 DSP-06 Interactive device controls.
- P2 DSP-07 Sensor and room summaries.
- P2 DSP-08 Open doors and windows.
- P2 DSP-09 Calendar and daily agenda.
- P2 DSP-10 Shopping and task lists.
- P2 DSP-11 Periodically refreshed camera images.
- P2 DSP-12 Interactive confirmations and questions.
- P2 DSP-13 Notifications with action buttons.
- P2 DSP-14 Refresh displayed state when it changes.
- P2 DSP-15 Configure timeout and automatic dismissal.
- P2 DSP-16 Control brightness and supported screen settings.
- P1 DSP-17 Fall back to speech if display support is missing or fails.

## 7. Satellite dashboard and user memory

Coordinate personal context with the user and agent memory roadmap card.

- P1 DASH-01 List satellites.
- P1 DASH-02 Show availability and activity.
- P1 DASH-03 Inspect detected capabilities.
- P2 DASH-04 Configure individual profiles.
- P1 DASH-05 Assign media and audio targets.
- P2 DASH-06 Manage announcement groups.
- P2 DASH-07 Configure quiet hours and night profiles.
- P2 DASH-08 Configure display profiles.
- P2 DASH-09 Show active timers.
- P2 DASH-10 Test announcements and device features.
- P2 DASH-11 Manage Drop In permissions.
- P3 DASH-12 Show firmware and update availability.
- P1 MEM-01 Scope short-term history to the device.
- P2 MEM-02 Continue a conversation in another room with verified identity or explicit sharing.
- P2 MEM-03 Resume conversations by user.
- P2 MEM-04 Share explicitly designated household context.
- P1 MEM-05 Isolate private conversations by user.
- P2 MEM-06 Remember personal room and device preferences.
- P3 MEM-07 Evaluate speaker identification across devices.
- P1 MEM-08 Preserve recent actions for follow-ups within scope.

### Optional Echo capabilities to evaluate with device profiles

- P3 EXT-01 Sound events for automations.
- P3 EXT-02 Experimental Wi-Fi motion detection.
- P3 EXT-03 Ambient light sensors.
- P3 EXT-04 Physical button events.
- P3 EXT-05 Bluetooth connection state.
- P3 EXT-06 Phone functions.
- P3 EXT-07 Native diagnostics plugin only if existing telemetry is insufficient.
- P3 EXT-08 Assess on-device audio analysis for a specific unmet use case.
