"""Per-device native timer diagnostics and reminder settings on the Satellites dashboard."""

import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment

_TEMPLATE = Path(__file__).resolve().parents[1] / "app/dashboard/templates/satellites.html"


def test_timer_panel_is_a_read_only_snapshot_on_each_card():
    template = _TEMPLATE.read_text(encoding="utf-8")
    Environment(autoescape=True).parse(template)
    card = template.split('x-for="sat in satellites"', 1)[1]
    panel = card.split('x-data="timerPanel()"', 1)[1].split("</section>", 1)[0]
    assert '@click="checkTimers(sat.device_id)"' in panel and "Refresh timers" in panel
    assert "Last checked " in panel and "timer-agent visibility" in panel
    assert "remainingSeconds(timer)" in panel
    assert 'x-text="row.id"' in panel and 'x-text="timer.name ||' in panel
    assert "x-html" not in panel and "x-init" not in panel
    assert "checkTimers(" not in template.split("async load()", 1)[1].split("timerPanel()", 1)[0]


def test_timer_reminders_are_configured_in_the_existing_profile_form():
    template = _TEMPLATE.read_text(encoding="utf-8")
    assert "'sat-timer-target-' + sat.device_id" in template
    assert "'sat-timer-delay-' + sat.device_id" in template
    assert 'min="5" max="600" step="1"' in template
    assert 'x-for="target in timerTargets(sat)"' in template
    assert "Timer ringing sensor" in template
    assert "orphanTimerLabel(o)" in template


def test_timer_reminder_edits_validate_targets_and_preserve_the_whole_profile():
    _run_dashboard_scenario("""
const assert = require('node:assert/strict');
const calls = [];
const window = {dashboardApi: {json: async (url, opts) => {
    calls.push({url, method: opts.method, body: JSON.parse(opts.body)});
    return {profile: calls.at(-1).body};
}}};
process.exitCode = 1;
const page = satellitesPage();
const target = (id, flags = {}) => ({device_id: id, name: id, assist_satellites:[{
    available: true, supports_announce: true, visible_to: {'timer-agent': true}, ...flags
}]});
const source = {...target('source'), profile: {preferred_player:'media_player.a', linked_player:'media_player.b'}};
const hall = target('hall');
const ambiguous = target('ambiguous');
ambiguous.assist_satellites.push(hall.assist_satellites[0]);
page.satellites = [source, hall, ambiguous, target('offline', {available:false}),
    target('hidden', {visible_to:{'timer-agent':false}}), target('unknown', {visible_to:{}}),
    target('unsupported', {supports_announce:false})];
(async () => {
    assert.deepEqual(page.timerTargets(source), [hall]);
    assert.equal(page.draftValue(source, 'timerTarget'), '');
    assert.equal(page.draftValue(source, 'timerDelay'), '30');
    assert.equal(page.isDirty(source), false);
    page.setDraft(source, 'timerTarget', 'hall');
    for (const delay of ['', '4', '5.1', '601', 'NaN']) {
        page.setDraft(source, 'timerDelay', delay);
        assert.equal(page.validTimerDelay(source), false);
        await page.saveProfile(source);
    }
    assert.equal(calls.length, 0);
    for (const delay of ['5','600']) {
        page.setDraft(source, 'timerDelay', delay);
        assert.equal(page.validTimerDelay(source), true);
    }
    page.pruneDrafts();
    assert.equal(page.draftValue(source, 'timerDelay'), '600');
    assert.equal(page.isDirty(hall), false);
    const expected = {target_device_id:'hall', delay_seconds:600};
    await page.saveProfile(source);
    assert.deepEqual(calls, [{url:'/api/admin/satellites/source/profile', method:'PUT', body:{
        preferred_player:'media_player.a', linked_player:'media_player.b', timer_escalation:expected
    }}]);
    assert.equal(page.isDirty(source), false);
    assert.equal(page.orphanTimerLabel(source), 'hall (600 s)');
    page.satellites = [source];
    assert.equal(page.missingTimerTarget(source), true);
    page.setDraft(source, 'linked_player', '');
    await page.saveProfile(source);
    assert.deepEqual(calls.at(-1).body.timer_escalation, expected);
    page.setDraft(source, 'timerDelay', '');
    page.setDraft(source, 'timerTarget', '');
    assert.equal(page.validTimerDelay(source), true);
    await page.saveProfile(source);
    assert.equal(calls.at(-1).body.timer_escalation, null);
    assert.equal(page.isDirty(source), false);
    assert.equal(page.orphanTimerLabel(source), 'Off');
    process.exitCode = 0;
})().catch(err => { console.error(err); });
""")


def _run_dashboard_scenario(scenario: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    script = _TEMPLATE.read_text(encoding="utf-8").split("<script>", 1)[1].split("</script>", 1)[0]
    result = subprocess.run([node, "-"], input=script + scenario, capture_output=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr


_TIMER_PANEL = """
const assert = require('node:assert/strict');
const calls = [];
const jobs = new Map();
const listeners = new Set();
let now = 100000, next = 0;
Date.now = () => now;
const setTimeout = (run, delay) => {
    jobs.set(++next, {run, due: now + delay});
    return next;
};
const clearTimeout = id => jobs.delete(id);
// Emulate a delayed browser tick rather than replaying every missed second.
function advance(seconds) {
    now += seconds * 1000;
    for (const [id, job] of [...jobs]) {
        if (job.due <= now && jobs.delete(id)) job.run();
    }
}
const document = {
    hidden: false,
    addEventListener(event, fn) { assert.equal(event, 'visibilitychange'); listeners.add(fn); },
    removeEventListener(event, fn) { assert.equal(event, 'visibilitychange'); listeners.delete(fn); },
};
function hideTab(hidden) {
    document.hidden = hidden;
    for (const fn of [...listeners]) fn();
}
const window = {document, setTimeout, clearTimeout, dashboardApi: {
    json: url => new Promise((resolve, reject) => calls.push({url, resolve, reject}))
}};
const flush = () => new Promise(resolve => setImmediate(resolve));
// An unresolved Promise alone does not keep Node alive. Require the final assertion to run.
process.exitCode = 1;
const page = satellitesPage();
const first = page.timerPanel(), second = page.timerPanel();
const active = {status: 'active', name: 'Tea', remaining: 90, created_duration: 120};
const paused = {status: 'paused', name: null, remaining: 13, created_duration: 60};
const data = {
    device_id: 'a/b', satellite: {status: 'ready'}, timer_list: {entity_id: 'timer_list.tea', status: 'ready'},
    ringing_sensor: {status: 'not_visible'}, stop_button: {status: 'missing'},
    timers: [active, paused]
};
"""


def _run_timer_scenario(scenario: str):
    _run_dashboard_scenario(
        _TIMER_PANEL
        + "\n(async () => {\n"
        + scenario
        + "\nprocess.exitCode = 0;\n})().catch(err => console.error(err));"
    )


def test_timer_snapshots_are_isolated_and_handle_stale_replies():
    _run_timer_scenario("""
    assert.equal(calls.length, 0);
    const old = first.checkTimers('a/b');
    await first.checkTimers('a/b');
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, '/api/admin/satellites/timers?device_id=a%2Fb');
    first.hideTimers();
    const current = first.checkTimers('a/b');
    const other = second.checkTimers('other');
    calls[0].resolve({...data, timers: []});
    calls[2].reject({status: 404});
    await Promise.all([old, other]);
    assert.equal(first.snapshot, null);
    assert.equal(first.checking, true);
    assert.match(second.timerError, /timer-agent/);
    calls[1].resolve(data);
    await current;
    assert.equal(first.timerSummary(), '1 active · 1 paused');
    assert.equal(first.timerClock(3665), '1:01:05');
    assert.equal(first.timerClock(19), '00:19');
    assert.ok(first.checkedAt);
    assert.equal(first.controls[1].id, 'timer_list.tea');
    assert.equal(first.controls[2].hidden, true);
    for (const [timers, expected] of [[[], /No active/], [null, /Could not read/]]) {
        const refresh = first.checkTimers('a/b');
        calls.at(-1).resolve({...data, timers});
        await refresh;
        assert.match(first.timerSummary(), expected);
    }
    const mismatched = first.checkTimers('a/b');
    calls.at(-1).resolve({...data, device_id: 'other'});
    await mismatched;
    assert.equal(first.snapshot, null);
    assert.ok(first.timerError);
    const failed = first.checkTimers('a/b');
    calls.at(-1).reject({status: 503, detail: 'Internal details'});
    await failed;
    assert.match(first.timerError, /Home Assistant connection/);
    assert.doesNotMatch(first.timerError, /Internal details/);
    const detached = second.checkTimers('other');
    second.destroy();
    calls.at(-1).resolve({...data, device_id: 'other'});
    await detached;
    assert.equal(second.snapshot, null);
    assert.equal(jobs.size + listeners.size, 0);
""")


def test_timer_countdown_uses_elapsed_time_and_syncs_without_overlap():
    _run_timer_scenario("""
    const opened = first.checkTimers(data.device_id);
    calls[0].resolve(data);
    await opened;
    advance(7);
    assert.equal(first.remainingSeconds(active), 83);
    assert.equal(first.remainingSeconds(paused), 13);
    advance(22);
    assert.equal(calls.length, 1);
    advance(1);
    assert.equal(calls.length, 2);
    assert.equal(calls[1].url, calls[0].url);
    assert.equal(first.snapshot, data);
    advance(31);
    assert.equal(first.remainingSeconds(active), 29);
    assert.equal(calls.length, 2);
    calls[1].resolve({...data, timers: [paused]});
    await flush();
    advance(30);
    assert.equal(calls.length, 3);
    assert.equal(first.remainingSeconds(paused), 13);
    calls[2].reject({status: 503});
    await flush();
    assert.ok(first.timerError);
    assert.equal(first.snapshot, null);
    assert.equal(jobs.size + listeners.size, 0);
""")


def test_local_expiry_syncs_once_and_empty_list_stops_polling():
    _run_timer_scenario("""
    const short = {...active, remaining: 2};
    const opened = first.checkTimers(data.device_id);
    calls[0].resolve({...data, timers: [short]});
    await opened;
    advance(1);
    assert.equal(first.remainingSeconds(short), 1);
    assert.equal(calls.length, 1);
    advance(3);
    assert.equal(first.remainingSeconds(short), 0);
    assert.equal(calls.length, 2);
    calls[1].resolve({...data, timers: [{...short, remaining: 0}]});
    await flush();
    advance(1);
    assert.equal(calls.length, 2);
    advance(29);
    assert.equal(calls.length, 3);
    calls[2].resolve({...data, timers: []});
    await flush();
    assert.equal(jobs.size + listeners.size, 0);
    advance(60);
    assert.equal(calls.length, 3);
""")


@pytest.mark.parametrize("close", ["hideTimers", "destroy"])
def test_hidden_tab_pauses_polling_and_closed_panel_ignores_late_refresh(close):
    _run_timer_scenario(
        """
    const opened = first.checkTimers(data.device_id);
    calls[0].resolve(data);
    await opened;
    hideTab(true);
    advance(100);
    assert.equal(calls.length, 1);
    hideTab(false);
    assert.equal(calls.length, 2);
    first.CLOSE();
    calls[1].resolve({...data, timers: [paused]});
    await flush();
    assert.equal(jobs.size + listeners.size, 0);
    hideTab(true);
    hideTab(false);
    advance(60);
    assert.equal(calls.length, 2);
""".replace("CLOSE", close)
    )
