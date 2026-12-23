"""On-demand speaker result comparisons for the Satellites dashboard."""

from jinja2 import Environment

from tests.test_satellite_timer_ui import _TEMPLATE, _run_dashboard_scenario


def test_speaker_results_use_safe_device_labels_and_explicit_refresh():
    template = _TEMPLATE.read_text(encoding="utf-8")
    Environment(autoescape=True).parse(template)
    section = template.split('id="speaker-results-heading"', 1)[1].split("</section>", 1)[0]
    assert '@click="loadSpeakerResults()"' in section
    assert 'x-text="runDevice(row.device_id)"' in section
    assert 'x-text="speakerRate(row.counts)"' in section
    assert "root_url(request, '/dashboard/voice-profiles')" in section
    assert "x-html" not in section and "x-init" not in section
    for status in ("identified", "unknown", "timeout", "too_short", "other"):
        assert f"row.counts.{status}" in section


def test_speaker_results_distinguish_missing_data_and_exclude_non_decisions():
    _run_dashboard_scenario("""
const assert = require('node:assert/strict');
const calls = [];
const report = {window_days:7, devices:[{device_id:'kitchen', counts:null}]};
const window = {dashboardApi: {json: async url => {
    calls.push(url);
    if (url === '/api/admin/satellites') return {satellites:[{device_id:'kitchen',name:'Show'}]};
    if (calls.length > 3) throw new Error('private database details');
    return report;
}}};
process.exitCode = 1;
(async () => {
    const page = satellitesPage();
    assert.equal(page.speakerRate(null), 'No results');
    assert.equal(page.speakerRate({identified:0, unknown:0, too_short:1}), 'No decisions');
    assert.equal(page.speakerRate({identified:0, unknown:1}), '0%');
    assert.equal(page.speakerRate({identified:2, unknown:1, too_short:4, timeout:2, other:3}), '67%');
    await page.load();
    assert.deepEqual(calls, ['/api/admin/satellites']);
    await Promise.all([page.loadSpeakerResults(), page.loadSpeakerResults()]);
    assert.deepEqual(calls, ['/api/admin/satellites', '/api/admin/satellites/speaker-results']);
    assert.equal(page.runDevice(report.devices[0].device_id), 'Show');
    await page.load();
    assert.equal(calls.length, 3);
    assert.equal(page.speakerReport, report);
    await page.loadSpeakerResults();
    assert.equal(page.speakerReport, null);
    assert.equal(page.loadingSpeakers, false);
    assert.ok(page.speakerError && !page.speakerError.includes('private'));
    process.exitCode = 0;
})().catch(err => { console.error(err); });
""")
