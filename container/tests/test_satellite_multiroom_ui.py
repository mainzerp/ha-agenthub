"""Read-only Multiroom diagnostics on satellite cards."""

import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment

_TEMPLATE = Path(__file__).resolve().parents[1] / "app/dashboard/templates/satellites.html"


def test_multiroom_details_stay_with_each_player_and_use_text_only():
    template = _TEMPLATE.read_text(encoding="utf-8")
    Environment(autoescape=True).parse(template)
    card = template.split('x-for="sat in satellites"', 1)[1]
    players = card.split('x-for="player in (sat.players || []).filter(p => p.multiroom)"', 1)[1]
    panel = players.split("</details>", 1)[0]
    assert ':key="player.entity_id"' in panel
    assert "<details" in panel and "<summary" in panel and "Multiroom" in panel
    assert 'x-text="player.name || player.entity_id"' in panel
    assert 'x-for="row in multiroomRows(player.multiroom)"' in panel
    assert 'x-text="row[1]"' in panel
    assert "x-html" not in panel and "@click" not in panel and "x-init" not in panel


def test_multiroom_rows_follow_the_latest_snapshot_and_preserve_unknowns():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    script = _TEMPLATE.read_text(encoding="utf-8").split("<script>", 1)[1].split("</script>", 1)[0]
    scenario = """
const assert = require('node:assert/strict');
const page = satellitesPage();
const rows = info => Object.fromEntries(page.multiroomRows(info));
const info = {
    grouping_supported: true, role: 'member', leader: 'Kitchen', members: ['Kitchen', 'Hall'],
    active_queue: 'queue-id', transfer: 'grouped', floor: 'Downstairs', labels: ['East', '<b>Living</b>']
};
assert.deepEqual(rows(info), {
    'Grouping': 'Supported', 'Group role': 'Member', 'Leader': 'Kitchen', 'Members': 'Kitchen, Hall',
    'Active queue': 'queue-id', 'Queue transfer': 'Already grouped', 'Floor': 'Downstairs',
    'HA area labels': 'East, <b>Living</b>'
});
const solo = rows({role: 'solo', grouping_supported: false, labels: [], transfer: 'destination'});
assert.equal(solo['Grouping'], 'Unsupported');
assert.equal(solo['Group role'], 'Ungrouped');
assert.equal(solo['Queue transfer'], 'Potential destination');
assert.equal(solo['HA area labels'], 'None');
assert.ok(!('Members' in solo) && !('Leader' in solo));
assert.equal(rows({transfer: 'source'})['Queue transfer'], 'Potential source');
assert.equal(rows({transfer: 'hidden'})['Queue transfer'], 'Hidden from music agent');
const missing = rows({grouping_supported: null, members: null, transfer: 'unknown', labels: null});
for (const key of ['Grouping', 'Group role', 'Leader', 'Members', 'Queue transfer', 'HA area labels']) {
    assert.equal(missing[key], 'Unknown');
}
assert.equal(missing['Active queue'], 'Not reported');
assert.equal(missing['Floor'], 'Not reported');
"""
    result = subprocess.run([node, "-"], input=script + scenario, capture_output=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr
