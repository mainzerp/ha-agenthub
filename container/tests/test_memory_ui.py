"""Exercise the memory editor state without a running dashboard."""

import shutil
import subprocess
from pathlib import Path

import pytest

_TEMPLATE = Path(__file__).resolve().parents[1] / "app/dashboard/templates/memory.html"


def test_memory_starts_shared_and_renders_values_as_text():
    template = _TEMPLATE.read_text(encoding="utf-8")
    assert "load('household')" in template
    assert '@pagehide.window="clear()"' in template
    assert 'x-text="item.value"' in template and "x-html" not in template
    assert "Confirm deletion" in template


def test_memory_editor_reloads_after_changes_and_discards_late_private_responses():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required to exercise the editor")
    script = _TEMPLATE.read_text(encoding="utf-8").split("<script>", 1)[1].split("</script>", 1)[0]
    checks = """
const assert = require('node:assert/strict');
const calls = [];
const item = {id: 3, topic: 'Key', value: 'Shelf'};
const data = {items: [item], personal_available: true};
global.window = {dashboardApi: {async json(url, options) {
    calls.push({url, options});
    return data;
}}};
(async () => {
    const page = memoryPage();
    await page.load('household');
    assert.equal(calls.length, 1);
    page.begin(item, true);
    page.cancel();
    await page.save(item);
    assert.equal(calls.length, 1);
    page.begin(item, false);
    page.draft = 'Drawer';
    await page.save(item);
    assert.equal(calls[1].url, '/api/admin/memory/household/3');
    assert.equal(calls[1].options.method, 'PATCH');
    assert.deepEqual(JSON.parse(calls[1].options.body), {value: 'Drawer'});
    assert.equal(calls[2].url, '/api/admin/memory/household');
    assert.equal(page.active, null);
    await page.load('personal');
    page.begin(item, true);
    await page.save(item);
    assert.equal(calls[4].url, '/api/admin/memory/personal/3');
    assert.equal(calls[4].options.method, 'DELETE');
    window.dashboardApi.json = async () => { throw {status: 409}; };
    page.begin(item, false);
    page.draft = 'Table';
    await page.save(item);
    assert.ok(page.error);
    assert.equal(page.draft, 'Table');
    assert.equal(page.items[0].value, 'Shelf');
    page.cancel();
    let resolve;
    window.dashboardApi.json = () => new Promise(done => { resolve = done; });
    const pending = page.load('preferences');
    page.clear();
    resolve(data);
    await pending;
    assert.deepEqual(page.items, []);
    assert.equal(page.section, 'household');
    assert.equal(page.draft, '');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run([node, "-"], input=script + checks, text=True, check=True, timeout=15)
