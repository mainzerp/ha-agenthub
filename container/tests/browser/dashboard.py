"""Explicit Chromium suite. Route the browser to the test ASGI app without a network listener."""

from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import httpx
import pytest
from playwright.async_api import Page, Route, async_playwright, expect
from tests.conftest import build_integration_test_app

_ORIGIN = "http://testserver"


@pytest.fixture
async def page(db_repository, monkeypatch):
    app = build_integration_test_app(override_admin_session=True, override_api_key=True)
    monkeypatch.setattr("app.db.repository.SetupStateRepository.is_complete", AsyncMock(return_value=True))
    errors = []

    async with (
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=_ORIGIN) as client,
        async_playwright() as pw,
    ):
        browser = await pw.chromium.launch()
        tab = await browser.new_page(base_url=_ORIGIN, reduced_motion="reduce", service_workers="block")
        tab.on("pageerror", lambda exc: errors.append(str(exc)))

        async def dispatch(route: Route):
            request = route.request
            url = urlsplit(request.url)
            if request.method != "GET" or url.netloc != "testserver":
                errors.append(f"Unexpected request: {request.method} {url.path}")
                await route.abort()
                return
            response = await client.get(request.url)
            if response.status_code != 200:
                errors.append(f"{response.status_code} {url.path}")
            await route.fulfill(
                status=response.status_code, content_type=response.headers.get("content-type"), body=response.content
            )

        await tab.route("**/*", dispatch)
        try:
            yield tab
        finally:
            await browser.close()
        assert not errors


async def test_settings_search_deep_links_and_back_navigation(page: Page):
    await page.goto("/dashboard/settings#cache")
    sections = page.locator("section[data-category]:visible")
    search = page.get_by_role("textbox", name="Search settings")
    rail = page.get_by_role("navigation", name="Settings categories")
    await expect(sections).to_have_attribute("data-category", "cache")
    await expect(rail.get_by_role("link", name="Cache")).to_have_attribute("href", "#cache")
    await search.fill("threshold")
    await expect(page.locator('[data-category="entity_matching"]')).to_be_visible()
    await search.fill("nonexistent-setting-xyz")
    await expect(page.get_by_text("No matching settings.")).to_be_visible()
    await expect(sections).to_have_count(0)
    await search.clear()
    await expect(sections).to_have_count(1)
    await expect(sections).to_have_attribute("data-category", "cache")
    await rail.get_by_role("link", name="Agents").click()
    await expect(sections).to_have_attribute("data-category", "agents")
    await page.go_back()
    await expect(sections).to_have_attribute("data-category", "cache")


async def test_keyless_provider_requires_saving_a_changed_endpoint(page: Page):
    url = "https://provider.invalid/v1"
    providers = {"custom_openai": {"name": "Local", "url": url, "configured": False}}
    await page.route("**/api/admin/llm-providers", lambda route: route.fulfill(json={"providers": providers}))
    await page.goto("/dashboard/settings")
    endpoint = page.get_by_placeholder("https://api.example.com/v1")
    test = page.locator(".custom-provider-card").get_by_role("button", name="Test")
    await expect(endpoint).to_have_value(url)
    await expect(test).to_be_enabled()
    await endpoint.fill("https://other.invalid/v1")
    await expect(test).to_be_disabled()
    await expect(page.get_by_text("Changing the URL removes", exact=False)).to_be_visible()
    await endpoint.fill(url)
    await expect(test).to_be_enabled()


async def test_mobile_navigation_and_memory_controls_fit_the_viewport(page: Page):
    await page.set_viewport_size({"width": 320, "height": 700})
    await page.goto("/dashboard/settings#voice")
    active = page.get_by_role("navigation", name="Settings categories").get_by_role("link", name="Voice")
    await expect(active).to_have_attribute("aria-current", "page")
    await expect(active).to_be_in_viewport(ratio=1)
    toggle = page.get_by_role("button", name="Toggle sidebar")
    await toggle.click()
    await expect(page.locator(".main-content")).to_have_js_property("inert", True)
    await page.keyboard.press("Tab")
    await page.keyboard.press("Escape")
    await expect(toggle).to_be_focused()
    await expect(page.locator(".main-content")).to_have_js_property("inert", False)

    await page.route(
        "**/api/admin/memory/*", lambda route: route.fulfill(json={"items": [], "personal_available": True})
    )
    await page.goto("/dashboard/memory")
    group = page.get_by_role("group", name="Memory section")
    await expect(group.get_by_role("button")).to_have_count(3)
    for button in await group.get_by_role("button").all():
        await expect(button).to_be_in_viewport(ratio=1)
    await group.get_by_role("button", name="Preferences").click()
    await expect(page.get_by_role("heading", name="Preferences")).to_be_visible()


async def test_palette_focus_confirmation_and_cache_failure(page: Page):
    requests = []

    async def flush(route: Route):
        requests.append((route.request.method, route.request.post_data_json))
        await route.fulfill(json={"status": "error", "detail": "Cache operation failed"})

    await page.route("**/api/admin/cache/flush", flush)
    await page.goto("/dashboard/settings")
    trigger = page.get_by_role("textbox", name="Search settings")
    await trigger.focus()
    dialog = page.get_by_role("dialog", name="Command palette")
    await page.keyboard.press("Control+k")
    await expect(page.locator("dialog:modal")).to_be_visible()
    await page.keyboard.press("Shift+Tab")
    await expect(trigger).not_to_be_focused()
    await page.keyboard.press("Escape")
    await expect(trigger).to_be_focused()
    await page.keyboard.press("Control+k")
    await dialog.get_by_role("combobox").fill("Flush routing cache")
    option = dialog.get_by_role("option", name="Flush routing cache")
    page.once("dialog", lambda prompt: prompt.dismiss())
    await option.click()
    await expect(dialog).to_be_visible()
    assert requests == []
    page.once("dialog", lambda prompt: prompt.accept())
    await option.click()
    await expect(page.locator(".toast-error")).to_have_text("Cache operation failed")
    await expect(page.locator(".toast-success")).to_have_count(0)
    assert requests == [("POST", {"tier": "routing"})]


async def test_cache_page_distinguishes_failed_and_successful_flushes(page: Page):
    async def flush(route: Route):
        tier = route.request.post_data_json["tier"]
        if tier == "routing":
            await route.fulfill(json={"status": "error", "detail": "Cache unavailable"})
        else:
            await route.fulfill(json={"status": "ok", "flushed": tier})

    await page.route("**/api/admin/cache/flush", flush)
    page.on("dialog", lambda prompt: prompt.accept())
    await page.goto("/dashboard/cache")
    await page.get_by_role("button", name="Flush Routing").click()
    await expect(page.locator(".toast-error")).to_have_text("Cache unavailable")
    await expect(page.locator(".toast-success")).to_have_count(0)
    await page.get_by_role("button", name="Flush Action", exact=True).click()
    await expect(page.locator(".toast-success")).to_have_text("Flushed: action")


async def test_calendar_initializes_once(page: Page):
    requests = []
    page.on("request", lambda request: requests.append(urlsplit(request.url).path))
    async with page.expect_response("**/api/admin/persons"):
        await page.goto("/dashboard/calendar")
    assert requests.count("/api/admin/calendar/users") == 1
    assert requests.count("/api/admin/calendar/calendars") == 1
