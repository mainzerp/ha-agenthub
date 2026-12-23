"""Exercise memory permissions through the signed dashboard session and real SQLite stores."""

import secrets

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from itsdangerous import URLSafeTimedSerializer

from app.agents.base import wrap_untrusted_data
from app.api.routes import admin
from app.config import settings
from app.db.repositories.facts import FactRepository
from app.db.repositories.preferences import PreferenceRepository
from app.security import auth
from app.security.middleware import FetchMetadataCSRFMiddleware

BASE = "/api/admin/memory"
ALICE = "a" * 32
BOB = "b" * 32


@pytest.fixture
async def memory_client(db_repository, monkeypatch):
    monkeypatch.setattr(settings, "dashboard_memory_users", {"alice": ALICE, "bob": BOB})
    monkeypatch.setattr(auth, "_session_serializer", URLSafeTimedSerializer(secrets.token_bytes(32)))
    app = FastAPI()
    app.add_middleware(FetchMetadataCSRFMiddleware)
    app.include_router(admin.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client:
        client.cookies.set(auth.SESSION_COOKIE_NAME, auth.create_session_cookie({"username": "alice"}))
        yield client


async def test_requires_signed_session_and_same_origin_writes(memory_client):
    client = memory_client
    path = f"{BASE}/household"
    denied = await client.patch(f"{path}/1", json={"value": "changed"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert denied.status_code == 403
    client.cookies.clear()
    assert (await client.get(path)).status_code == 401
    assert (await client.delete(f"{path}/1")).status_code == 401
    client.cookies.set(auth.SESSION_COOKIE_NAME, "alice")
    assert (await client.get(f"{BASE}/personal")).status_code == 401


async def test_unmapped_login_can_only_manage_household(memory_client):
    client = memory_client
    client.cookies.set(auth.SESSION_COOKIE_NAME, auth.create_session_cookie({"username": "shared"}))
    await FactRepository.save(BOB, "Batteries", "drawer", household=True)
    path = f"{BASE}/household"
    response = await client.get(path)
    assert response.json()["personal_available"] is False
    (item,) = response.json()["items"]
    assert item["value"] == "drawer"
    assert (await client.patch(f"{path}/{item['id']}", json={"value": "shelf"})).status_code == 200
    (updated,) = await FactRepository.list_for(BOB, household=True)
    assert updated["value"] == "shelf"
    assert (await client.delete(f"{path}/{updated['id']}")).status_code == 200
    assert await FactRepository.list_for(BOB, household=True) == []
    for section in ("personal", "preferences"):
        url = f"{BASE}/{section}"
        assert (await client.get(url, headers={"X-Remote-User-Id": ALICE})).status_code == 403
        assert (await client.patch(f"{url}/1", json={"value": "changed"})).status_code == 403
        assert (await client.delete(f"{url}/1")).status_code == 403


@pytest.mark.parametrize("section", ["personal", "preferences"])
async def test_private_edits_derive_owner_from_session_and_reject_stale_ids(memory_client, section):
    client = memory_client
    path = f"{BASE}/{section}"
    for owner, value in ((ALICE, "Jazz"), (BOB, "Blues")):
        if section == "personal":
            await FactRepository.save(owner, "Genre", value, household=False)
        else:
            await PreferenceRepository.save(owner, "music", "kitchen", value)
    response = await client.get(path, params={"owner": BOB, "user_id": BOB}, headers={"X-Remote-User-Id": BOB})
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    assert response.json()["personal_available"] is True
    assert ALICE not in response.text and BOB not in response.text and "Blues" not in response.text
    (item,) = response.json()["items"]
    labels = {"topic": "Genre"} if section == "personal" else {"kind": "music", "room": "kitchen"}
    assert item == {"id": item["id"], **labels, "value": "Jazz"}
    url = f"{path}/{item['id']}"
    assert (await client.patch(url, json={"owner": BOB, "value": "new"})).status_code == 422
    client.cookies.set(auth.SESSION_COOKIE_NAME, auth.create_session_cookie({"username": "bob"}))
    assert (await client.patch(url, json={"value": "new"})).status_code == 409
    assert (await client.delete(url)).status_code == 409
    assert (await client.get(path)).json()["items"][0]["value"] == "Blues"
    client.cookies.set(auth.SESSION_COOKIE_NAME, auth.create_session_cookie({"username": "alice"}))
    assert (await client.patch(url, json={"value": "  Indie   rock  "})).status_code == 200
    assert (await client.patch(url, json={"value": "obsolete"})).status_code == 409
    assert (await client.delete(url)).status_code == 409
    (updated,) = (await client.get(path)).json()["items"]
    assert updated == {"id": updated["id"], **labels, "value": "Indie rock"}
    assert (await client.delete(f"{path}/{updated['id']}")).status_code == 200
    assert (await client.get(path)).json()["items"] == []


async def test_household_route_cannot_change_private_facts(memory_client):
    await FactRepository.save(ALICE, "Location", "home", household=False)
    (item,) = await FactRepository.list_for(ALICE, household=False)
    path = f"{BASE}/household/{item['id']}"
    assert (await memory_client.patch(path, json={"value": "work"})).status_code == 409
    assert (await memory_client.delete(path)).status_code == 409
    assert await FactRepository.list_for(ALICE, household=False) == [item]


@pytest.mark.parametrize(("section", "limit"), [("personal", 240), ("preferences", 160)])
async def test_value_restrictions_apply_before_storage(memory_client, section, limit):
    if section == "personal":
        await FactRepository.save(ALICE, "Genre", "Jazz", household=False)
    else:
        await PreferenceRepository.save(ALICE, "music", "", "Jazz")
    path = f"{BASE}/{section}"
    (item,) = (await memory_client.get(path)).json()["items"]
    url = f"{path}/{item['id']}"
    wrapped = " ".join(wrap_untrusted_data("text").split())
    for value in ("", "   ", "a\nb", "hidden\u200btext", wrapped, "a" * (limit + 1)):
        response = await memory_client.patch(url, json={"value": value})
        assert response.status_code == 422, value
    assert (await memory_client.get(path)).json()["items"] == [item]
    assert (await memory_client.patch(url, json={"value": "a" * limit})).status_code == 200
