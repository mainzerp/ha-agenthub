"""Music floor and label metadata piggybacks on the HA area registry lookup."""

from unittest.mock import AsyncMock

import pytest
from jinja2 import Environment, StrictUndefined

from app.ha_client.rest import HARestClient


@pytest.mark.asyncio
async def test_area_registry_renders_names_and_music_metadata_in_one_request():
    client = HARestClient()
    names = {"studio": 'Studio "A"', "landing": "Landing"}
    floors = {names["studio"]: 'Floor "B" \\ East', names["landing"]: None}
    tags = {"studio": ["east", "deleted", "night"], "landing": []}
    labels = {"east": 'East "wing"', "night": "Night \\ Day"}
    env = Environment(undefined=StrictUndefined, autoescape=False)
    env.globals.update(areas=names.keys, area_name=names.get, floor_name=floors.get, labels=tags.get)
    env.filters["label_name"] = labels.get
    client.render_template = AsyncMock(side_effect=lambda template: env.from_string(template).render())

    assert client.cached_music_areas() is None
    assert await client.get_area_registry() == names
    assert client.cached_music_areas() == {
        "studio": (floors[names["studio"]], (labels["east"], labels["night"])),
        "landing": ("", ()),
    }
    assert await client.get_area_registry() == names
    client.render_template.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"labels": lambda _: ["label_without_filter"]}])
async def test_old_ha_area_registry_still_renders_without_optional_helpers(extra):
    client = HARestClient()
    env = Environment(undefined=StrictUndefined, autoescape=False)
    env.globals.update(areas=lambda: ["hall"], area_name=lambda _: "Hall", **extra)
    client.render_template = AsyncMock(side_effect=lambda template: env.from_string(template).render())

    assert await client.get_area_registry() == {"hall": "Hall"}
    assert client.cached_music_areas() == {"hall": ("", ())}


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidate", ["expiry", "registry_event"])
async def test_music_areas_expire_with_area_names_and_never_serve_a_failed_refresh(invalidate):
    client = HARestClient()
    client.render_template = AsyncMock(
        side_effect=['[{"id":"hall","name":"Hall","floor":"Main","labels":["West"]}]', None, "[]"]
    )
    assert await client.get_area_registry() == {"hall": "Hall"}
    assert client.cached_music_areas() == {"hall": ("Main", ("West",))}
    if invalidate == "expiry":
        _, value = client._registry_cache["area_registry"]
        client._registry_cache["area_registry"] = (0, value)
    else:
        client.clear_area_registry_cache()
    assert client.cached_music_areas() is None
    assert await client.get_area_registry() == {"hall": "Hall"}
    assert client.cached_music_areas() is None
    assert await client.get_area_registry() == {}
    assert client.cached_music_areas() == {}
