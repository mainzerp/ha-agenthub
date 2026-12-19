"""Runtime Assist satellite features in the entity index."""

from unittest.mock import Mock

import pytest

from app.entity.index import EntityIndex
from app.entity.ingest import parse_ha_states, state_to_entity_index_entry

SATELLITE = "assist_satellite.kitchen"


@pytest.mark.parametrize("value", [None, True, False, -1, "1", 1.0, [], {}])
def test_invalid_satellite_features_are_unknown(value: object) -> None:
    entry = state_to_entity_index_entry({"attributes": {"supported_features": value}}, entity_id=SATELLITE)
    assert entry.supported_features is None


@pytest.mark.asyncio
async def test_satellite_features_refresh_without_reembedding() -> None:
    store = Mock()
    index = EntityIndex(store)
    initial = parse_ha_states([{"entity_id": SATELLITE, "attributes": {"supported_features": 3}}])
    await index.populate_async(initial)
    assert initial[0].supported_features == 3
    assert "supported_features" not in initial[0].model_dump()
    stored = store.upsert.call_args.kwargs
    assert "supported_features" not in stored["metadatas"][0]
    store.get.return_value = stored

    event = state_to_entity_index_entry({"attributes": {"supported_features": 0}}, entity_id=SATELLITE)
    assert index.batch_add([event]) == []
    current = await index.get_by_id_async(SATELLITE)
    assert current is not None and current.supported_features == 0

    result = await index.sync_async(parse_ha_states([{"entity_id": SATELLITE}]))
    assert result["unchanged"] == 1 and not result["renamed"]
    current = await index.get_by_id_async(SATELLITE)
    assert current is not None and current.supported_features is None
    store.upsert.assert_called_once()
    store.update_metadata.assert_not_called()
