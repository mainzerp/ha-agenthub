"""Media player groups are runtime metadata on the entity index."""

from unittest.mock import Mock

import pytest

from app.entity.index import EntityIndex
from app.entity.ingest import parse_ha_states, state_to_entity_index_entry

PLAYER = "media_player.office"
LEADER = "media_player.studio_2"


@pytest.mark.parametrize(
    "members",
    [None, PLAYER, {}, [None, PLAYER], ["media_player.", PLAYER], [PLAYER, "light.kitchen"], ["media_player.bad id"]],
)
def test_malformed_group_does_not_change_the_leader(members):
    entry = state_to_entity_index_entry({"attributes": {"group_members": members}}, entity_id=PLAYER)
    assert entry.group_members == []


def test_other_domains_ignore_group_members():
    entry = state_to_entity_index_entry({"attributes": {"group_members": [LEADER, PLAYER]}}, entity_id="light.office")
    assert entry.group_members == []


@pytest.mark.asyncio
async def test_group_order_refreshes_and_clears_without_reembedding():
    store = Mock()
    index = EntityIndex(store)
    state = {"entity_id": PLAYER, "state": "playing", "attributes": {"group_members": [LEADER, PLAYER]}}
    initial = parse_ha_states([state])
    await index.populate_async(initial)
    assert initial[0].group_members == [LEADER, PLAYER]
    assert "group_members" not in initial[0].model_dump()
    assert LEADER not in initial[0].embedding_text
    stored = store.upsert.call_args.kwargs
    assert "group_members" not in stored["metadatas"][0]
    store.get.return_value = stored

    for members in ([PLAYER, LEADER], []):
        attrs = {"group_members": members} if members else {}
        event = state_to_entity_index_entry({"state": "playing", "attributes": attrs}, entity_id=PLAYER)
        assert index.batch_add([event]) == []
        current = await index.get_by_id_async(PLAYER)
        assert current is not None and current.group_members == members

    result = await index.sync_async(parse_ha_states([state]))
    assert result["unchanged"] == 1
    current = await index.get_by_id_async(PLAYER)
    assert current is not None and current.group_members == [LEADER, PLAYER]
    store.upsert.assert_called_once()
    store.update_metadata.assert_not_called()
