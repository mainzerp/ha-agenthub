"""Device isolation in the store shared by approvals and automation confirmations."""

from unittest.mock import patch

from app.agents.conversation_scope import conversation_device
from app.agents.pending_store import PendingStore


def test_pending_decisions_cannot_be_read_replaced_or_consumed_from_another_device():
    store = PendingStore[str](ttl_seconds=60)
    with conversation_device("left"):
        store.put("shared", "first")
    with conversation_device("right"):
        assert store.get_entry("shared") == ("none", None)
        assert store.pop("shared") is None
        store.put("shared", "second")
    with conversation_device("left"):
        assert store.get_entry("shared") == ("active", "first")
        assert store.pop("shared") == "first"
        assert store.pop("shared") is None
    with conversation_device("right"):
        assert store.pop("shared") == "second"


def test_pending_decision_without_device_is_separate_from_device_turns():
    store = PendingStore[str](ttl_seconds=60)
    store.put("shared", "legacy")
    with conversation_device("left"):
        assert store.get_entry("shared") == ("none", None)
        store.put("shared", "satellite")
    assert store.pop("shared") == "legacy"
    assert store.get_entry("shared") == ("none", None)
    with conversation_device("left"):
        assert store.pop("shared") == "satellite"


def test_expired_decision_and_tombstone_are_device_scoped():
    store = PendingStore[str](ttl_seconds=10, tombstone_ttl_seconds=20)
    with patch("app.agents.pending_store.time") as clock:
        clock.monotonic.return_value = 0
        with conversation_device("left"):
            store.put("shared", "first")
        clock.monotonic.return_value = 9
        with conversation_device("right"):
            store.put("shared", "second")
        clock.monotonic.return_value = 11
        with conversation_device("left"):
            assert store.get_entry("shared") == ("expired", None)
        with conversation_device("right"):
            assert store.get_entry("shared") == ("active", "second")
        clock.monotonic.return_value = 21
        with conversation_device("left"):
            assert store.get_entry("shared") == ("none", None)
        with conversation_device("right"):
            assert store.get_entry("shared") == ("expired", None)
