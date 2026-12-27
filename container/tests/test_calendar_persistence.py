"""Calendar mappings, reminder opt-ins and duplicate suppression on SQLite."""

import pytest

from app.api.routes.calendar_admin import clear_reminder_state
from app.db.repositories import calendar
from app.db.repositories.calendar import CalendarEntitySettingsRepository as Calendars
from app.db.repositories.calendar import CalendarReminderStateRepository as Reminders
from app.db.repositories.calendar import CalendarUserMappingRepository as Users

pytestmark = pytest.mark.usefixtures("db_repository")


async def test_user_lookup_prefers_exact_and_normalized_names_over_phonetic_matches():
    sara = await Users.create("Sara", '["calendar.work"]', "[15]")
    assert (await Users.find_by_name("Sarah"))["id"] == sara
    assert await Users.find_by_name("Morgan") is None

    sarah = await Users.create(
        "  Sarah  ", '["calendar.family"]', "[60]", is_default_user=1, person_entity_id="person.sarah"
    )
    default = await Users.find_default_user()
    assert default["id"] == sarah
    assert default["display_name"] == "Sarah"
    assert default["person_entity_id"] == "person.sarah"
    assert await Users.find_by_name("  SARAH ") == default
    assert await Users.find_by_name("Sa-rah") == default
    assert await Users.find_by_normalized("sarah") == default
    assert [row["id"] for row in await Users.list_all()] == [sara, sarah]


async def test_mapping_edits_rebuild_lookup_keys_and_ignore_read_only_fields():
    user = await Users.create("Morgan", '["calendar.work"]', "[60]", is_default_user=1)
    original = await Users.get(user)
    assert not await Users.update(user, normalized_name="other")
    assert await Users.get(user) == original

    assert await Users.update(user, display_name="Kathy", reminder_offsets_json="[15]", is_default_user=0, id=900)
    updated = await Users.get(user)
    assert updated["calendar_entity_ids_json"] == '["calendar.work"]'
    assert updated["reminder_offsets_json"] == "[15]"
    assert await Users.find_default_user() is None
    assert await Users.find_by_name("Morgan") is None
    assert await Users.find_by_normalized("kathy") == updated
    assert await Users.find_by_name("Cathy") == updated

    assert await Users.delete(user)
    assert await Users.get(user) is None
    assert not await Users.update(user, is_default_user=1)
    assert not await Users.delete(user)


async def test_universal_reminders_only_include_enabled_calendars():
    family = "calendar.family"
    work = "calendar.work"
    assert await Calendars.is_enabled(family)
    assert not await Calendars.set_enabled(family, 0)
    await Calendars.upsert(work, "Business")
    await Calendars.upsert(family, "Family")
    await Calendars.upsert(family, enabled=0, is_universal=1)
    assert not await Calendars.is_enabled(family)
    assert [(row["entity_id"], row["friendly_name"]) for row in await Calendars.list_all()] == [
        (work, "Business"),
        (family, "Family"),
    ]
    assert await Calendars.get_enabled_entity_ids() == [work]
    assert await Calendars.get_universal_entity_ids() == []

    assert await Calendars.set_enabled(family, 1)
    assert await Calendars.get_universal_entity_ids() == [family]
    assert await Calendars.set_universal(work, 1)
    assert await Calendars.get_universal_entity_ids() == [family, work]
    assert (await Calendars.get(work))["is_universal"] == 1
    assert await Calendars.delete(work)
    assert await Calendars.get(work) is None
    assert await Calendars.get_enabled_entity_ids() == [family]


async def test_fired_offsets_are_unique_per_event_calendar_and_user():
    key = ("appointment", "calendar.work", 1)
    assert not await Reminders.has_fired(*key, 15)
    await Reminders.mark_fired(*key, 15)
    await Reminders.mark_fired(*key, 15)
    await Reminders.mark_fired(*key, 60)
    assert sorted(await Reminders.get_fired_for_event(*key)) == [15, 60]
    assert await Reminders.has_fired(*key, 15)
    assert not await Reminders.has_fired(*key, 5)
    assert not await Reminders.has_fired("meeting", "calendar.work", 1, 15)
    assert not await Reminders.has_fired("appointment", "calendar.family", 1, 15)
    assert not await Reminders.has_fired("appointment", "calendar.work", 2, 15)


async def test_admin_clear_resets_fired_offsets_and_reports_removed_count(monkeypatch):
    key = ("appointment", "calendar.work", 1)
    monkeypatch.setattr(calendar, "_now", lambda: "2020-01-01T00:00:00+00:00")
    await Reminders.mark_fired(*key, 15)
    await Reminders.mark_fired(*key, 60)
    assert await clear_reminder_state() == {"cleared": 2}
    assert await Reminders.get_fired_for_event(*key) == []
    assert await clear_reminder_state() == {"cleared": 0}
