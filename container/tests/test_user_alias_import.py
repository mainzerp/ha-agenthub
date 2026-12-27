"""Optional alias imports must never block startup or lose unrelated aliases."""

import pytest

from app.db.repository import AliasRepository
from app.entity.user_aliases import load_user_aliases


async def test_import_trims_valid_entries_and_updates_them_in_place(tmp_path, db_repository):
    path = tmp_path / "aliases.yaml"
    path.write_text(
        """aliases:
  - alias: "  desk lamp "
    entity_id: " light.desk "
  - missing
  - alias: "  "
    entity_id: light.ignored
  - alias: no target
  - alias: reading
    entity_id: light.corner
""",
        encoding="utf-8",
    )
    assert await load_user_aliases(str(path)) == 2
    assert await AliasRepository.get("desk lamp") == "light.desk"
    assert await AliasRepository.get("no target") is None
    path.write_text("aliases: [{alias: desk lamp, entity_id: light.office}]", encoding="utf-8")
    assert await load_user_aliases(str(path)) == 1
    assert await load_user_aliases(str(path)) == 1
    assert await AliasRepository.get("desk lamp") == "light.office"
    assert await AliasRepository.get("reading") == "light.corner"


@pytest.mark.parametrize("data", [None, b"  ", b"aliases: [", b"[bad]", b"aliases: invalid", b"\xff"])
async def test_invalid_or_missing_alias_files_are_optional(tmp_path, data):
    path = tmp_path / "aliases.yaml"
    if data is not None:
        path.write_bytes(data)
    assert await load_user_aliases(str(path)) == 0


async def test_failed_alias_write_does_not_skip_the_next_entry(tmp_path, db_repository, monkeypatch):
    path = tmp_path / "aliases.yaml"
    path.write_text(
        "aliases: [{alias: first, entity_id: light.a}, {alias: second, entity_id: light.b}]", encoding="utf-8"
    )
    write = AliasRepository.set

    async def fail_first(alias, entity_id):
        if alias == "first":
            raise RuntimeError("Simulated storage error")
        await write(alias, entity_id)

    monkeypatch.setattr(AliasRepository, "set", fail_first)
    assert await load_user_aliases(str(path)) == 1
    assert await AliasRepository.get("second") == "light.b"
