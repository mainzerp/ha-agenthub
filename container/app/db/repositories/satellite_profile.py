"""Per-satellite profiles (``satellite_profiles``): one JSON profile per HA device_id.

All rows are cached in memory on first use and the cache is updated on every
write, so the voice path does no database I/O after the first load. A stored
row whose JSON is corrupt or fails validation is logged once and read as an
empty profile; it never raises into callers.
"""

from __future__ import annotations

import asyncio
import logging
from typing import ClassVar

from app.db.repositories._utils import _now
from app.db.schema import get_db_read, get_db_write
from app.models.satellite_profile import SatelliteProfile

logger = logging.getLogger(__name__)


class SatelliteProfileRepository:
    """Read-through cache plus CRUD for ``satellite_profiles``."""

    # ``None`` until the first load; afterwards every stored row by device_id.
    _cache: ClassVar[dict[str, SatelliteProfile] | None] = None
    _lock: ClassVar[asyncio.Lock | None] = None
    # Device ids whose invalid stored row was already logged.
    _warned: ClassVar[set[str]] = set()

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    def _parse(cls, device_id: str, raw: object) -> SatelliteProfile:
        reason = f"profile column holds {type(raw).__name__}"
        if isinstance(raw, (str, bytes)):
            try:
                return SatelliteProfile.model_validate_json(raw)
            except ValueError as err:
                reason = " ".join(str(err).split())[:200] or type(err).__name__
        if device_id not in cls._warned:
            cls._warned.add(device_id)
            logger.warning("Ignoring invalid stored satellite profile for device %s: %s", device_id, reason)
        return SatelliteProfile()

    @classmethod
    async def _load_locked(cls) -> dict[str, SatelliteProfile]:
        """Return the cache, loading every row first if needed. Caller holds the lock."""
        if cls._cache is None:
            async with get_db_read() as db:
                cursor = await db.execute("SELECT device_id, profile FROM satellite_profiles")
                rows = await cursor.fetchall()
            cls._cache = {str(row[0]): cls._parse(str(row[0]), row[1]) for row in rows}
        return cls._cache

    @classmethod
    async def _loaded(cls) -> dict[str, SatelliteProfile]:
        cache = cls._cache
        if cache is not None:
            return cache
        async with cls._get_lock():
            return await cls._load_locked()

    @classmethod
    async def get(cls, device_id: str) -> SatelliteProfile:
        """Return the profile for ``device_id`` (an empty profile when none is stored)."""
        profile = (await cls._loaded()).get(device_id)
        return profile if profile is not None else SatelliteProfile()

    @classmethod
    async def list_all(cls) -> dict[str, SatelliteProfile]:
        """Return every stored profile by device_id (invalid rows as empty profiles)."""
        return dict(await cls._loaded())

    @classmethod
    async def save(cls, device_id: str, profile: SatelliteProfile) -> SatelliteProfile:
        """Upsert the profile, or delete the row when every field is unset. Returns the stored profile."""
        stored = SatelliteProfile.model_validate(profile.model_dump())
        async with cls._get_lock():
            cache = await cls._load_locked()
            async with get_db_write() as db:
                if stored.is_empty():
                    await db.execute("DELETE FROM satellite_profiles WHERE device_id = ?", (device_id,))
                else:
                    await db.execute(
                        "INSERT INTO satellite_profiles (device_id, profile, updated_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(device_id) DO UPDATE SET "
                        "profile = excluded.profile, updated_at = excluded.updated_at",
                        (device_id, stored.model_dump_json(exclude_none=True), _now()),
                    )
            if stored.is_empty():
                cache.pop(device_id, None)
            else:
                cache[device_id] = stored
            cls._warned.discard(device_id)
        return stored


def invalidate_satellite_profile_cache() -> None:
    """Drop the cached rows and the lock so the next read reloads (tests switch databases and loops)."""
    SatelliteProfileRepository._cache = None
    SatelliteProfileRepository._lock = None
    SatelliteProfileRepository._warned.clear()
