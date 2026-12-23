"""Manage explicit facts and defaults for the household or one bound login."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Response
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from app.agents.preferences import clean_memory_text
from app.config import settings
from app.db.repositories.facts import FactRepository
from app.db.repositories.preferences import PreferenceRepository
from app.security.auth import require_admin_session

router = APIRouter(prefix="/memory")
Section = Literal["household", "personal", "preferences"]
EntryId = Annotated[int, Path(gt=0, le=2**63 - 1)]


class MemoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: Annotated[str, Field(min_length=1, max_length=240), BeforeValidator(clean_memory_text)]


async def _owner(section: Section, session: Annotated[dict, Depends(require_admin_session)]) -> tuple[str, bool]:
    username = session.get("username")
    if not isinstance(username, str) or not username.strip():
        raise HTTPException(403, "Dashboard login required")
    personal = settings.dashboard_memory_users.get(username, "").strip()
    if section == "household":
        return username, bool(personal)
    if not personal:
        raise HTTPException(403, "Personal memory is unavailable for this login")
    return personal, True


Access = Annotated[tuple[str, bool], Depends(_owner)]


@router.get("/{section}")
async def list_memory(section: Section, access: Access, response: Response) -> dict:
    owner, personal_available = access
    response.headers["Cache-Control"] = "no-store"
    if section == "preferences":
        items = await PreferenceRepository.list_for_edit(owner)
    else:
        items = await FactRepository.list_for(owner, household=section == "household")
    return {"items": items, "personal_available": personal_available}


def _result(changed: bool) -> dict:
    if not changed:
        raise HTTPException(409, "Entry changed or unavailable. Refresh before trying again.")
    return {"ok": True}


@router.patch("/{section}/{entry_id}")
async def update_memory(section: Section, entry_id: EntryId, body: MemoryUpdate, access: Access) -> dict:
    owner, _ = access
    if section == "preferences":
        if len(body.value) > 160:
            raise HTTPException(422, "Preferences allow up to 160 characters")
        return _result(await PreferenceRepository.replace_value(owner, entry_id, body.value))
    return _result(await FactRepository.replace_value(owner, entry_id, body.value, household=section == "household"))


@router.delete("/{section}/{entry_id}")
async def delete_memory(section: Section, entry_id: EntryId, access: Access) -> dict:
    owner, _ = access
    if section == "preferences":
        return _result(await PreferenceRepository.remove_by_id(owner, entry_id))
    return _result(await FactRepository.forget(owner, entry_id, household=section == "household"))
