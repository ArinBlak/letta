from fastapi import APIRouter, Depends, Query, HTTPException, status
from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.server import SyncServer
from letta.schemas.continual_learning import SkillLibrary

router = APIRouter(prefix="/skill-library", tags=["skill-library"])

@router.get("/", response_model=list[SkillLibrary], operation_id="list_skill_library")
async def list_skill_library(
    limit: int = Query(50),
    offset: int = Query(0),
    server: "SyncServer" = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """List skills in the organization's skill library."""
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    
    from letta.server.db import db_registry
    from letta.orm.skill_library import SkillLibrary as ORMSkillLibrary
    from sqlalchemy import select
    
    async with db_registry.async_session() as session:
        stmt = select(ORMSkillLibrary).where(
            ORMSkillLibrary.organization_id == actor.organization_id
        ).order_by(ORMSkillLibrary.usage_count.desc()).limit(limit).offset(offset)
        res = await session.execute(stmt)
        records = res.scalars().all()
        return [SkillLibrary.model_validate(r) for r in records]
