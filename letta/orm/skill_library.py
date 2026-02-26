from typing import TYPE_CHECKING, List, Optional
import uuid
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Index
from sqlalchemy.orm import Mapped, mapped_column

from letta.constants import MAX_EMBEDDING_DIM
from letta.orm.custom_columns import CommonVector
from letta.orm.sqlalchemy_base import SqlalchemyBase
from letta.schemas.continual_learning import SkillLibrary as PydanticSkillLibrary
from letta.settings import DatabaseChoice, settings

class SkillLibrary(SqlalchemyBase):
    __tablename__ = "skill_library"
    __pydantic_model__ = PydanticSkillLibrary

    id: Mapped[str] = mapped_column(primary_key=True)
    organization_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[str] = mapped_column(String, nullable=False)
    example_invocation: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    source_agent_id: Mapped[str] = mapped_column(String, nullable=False)
    usage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_success_rate: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    created_at: Mapped[str] = mapped_column(String, nullable=False)

    def __init__(self, **kwargs):
        kwargs.setdefault("id", f"skill-{uuid.uuid4()}")
        kwargs.setdefault("created_at", datetime.utcnow().isoformat())
        kwargs.setdefault("usage_count", 0)
        kwargs.setdefault("avg_success_rate", 1.0)
        super().__init__(**kwargs)

    if settings.database_engine is DatabaseChoice.POSTGRES:
        from pgvector.sqlalchemy import Vector
        embedding = mapped_column(Vector(MAX_EMBEDDING_DIM), nullable=True)
    else:
        embedding = Column(CommonVector, nullable=True)

    __table_args__ = (
        Index("ix_skill_library_org_id", "organization_id"),
    )
