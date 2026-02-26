from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text, Index
from letta.orm.sqlalchemy_base import SqlalchemyBase
from letta.schemas.continual_learning import LearningEvent as PydanticLearningEvent

class LearningEvent(SqlalchemyBase):
    __tablename__ = "learning_events"
    __pydantic_model__ = PydanticLearningEvent

    id = Column(String, primary_key=True)
    agent_id = Column(String, nullable=False)
    cycle_number = Column(Integer, nullable=False)
    task = Column(String, nullable=False)
    before_snapshot = Column(Text, nullable=True)
    after_snapshot = Column(Text, nullable=True)
    rationale = Column(Text, nullable=False)
    was_applied = Column(Boolean, nullable=False)
    created_at = Column(String, nullable=False)

    __table_args__ = (
        Index("ix_learning_events_agent_id", "agent_id"),
    )
