from enum import Enum
import uuid
from datetime import datetime
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

class Aggressiveness(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class SkillScope(str, Enum):
    AGENT = "agent"
    ORG = "org"

class ContinualLearningConfig(BaseModel):
    aggressiveness: Aggressiveness = Field(default=Aggressiveness.MEDIUM, description="How aggressively to apply edits")
    blocks_to_touch: List[str] = Field(
        default_factory=lambda: ["persona", "human"], description="The labels of the core memory blocks to optimize"
    )
    min_conversations_before_refine: int = Field(
        default=5, description="The minimum number of completed conversations/topics before we trigger refinement"
    )
    dry_run: bool = Field(
        default=False, description="If true, we only analyze and return the LearningReport, but do not save changes to blocks"
    )

    # Optional criteria for refining
    confidence_threshold: float = Field(default=0.7, description="The LLM confidence threshold [0.0 - 1.0] required to make an update")
    
    # Safety and Configurability Rails
    persona_drift_threshold: float = Field(
        default=0.7, description="The minimum semantic similarity (cosine) allowed between old and new persona"
    )
    require_human_approval: bool = Field(
        default=False, description="If true, learning events are written as pending (was_applied=false) and require human approval via API."
    )
    max_cycles_per_day: int = Field(
        default=5, description="Maximum number of continual learning cycles an agent may run in a 24-hour period."
    )
    
    # v0.5 Cross-Agent Learning
    skill_scope: SkillScope = Field(default=SkillScope.AGENT, description="Scope to promote new skills to")
    seed_from_library: bool = Field(default=False, description="Optionally seed agent's skill block from org library on creation")


class SkillLibraryCreate(BaseModel):
    model_config = {"from_attributes": True}
    organization_id: str
    name: str
    description: str
    example_invocation: Optional[str] = None
    source_agent_id: str
    usage_count: int = 0
    avg_success_rate: float = 1.0
    embedding: Optional[List[float]] = None

class SkillLibrary(SkillLibraryCreate):
    id: str = Field(default_factory=lambda: f"skill-{uuid.uuid4()}")
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

class LearningReport(BaseModel):
    persona_updates: Optional[str] = Field(None, description="Updates applied to the persona block")
    extracted_skills: List[Dict[str, str]] = Field(default_factory=list, description="New skills identified and formatted")
    knowledge_consolidated: Optional[str] = Field(None, description="Consolidated factual memory that was updated")
    skipped_reasons: List[str] = Field(default_factory=list, description="Reasons why certain steps were skipped")
    dry_run: bool = Field(default=False, description="Whether this report ran without persisting state")

class LearningEventCreate(BaseModel):
    agent_id: str
    cycle_number: int
    task: str
    before_snapshot: Optional[str] = None
    after_snapshot: Optional[str] = None
    rationale: str
    was_applied: bool

class LearningEvent(LearningEventCreate):
    id: str = Field(default_factory=lambda: f"learning_event-{uuid.uuid4()}")
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

