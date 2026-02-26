"""add_continual_learning_and_skills

Revision ID: d7898263e739
Revises: a1b2c3d4e5f8
Create Date: 2026-02-26 13:12:13.759218

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd7898263e739'
down_revision: Union[str, None] = 'a1b2c3d4e5f8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Add columns to agents table
    op.add_column("agents", sa.Column("last_learning_cycle_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("agents", sa.Column("learning_cycle_count", sa.Integer(), nullable=True, default=0))
    op.add_column("agents", sa.Column("continual_learning_config", sa.JSON(), nullable=True))

    # Create learning_events table
    op.create_table(
        "learning_events",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("agent_id", sa.String(), nullable=False),
        sa.Column("cycle_number", sa.Integer(), nullable=False),
        sa.Column("task", sa.String(), nullable=False),
        sa.Column("before_snapshot", sa.JSON(), nullable=True),
        sa.Column("after_snapshot", sa.JSON(), nullable=True),
        sa.Column("rationale", sa.String(), nullable=True),
        sa.Column("was_applied", sa.Boolean(), nullable=False, default=True),
        sa.Column("created_at", sa.String(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True),
        sa.Column("is_deleted", sa.Boolean(), server_default=sa.text("FALSE"), nullable=False),
        sa.Column("_created_by_id", sa.String(), nullable=True),
        sa.Column("_last_updated_by_id", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_learning_events_agent_id", "learning_events", ["agent_id"], unique=False)
    op.create_index("ix_learning_events_created_at", "learning_events", ["created_at", "id"], unique=False)

    # Create skill_library table
    op.create_table(
        "skill_library",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("organization_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=False),
        sa.Column("example_invocation", sa.String(), nullable=True),
        sa.Column("source_agent_id", sa.String(), nullable=False),
        sa.Column("usage_count", sa.Integer(), nullable=False, default=0),
        sa.Column("avg_success_rate", sa.Float(), nullable=False, default=1.0),
        sa.Column("created_at", sa.String(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True),
        sa.Column("is_deleted", sa.Boolean(), server_default=sa.text("FALSE"), nullable=False),
        sa.Column("_created_by_id", sa.String(), nullable=True),
        sa.Column("_last_updated_by_id", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    # We omit vector embedding column in Alembic to avoid pgvector extension issues in SQLite/MySQL
    # The application layer or separate manual pg migrations handle the vector extension
    op.create_index("ix_skill_library_organization_id", "skill_library", ["organization_id"], unique=False)

def downgrade() -> None:
    op.drop_index("ix_skill_library_organization_id", table_name="skill_library")
    op.drop_table("skill_library")

    op.drop_index("ix_learning_events_created_at", table_name="learning_events")
    op.drop_index("ix_learning_events_agent_id", table_name="learning_events")
    op.drop_table("learning_events")

    with op.batch_alter_table("agents") as batch_op:
        batch_op.drop_column("continual_learning_config")
        batch_op.drop_column("learning_cycle_count")
        batch_op.drop_column("last_learning_cycle_at")
