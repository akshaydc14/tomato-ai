"""Add Gemini embeddings and semantic response cache.

Revision ID: 0003_semantic_cache
Revises: 0002_usage_accounting
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from pgvector.sqlalchemy import Vector

revision: str = "0003_semantic_cache"
down_revision: Union[str, None] = "0002_usage_accounting"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, None] = None


def upgrade() -> None:
    op.create_table(
        "embedding_usage_records",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("request_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("api_key_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("provider", sa.String(length=32), server_default="gemini", nullable=False),
        sa.Column("model", sa.String(length=200), nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cost_inr", sa.Numeric(20, 8), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["api_key_id"], ["api_keys.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_embedding_usage_records_request_id",
        "embedding_usage_records",
        ["request_id"],
    )
    op.create_index(
        "ix_embedding_usage_records_team_id",
        "embedding_usage_records",
        ["team_id"],
    )
    op.create_index(
        "ix_embedding_usage_records_api_key_id",
        "embedding_usage_records",
        ["api_key_id"],
    )
    op.create_table(
        "semantic_cache_entries",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("embedding", Vector(), nullable=False),
        sa.Column("embedding_model", sa.String(length=200), nullable=False),
        sa.Column("embedding_dimensions", sa.Integer(), nullable=False),
        sa.Column("model", sa.String(length=200), nullable=False),
        sa.Column("routing_policy", sa.String(length=32), nullable=False),
        sa.Column("system_instruction", sa.Text(), nullable=True),
        sa.Column(
            "generation_params",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "cached_response",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_semantic_cache_team_expiry",
        "semantic_cache_entries",
        ["team_id", "expires_at"],
    )
    op.create_index(
        "ix_semantic_cache_compat",
        "semantic_cache_entries",
        [
            "team_id",
            "model",
            "routing_policy",
            "embedding_model",
            "embedding_dimensions",
        ],
    )

def downgrade() -> None:
    op.drop_index("ix_semantic_cache_compat", table_name="semantic_cache_entries")
    op.drop_index("ix_semantic_cache_team_expiry", table_name="semantic_cache_entries")
    op.drop_table("semantic_cache_entries")
    op.drop_index(
        "ix_embedding_usage_records_api_key_id",
        table_name="embedding_usage_records",
    )
    op.drop_index(
        "ix_embedding_usage_records_team_id",
        table_name="embedding_usage_records",
    )
    op.drop_index(
        "ix_embedding_usage_records_request_id",
        table_name="embedding_usage_records",
    )
    op.drop_table("embedding_usage_records")
