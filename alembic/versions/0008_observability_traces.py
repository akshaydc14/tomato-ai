"""Add asynchronous request trace storage.

Revision ID: 0008_observability_traces
Revises: 0007_eval_rpm_retry
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0008_observability_traces"
down_revision: Union[str, None] = "0007_eval_rpm_retry"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, None] = None

JSON_DOCUMENT = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "request_traces",
        sa.Column("request_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("requested_model", sa.String(length=200), nullable=True),
        sa.Column("routing_policy", sa.String(length=32), nullable=True),
        sa.Column("selected_provider", sa.String(length=32), nullable=True),
        sa.Column("selected_model", sa.String(length=200), nullable=True),
        sa.Column("provider_attempts", JSON_DOCUMENT, nullable=False),
        sa.Column("retries", sa.Integer(), nullable=False),
        sa.Column("fallback", sa.Boolean(), nullable=False),
        sa.Column("fallback_reasons", JSON_DOCUMENT, nullable=False),
        sa.Column("circuit_status", JSON_DOCUMENT, nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("output_tokens", sa.BigInteger(), nullable=True),
        sa.Column("total_tokens", sa.BigInteger(), nullable=True),
        sa.Column("embedding_input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cost_inr", sa.Numeric(20, 8), nullable=True),
        sa.Column("latency_ms", sa.Numeric(12, 3), nullable=True),
        sa.Column("cache_status", sa.String(length=16), nullable=False),
        sa.Column("guardrail_outcome", sa.String(length=32), nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.CheckConstraint(
            "outcome IN ('succeeded', 'failed', 'cancelled')",
            name="ck_request_traces_outcome",
        ),
        sa.CheckConstraint(
            "cache_status IN ('HIT', 'MISS', 'BYPASS')",
            name="ck_request_traces_cache_status",
        ),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("request_id"),
    )
    op.create_index(
        "ix_request_traces_team_created", "request_traces", ["team_id", "created_at"]
    )
    op.create_index("ix_request_traces_created", "request_traces", ["created_at"])
    op.create_index(
        "ix_request_traces_provider_created",
        "request_traces",
        ["selected_provider", "created_at"],
    )
    op.create_index(
        "ix_request_traces_status_created",
        "request_traces",
        ["outcome", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_request_traces_status_created", table_name="request_traces")
    op.drop_index("ix_request_traces_provider_created", table_name="request_traces")
    op.drop_index("ix_request_traces_created", table_name="request_traces")
    op.drop_index("ix_request_traces_team_created", table_name="request_traces")
    op.drop_table("request_traces")
