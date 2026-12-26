"""Persist estimated embedding usage and its accounting basis.

Revision ID: 0004_embedding_usage_estimates
Revises: 0003_semantic_cache
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0004_embedding_usage_estimates"
down_revision: Union[str, None] = "0003_semantic_cache"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "embedding_usage_records",
        sa.Column("estimated_input_tokens", sa.BigInteger(), nullable=True),
    )
    op.add_column(
        "embedding_usage_records",
        sa.Column("estimated_cost_inr", sa.Numeric(20, 8), nullable=True),
    )
    op.add_column(
        "embedding_usage_records",
        sa.Column(
            "usage_basis",
            sa.String(length=32),
            server_default="unknown",
            nullable=False,
        ),
    )
    op.execute(
        "UPDATE embedding_usage_records "
        "SET usage_basis = 'provider_reported' WHERE input_tokens IS NOT NULL"
    )
    op.execute(
        "UPDATE embedding_usage_records "
        "SET usage_basis = 'estimated_legacy' "
        "WHERE input_tokens IS NULL AND status = 'succeeded'"
    )


def downgrade() -> None:
    op.drop_column("embedding_usage_records", "usage_basis")
    op.drop_column("embedding_usage_records", "estimated_cost_inr")
    op.drop_column("embedding_usage_records", "estimated_input_tokens")
