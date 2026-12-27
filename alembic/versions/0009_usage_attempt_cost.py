"""Account generation usage per dispatched provider attempt.

Revision ID: 0009_usage_attempt_cost
Revises: 0008_observability_traces
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "0009_usage_attempt_cost"
down_revision: Union[str, None] = "0008_observability_traces"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "usage_records", sa.Column("estimated_input_tokens", sa.BigInteger(), nullable=True)
    )
    op.add_column(
        "usage_records", sa.Column("estimated_output_tokens", sa.BigInteger(), nullable=True)
    )
    op.add_column(
        "usage_records", sa.Column("estimated_total_tokens", sa.BigInteger(), nullable=True)
    )
    op.add_column(
        "usage_records", sa.Column("estimated_cost_inr", sa.Numeric(20, 8), nullable=True)
    )
    op.add_column(
        "usage_records",
        sa.Column(
            "usage_basis",
            sa.String(length=32),
            server_default="unknown",
            nullable=False,
        ),
    )
    op.execute(
        "UPDATE usage_records SET usage_basis = 'provider_reported' "
        "WHERE input_tokens IS NOT NULL AND output_tokens IS NOT NULL"
    )


def downgrade() -> None:
    op.drop_column("usage_records", "usage_basis")
    op.drop_column("usage_records", "estimated_cost_inr")
    op.drop_column("usage_records", "estimated_total_tokens")
    op.drop_column("usage_records", "estimated_output_tokens")
    op.drop_column("usage_records", "estimated_input_tokens")
