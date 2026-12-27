"""Add semantic cache verification metadata.

Revision ID: 0005_semantic_cache_verification
Revises: 0004_embedding_usage_estimates
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_semantic_cache_verification"
down_revision: Union[str, None] = "0004_embedding_usage_estimates"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "semantic_cache_entries",
        sa.Column(
            "verification_metadata",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("semantic_cache_entries", "verification_metadata")
