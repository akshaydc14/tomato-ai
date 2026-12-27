"""Add prompt registry and prompt evaluation persistence.

Revision ID: 0006_prompt_registry_evaluations
Revises: 0005_semantic_cache_verification
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006_prompt_registry_evaluations"
down_revision: Union[str, None] = "0005_semantic_cache_verification"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

JSON_DOCUMENT = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "registered_prompts",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("active_version_number", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("team_id", "name", name="uq_registered_prompts_team_name"),
    )
    op.create_index(
        "ix_registered_prompts_team_id", "registered_prompts", ["team_id"]
    )
    op.create_table(
        "prompt_versions",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("prompt_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("template", sa.Text(), nullable=False),
        sa.Column("required_variables", JSON_DOCUMENT, nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("created_by_api_key_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["created_by_api_key_id"], ["api_keys.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["prompt_id"], ["registered_prompts.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "prompt_id", "version_number", name="uq_prompt_versions_number"
        ),
    )
    op.create_index(
        "ix_prompt_versions_prompt_created",
        "prompt_versions",
        ["prompt_id", "created_at"],
    )
    dialect_name = op.get_bind().dialect.name
    if dialect_name == "postgresql":
        op.execute(
            """
            CREATE FUNCTION reject_prompt_version_mutation() RETURNS trigger
            LANGUAGE plpgsql AS $$
            BEGIN
                RAISE EXCEPTION 'prompt versions are immutable';
            END;
            $$
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_prompt_versions_immutable
            BEFORE UPDATE OR DELETE ON prompt_versions
            FOR EACH ROW EXECUTE FUNCTION reject_prompt_version_mutation()
            """
        )
    elif dialect_name == "sqlite":
        op.execute(
            """
            CREATE TRIGGER trg_prompt_versions_immutable_update
            BEFORE UPDATE ON prompt_versions
            BEGIN
                SELECT RAISE(ABORT, 'prompt versions are immutable');
            END
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_prompt_versions_immutable_delete
            BEFORE DELETE ON prompt_versions
            BEGIN
                SELECT RAISE(ABORT, 'prompt versions are immutable');
            END
            """
        )
    op.create_table(
        "prompt_promotions",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("prompt_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("previous_version_number", sa.Integer(), nullable=True),
        sa.Column("promoted_by_api_key_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "promoted_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["prompt_id"], ["registered_prompts.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["promoted_by_api_key_id"], ["api_keys.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_prompt_promotions_team_time",
        "prompt_promotions",
        ["team_id", "promoted_at"],
    )
    op.create_table(
        "evaluation_datasets",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("created_by_api_key_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["created_by_api_key_id"], ["api_keys.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "team_id", "name", name="uq_evaluation_datasets_team_name"
        ),
    )
    op.create_index(
        "ix_evaluation_datasets_team_id", "evaluation_datasets", ["team_id"]
    )
    op.create_table(
        "evaluation_examples",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("dataset_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("input_variables", JSON_DOCUMENT, nullable=False),
        sa.Column("expected_output", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["evaluation_datasets.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "dataset_id", "position", name="uq_evaluation_examples_position"
        ),
    )
    op.create_index(
        "ix_evaluation_examples_dataset_id",
        "evaluation_examples",
        ["dataset_id"],
    )
    op.create_table(
        "evaluation_jobs",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("dataset_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("created_by_api_key_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("prompt_version_ids", JSON_DOCUMENT, nullable=False),
        sa.Column("model_ids", JSON_DOCUMENT, nullable=False),
        sa.Column("status", sa.String(length=16), server_default="queued", nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed')",
            name="ck_evaluation_jobs_status",
        ),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["evaluation_datasets.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["created_by_api_key_id"], ["api_keys.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_evaluation_jobs_team_created",
        "evaluation_jobs",
        ["team_id", "created_at"],
    )
    op.create_table(
        "evaluation_results",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("job_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("team_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("prompt_version_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("model_id", sa.String(length=200), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=True),
        sa.Column("example_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("expected_output", sa.Text(), nullable=False),
        sa.Column("actual_output", sa.Text(), nullable=True),
        sa.Column("is_correct", sa.Boolean(), nullable=True),
        sa.Column("latency_ms", sa.Numeric(12, 3), nullable=True),
        sa.Column("input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("output_tokens", sa.BigInteger(), nullable=True),
        sa.Column("total_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cost_inr", sa.Numeric(20, 8), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["job_id"], ["evaluation_jobs.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["team_id"], ["teams.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["prompt_version_id"], ["prompt_versions.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["example_id"], ["evaluation_examples.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "job_id",
            "prompt_version_id",
            "model_id",
            "example_id",
            name="uq_evaluation_result_per_case",
        ),
    )
    op.create_index(
        "ix_evaluation_results_job_combo",
        "evaluation_results",
        ["job_id", "prompt_version_id", "model_id"],
    )


def downgrade() -> None:
    dialect_name = op.get_bind().dialect.name
    if dialect_name == "postgresql":
        op.execute("DROP TRIGGER trg_prompt_versions_immutable ON prompt_versions")
        op.execute("DROP FUNCTION reject_prompt_version_mutation()")
    elif dialect_name == "sqlite":
        op.execute("DROP TRIGGER trg_prompt_versions_immutable_update")
        op.execute("DROP TRIGGER trg_prompt_versions_immutable_delete")
    op.drop_index("ix_evaluation_results_job_combo", table_name="evaluation_results")
    op.drop_table("evaluation_results")
    op.drop_index("ix_evaluation_jobs_team_created", table_name="evaluation_jobs")
    op.drop_table("evaluation_jobs")
    op.drop_index(
        "ix_evaluation_examples_dataset_id", table_name="evaluation_examples"
    )
    op.drop_table("evaluation_examples")
    op.drop_index(
        "ix_evaluation_datasets_team_id", table_name="evaluation_datasets"
    )
    op.drop_table("evaluation_datasets")
    op.drop_index("ix_prompt_promotions_team_time", table_name="prompt_promotions")
    op.drop_table("prompt_promotions")
    op.drop_index(
        "ix_prompt_versions_prompt_created", table_name="prompt_versions"
    )
    op.drop_table("prompt_versions")
    op.drop_index("ix_registered_prompts_team_id", table_name="registered_prompts")
    op.drop_table("registered_prompts")
