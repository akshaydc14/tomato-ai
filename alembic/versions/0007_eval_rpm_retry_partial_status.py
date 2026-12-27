"""Allow partially completed evaluation jobs.

Revision ID: 0007_eval_rpm_retry
Revises: 0006_prompt_registry_evaluations
"""

from typing import Sequence, Union

from alembic import op

revision: str = "0007_eval_rpm_retry"
down_revision: Union[str, None] = "0006_prompt_registry_evaluations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_STATUS_CHECK = "status IN ('queued', 'running', 'completed', 'partial', 'failed')"
_PREVIOUS_STATUS_CHECK = "status IN ('queued', 'running', 'completed', 'failed')"


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("evaluation_jobs") as batch:
            batch.drop_constraint("ck_evaluation_jobs_status", type_="check")
            batch.create_check_constraint(
                "ck_evaluation_jobs_status", _STATUS_CHECK
            )
        return

    op.drop_constraint(
        "ck_evaluation_jobs_status", "evaluation_jobs", type_="check"
    )
    op.create_check_constraint(
        "ck_evaluation_jobs_status", "evaluation_jobs", _STATUS_CHECK
    )


def downgrade() -> None:
    op.execute(
        "UPDATE evaluation_jobs SET status = 'completed' WHERE status = 'partial'"
    )
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("evaluation_jobs") as batch:
            batch.drop_constraint("ck_evaluation_jobs_status", type_="check")
            batch.create_check_constraint(
                "ck_evaluation_jobs_status", _PREVIOUS_STATUS_CHECK
            )
        return

    op.drop_constraint(
        "ck_evaluation_jobs_status", "evaluation_jobs", type_="check"
    )
    op.create_check_constraint(
        "ck_evaluation_jobs_status", "evaluation_jobs", _PREVIOUS_STATUS_CHECK
    )
