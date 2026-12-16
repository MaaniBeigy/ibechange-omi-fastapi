"""Allow multiple attempts of a content occurrence at distinct epochs."""

import sqlalchemy as sa
from alembic import op

revision = "20261208_09"
down_revision = "20261120_08"
branch_labels = None
depends_on = None


def upgrade():
    # Fresh installations already have the UTC submission columns from create_all.
    op.add_column(
        "RecommendationPlan",
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=True),
        if_not_exists=True,
    )
    op.add_column(
        "RecommendationPlan",
        sa.Column("submitted_for", sa.DateTime(timezone=True), nullable=True),
        if_not_exists=True,
    )
    op.drop_constraint(
        "uq_plan_occurrence_key", "RecommendationPlan", type_="unique", if_exists=True
    )


def downgrade():
    op.drop_column("RecommendationPlan", "submitted_for")
    op.drop_column("RecommendationPlan", "submitted_at")
    # PostgreSQL refuses the downgrade if retries exist; no history is deleted.
    op.create_unique_constraint(
        "uq_plan_occurrence_key", "RecommendationPlan", ["plan_id", "occurrence_key"]
    )
