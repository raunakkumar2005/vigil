"""Add dashboard sessions, case evidence and labeled replay reports."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("transactions", sa.Column("reasons", JSONB, server_default=sa.text("'[]'"), nullable=False))
    op.add_column("reviews", sa.Column("sampled", sa.Boolean, server_default=sa.text("false"), nullable=False))
    op.add_column("reviews", sa.Column("resolved_by", sa.String(32)))
    op.create_index("ix_transactions_scored_id", "transactions", ["scored_at", "transaction_id"])
    op.create_index("ix_reviews_resolved_at", "reviews", ["resolved_at"], postgresql_where=sa.text("resolved_at IS NOT NULL"))
    op.create_table(
        "dashboard_sessions",
        sa.Column("token_digest", sa.String(64), primary_key=True),
        sa.Column("username", sa.String(32), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_dashboard_sessions_expires_at", "dashboard_sessions", ["expires_at"])
    op.create_table(
        "replay_reports",
        sa.Column("model_version", sa.String(16), sa.ForeignKey("model_versions.version"), primary_key=True),
        sa.Column("metrics", JSONB, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade():
    op.drop_table("replay_reports")
    op.drop_table("dashboard_sessions")
    op.drop_index("ix_reviews_resolved_at", table_name="reviews")
    op.drop_index("ix_transactions_scored_id", table_name="transactions")
    op.drop_column("reviews", "resolved_by")
    op.drop_column("reviews", "sampled")
    op.drop_column("transactions", "reasons")
