"""Create model versions, transactions and reviews."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "model_versions",
        sa.Column("version", sa.String(16), primary_key=True),
        sa.Column("model_family", sa.String(64), nullable=False),
        sa.Column("thresholds", postgresql.JSONB, nullable=False),
        sa.Column("metrics", postgresql.JSONB, nullable=False),
        sa.Column("first_loaded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "transactions",
        sa.Column("transaction_id", sa.BigInteger, primary_key=True, autoincrement=False),
        sa.Column("transaction_dt", sa.BigInteger, nullable=False),
        sa.Column("amount", sa.Numeric(18, 3), nullable=False),
        sa.Column("card_key", sa.Text),
        sa.Column("raw", postgresql.JSONB, nullable=False),
        sa.Column("card_transactions_last_hour", sa.Integer, nullable=False),
        sa.Column("fraud_probability", sa.Float(53), nullable=False),
        sa.Column("decision", sa.String(16), nullable=False),
        sa.Column("model_version", sa.String(16), sa.ForeignKey("model_versions.version"), nullable=False),
        sa.Column("scored_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("decision IN ('approve', 'review', 'block')", name="ck_transactions_decision"),
        sa.CheckConstraint("fraud_probability BETWEEN 0 AND 1", name="ck_transactions_probability"),
    )
    op.create_index("ix_transactions_card_key_dt", "transactions", ["card_key", "transaction_dt"])
    op.create_table(
        "reviews",
        sa.Column(
            "transaction_id", sa.BigInteger, sa.ForeignKey("transactions.transaction_id"),
            primary_key=True, autoincrement=False,
        ),
        sa.Column("expected_loss", sa.Float(53), nullable=False),
        sa.Column("outcome", sa.String(16)),
        sa.Column("note", sa.Text),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("outcome IN ('fraud', 'legitimate')", name="ck_reviews_outcome"),
        sa.CheckConstraint("(outcome IS NULL) = (resolved_at IS NULL)", name="ck_reviews_resolution"),
    )
    op.create_index(
        "ix_reviews_pending", "reviews", [sa.text("expected_loss DESC"), "transaction_id"],
        postgresql_where=sa.text("outcome IS NULL"),
    )


def downgrade():
    op.drop_table("reviews")
    op.drop_table("transactions")
    op.drop_table("model_versions")
