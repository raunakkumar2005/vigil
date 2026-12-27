"""PostgreSQL tables."""

from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, Numeric, String,
    Text, func, text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class ModelVersion(Base):
    """An artifact bundle that has served traffic, identified by its content hash."""

    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(String(16), primary_key=True)
    model_family: Mapped[str] = mapped_column(String(64))
    thresholds: Mapped[dict] = mapped_column(JSONB)
    metrics: Mapped[dict] = mapped_column(JSONB)
    first_loaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Transaction(Base):
    """A scored transaction: the raw input and the immutable automated decision."""

    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("decision IN ('approve', 'review', 'block')", name="ck_transactions_decision"),
        CheckConstraint("fraud_probability BETWEEN 0 AND 1", name="ck_transactions_probability"),
        # Serves the card history count.
        Index("ix_transactions_card_key_dt", "card_key", "transaction_dt"),
        Index("ix_transactions_scored_id", "scored_at", "transaction_id"),
    )

    transaction_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    transaction_dt: Mapped[int] = mapped_column(BigInteger)
    amount: Mapped[Decimal] = mapped_column(Numeric(18, 3))
    card_key: Mapped[str | None] = mapped_column(Text)
    raw: Mapped[dict] = mapped_column(JSONB)
    card_transactions_last_hour: Mapped[int] = mapped_column(Integer)
    fraud_probability: Mapped[float] = mapped_column(Float(53))
    decision: Mapped[str] = mapped_column(String(16))
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"))
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    reasons: Mapped[list] = mapped_column(JSONB, server_default=text("'[]'"))

    review: Mapped["Review | None"] = relationship(back_populates="transaction")


class Review(Base):
    """A review case. It is pending until an outcome is recorded."""

    __tablename__ = "reviews"
    __table_args__ = (
        CheckConstraint("outcome IN ('fraud', 'legitimate')", name="ck_reviews_outcome"),
        CheckConstraint(
            "(outcome IS NULL) = (resolved_at IS NULL)", name="ck_reviews_resolution"
        ),
        # Serves the pending queue in priority order.
        Index(
            "ix_reviews_pending", text("expected_loss DESC"), "transaction_id",
            postgresql_where=text("outcome IS NULL"),
        ),
        Index("ix_reviews_resolved_at", "resolved_at", postgresql_where=text("resolved_at IS NOT NULL")),
    )

    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("transactions.transaction_id"), primary_key=True, autoincrement=False
    )
    expected_loss: Mapped[float] = mapped_column(Float(53))
    outcome: Mapped[str | None] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sampled: Mapped[bool] = mapped_column(server_default=text("false"))
    resolved_by: Mapped[str | None] = mapped_column(String(32))

    transaction: Mapped[Transaction] = relationship(back_populates="review")


class DashboardSession(Base):
    __tablename__ = "dashboard_sessions"

    token_digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(32))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class ReplayReport(Base):
    __tablename__ = "replay_reports"

    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"), primary_key=True)
    metrics: Mapped[dict] = mapped_column(JSONB)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
