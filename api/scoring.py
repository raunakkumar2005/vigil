"""Score a transaction against the card history stored in PostgreSQL."""

import hashlib
import json
from random import random
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError

from api.models import ModelVersion, Review, Transaction
from vigil.artifacts import ArtifactScorer
from vigil.features import AMOUNT, HISTORY_WINDOW_SECONDS, ID, TIME


class PayloadConflict(Exception):
    """A transaction ID was reused with different contents."""


class DatabaseHistory:
    """The CardHistory interface for one transaction, backed by stored transactions.

    Counts the same window as CardHistory, [timestamp - 3600, timestamp). It is
    shared by all API workers, survives restarts and tolerates late arrivals.
    """

    timestamp = None  # Late arrivals are valid, so there is no ordering floor.

    def __init__(self, session):
        self.session = session
        self.card_key = None
        self.count = 0

    def count_and_observe(self, timestamp, card_key):
        if card_key is None:
            return 0
        self.card_key = "|".join(card_key)
        # Concurrent transactions on one card wait here until the earlier one commits.
        # The count must be a separate statement so its snapshot sees that commit.
        self.session.execute(
            select(func.pg_advisory_xact_lock(func.hashtextextended(self.card_key, 0)))
        )
        self.count = self.session.scalar(
            select(func.count()).select_from(Transaction).where(
                Transaction.card_key == self.card_key,
                Transaction.transaction_dt >= timestamp - HISTORY_WINDOW_SECONDS,
                Transaction.transaction_dt < timestamp,
            )
        )
        return self.count


def bundle_version(directory):
    """Hash the files that determine a score and decision."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    for name in (manifest["model_file"], "preprocessing.joblib", "calibration.json", "thresholds.json"):
        digest.update(hashlib.sha256((directory / name).read_bytes()).digest())
    return digest.hexdigest()[:12]


class ScoringService:
    def __init__(self, artifact_dir, review_sample_rate=0.01):
        if not 0 <= review_sample_rate <= 1:
            raise ValueError("VIGIL_REVIEW_SAMPLE_RATE must be in [0, 1]")
        self.review_sample_rate = review_sample_rate
        self.scorer = ArtifactScorer(artifact_dir)
        self.version = bundle_version(artifact_dir)
        self.metrics = json.loads((Path(artifact_dir) / "metrics.json").read_text(encoding="utf-8"))

    def register(self, session):
        """Record the loaded model so every stored score can reference it."""
        session.execute(
            insert(ModelVersion).values(
                version=self.version,
                model_family=self.scorer.name,
                thresholds=self.scorer.thresholds,
                metrics=self.metrics,
            ).on_conflict_do_nothing()
        )
        session.commit()

    def score(self, session, payload):
        """Score and store a transaction. Return (transaction, newly_created).

        Repeating a request returns the stored result, so clients can retry safely.
        """
        stored = self._stored(session, payload)
        if stored:
            return stored, False

        history = DatabaseHistory(session)
        result = self.scorer.score(pd.DataFrame([payload]), history, explain=True).iloc[0]
        probability = float(result["fraud_probability"])
        transaction = Transaction(
            transaction_id=payload[ID],
            transaction_dt=payload[TIME],
            amount=payload[AMOUNT],
            card_key=history.card_key,
            raw=payload,
            card_transactions_last_hour=history.count,
            fraud_probability=probability,
            decision=str(result["decision"]),
            model_version=self.version,
            reasons=result["reasons"],
        )
        sampled = transaction.decision != "review" and random() < self.review_sample_rate
        if transaction.decision == "review" or sampled:
            transaction.review = Review(expected_loss=probability * payload[AMOUNT], sampled=sampled)
        session.add(transaction)
        try:
            session.commit()
        except IntegrityError:
            # A concurrent request with the same ID may have committed first.
            session.rollback()
            stored = self._stored(session, payload)
            if stored is None:
                raise
            return stored, False
        return transaction, True

    @staticmethod
    def _stored(session, payload):
        stored = session.get(Transaction, payload[ID])
        if stored and stored.raw != payload:
            raise PayloadConflict
        return stored
