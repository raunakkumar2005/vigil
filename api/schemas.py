"""Request and response bodies.

The request model is built from the shared feature lists, so the API accepts
exactly the raw fields the model was trained on.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, create_model, model_validator

from vigil.features import (
    AMOUNT, ID, IDENTITY_COLUMNS, INTEGER_CATEGORICAL, TIME, TRANSACTION_CATEGORICAL,
    TRANSACTION_NUMERIC,
)

Outcome = Literal["fraud", "legitimate"]
Decision = Literal["approve", "review", "block"]

# Bounded so that conversion to float32 cannot overflow.
Number = Annotated[float, Field(ge=-1e12, le=1e12, allow_inf_nan=False)]
Amount = Annotated[float, Field(ge=0, le=1e12, allow_inf_nan=False)]
Code = Annotated[int, Field(gt=-(2**53), lt=2**53)]
# PostgreSQL cannot store NUL characters.
Label = Annotated[str, Field(max_length=256, pattern=r"^[^\x00]*$")]

TransactionIn = create_model(
    "TransactionIn",
    # Unknown fields are rejected, which also keeps the fraud label out of scoring.
    __config__=ConfigDict(extra="forbid"),
    **{
        ID: (Annotated[int, Field(ge=0, lt=2**63)], ...),
        TIME: (Annotated[int, Field(ge=0, lt=2**53, description="Elapsed seconds")], ...),
        AMOUNT: (Amount, ...),
        **{name: (Number | None, None) for name in TRANSACTION_NUMERIC if name != AMOUNT},
        **{name: (Code | None, None) for name in INTEGER_CATEGORICAL},
        **{name: (Label | None, None) for name in (*TRANSACTION_CATEGORICAL, *IDENTITY_COLUMNS)},
    },
)


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


class IdentifiedTransaction(ORMModel):
    transaction_id: int

    @computed_field
    @property
    def id(self) -> str:
        # Browsers cannot represent every PostgreSQL bigint as a JSON number.
        return str(self.transaction_id)


class ScoreOut(IdentifiedTransaction):
    transaction_dt: int
    amount: float
    card_transactions_last_hour: int
    fraud_probability: float
    decision: Decision
    model_version: str
    scored_at: datetime


class ReviewOut(IdentifiedTransaction):
    expected_loss: float
    outcome: Outcome | None
    note: str | None
    created_at: datetime
    resolved_at: datetime | None
    sampled: bool
    resolved_by: str | None


class TransactionOut(ScoreOut):
    raw: dict
    review: ReviewOut | None
    reasons: list[dict]


class FeedOut(BaseModel):
    items: list[ScoreOut]
    counts: dict[Decision, int]
    pending: int


class ReviewCaseOut(ReviewOut):
    transaction: ScoreOut


class ReviewPage(BaseModel):
    total: int
    items: list[ReviewCaseOut]


class ReviewResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Outcome
    note: Annotated[str, Field(max_length=2000, pattern=r"^[^\x00]*$")] | None = None


class ModelOut(ORMModel):
    version: str
    model_family: str
    thresholds: dict
    metrics: dict
    first_loaded_at: datetime


Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PolicyBoundary = Annotated[float, Field(ge=0, le=1.0000000000000002, allow_inf_nan=False)]


class PolicyPreview(BaseModel):
    review_at: PolicyBoundary
    block_at: PolicyBoundary

    @model_validator(mode="after")
    def validate_order(self):
        if self.review_at > self.block_at:
            raise ValueError("Review threshold must not exceed block threshold")
        return self


class ReplayMetrics(BaseModel):
    rows: int = Field(gt=0)
    fraud_rows: int = Field(ge=0)
    fraud_caught: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    pr_auc_average_precision: Probability
    recall_at_1pct_fpr: Probability
    ece_15_bins: Probability
    total_fraud_cost: float = Field(ge=0, allow_inf_nan=False)
    approve_all_cost: float = Field(ge=0, allow_inf_nan=False)
    action_counts: dict[Decision, Annotated[int, Field(ge=0)]]
    precision_recall: list[tuple[Probability, Probability]] = Field(min_length=2, max_length=300)

    @model_validator(mode="after")
    def validate_counts(self):
        if (self.fraud_caught > self.fraud_rows or self.false_positives > self.rows - self.fraud_rows
                or sum(self.action_counts.values()) != self.rows):
            raise ValueError("Replay counts are inconsistent")
        return self
