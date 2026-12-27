"""Chronological evaluation, calibration diagnostics, and cost policy."""

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve


def chronological_slices(timestamps, fractions):
    """Compute row-based cutoffs, moving timestamp ties to the later window."""
    times = np.asarray(timestamps)
    fractions = np.asarray(fractions)
    if (
        times.ndim != 1
        or not len(times)
        or (times[1:] < times[:-1]).any()
        or (np.diff(np.r_[0, fractions, 1]) <= 0).any()
    ):
        raise ValueError("Expected sorted timestamps and increasing split fractions")
    nominal = (len(times) * fractions).astype(int)
    boundaries = np.r_[0, np.searchsorted(times, times[nominal], side="left"), len(times)]
    if (np.diff(boundaries) == 0).any():
        raise ValueError("Timestamp ties or a small dataset produced an empty split")
    return tuple(slice(int(start), int(end)) for start, end in zip(boundaries, boundaries[1:]))


@dataclass(frozen=True)
class CostPolicy:
    review_cost: float = 5.0
    legitimate_block_cost: float = 25.0

    def action_costs(self, labels, amounts):
        fraud = np.asarray(labels, dtype=bool)
        return (
            np.where(fraud, amounts, 0.0),
            np.full(len(fraud), self.review_cost),
            np.where(fraud, 0.0, self.legitimate_block_cost),
        )

    def assumptions(self):
        return {
            **asdict(self),
            "approved_fraud_cost": "transaction_amount",
            "approved_legitimate_cost": 0.0,
            "blocked_fraud_cost": 0.0,
            "review_assumption": "All reviewed fraud is intercepted.",
        }


def choose_thresholds(probability, labels, amounts, policy):
    """Minimize empirical cost over all ordered pairs of score boundaries."""
    scores = np.asarray(probability, dtype=np.float64)
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    levels, starts = np.unique(sorted_scores, return_index=True)
    boundaries = np.r_[starts, len(scores)]
    approve, review, block = policy.action_costs(labels, amounts)

    def prefixes(cost):
        return np.r_[0.0, np.cumsum(cost[order], dtype=np.float64)][boundaries]

    approve_vs_review = prefixes(approve) - prefixes(review)
    review_vs_block = prefixes(review) - prefixes(block)
    # For each upper boundary j, the best lower boundary i is the minimum
    # approve-vs-review prefix at or before j. The all-block cost is constant.
    upper = int(np.argmin(np.minimum.accumulate(approve_vs_review) + review_vs_block))
    lower = int(np.argmin(approve_vs_review[:upper + 1]))
    cutoffs = np.r_[levels, np.nextafter(1.0, np.inf)]
    if len(levels):
        cutoffs[0] = 0.0
    return {"review_at": float(cutoffs[lower]), "block_at": float(cutoffs[upper])}


def decide(probability, thresholds):
    scores = np.asarray(probability)
    return np.where(
        scores >= thresholds["block_at"], "block",
        np.where(scores >= thresholds["review_at"], "review", "approve"),
    )


def expected_calibration_error(probability, labels, bins=15):
    scores = np.asarray(probability)
    bucket_ids = np.minimum((scores * bins).astype(int), bins - 1)
    observed = np.bincount(bucket_ids, weights=labels, minlength=bins)
    predicted = np.bincount(bucket_ids, weights=scores, minlength=bins)
    return float(np.abs(observed - predicted).sum() / len(scores))


def evaluate(probability, labels, amounts, thresholds, policy):
    if len(np.unique(labels)) != 2:
        raise ValueError("Both fraud and legitimate examples are required for evaluation")
    fpr, recall, _ = roc_curve(labels, probability, drop_intermediate=False)
    actions = decide(probability, thresholds)
    approve, review, block = policy.action_costs(labels, amounts)
    costs = np.select([actions == "approve", actions == "review"], [approve, review], default=block)
    return {
        "rows": len(actions),
        "fraud_rows": int(np.sum(labels)),
        "pr_auc_average_precision": float(average_precision_score(labels, probability)),
        "recall_at_1pct_fpr": float(recall[fpr <= 0.01].max()),
        "ece_15_bins": expected_calibration_error(probability, labels),
        "total_fraud_cost": float(costs.sum()),
        "approve_all_cost": float(approve.sum()),
        "action_counts": {action: int(np.sum(actions == action)) for action in ("approve", "review", "block")},
    }
