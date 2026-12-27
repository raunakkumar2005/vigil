"""Point-in-time features shared by training and transaction scoring."""

from collections import Counter, deque

import numpy as np
import pandas as pd


TIME = "TransactionDT"
AMOUNT = "TransactionAmt"
ID = "TransactionID"
TARGET = "isFraud"
HISTORY_WINDOW_SECONDS = 3600
HISTORY_FEATURE = "card_transactions_last_hour"

CARD_KEY = ("card1", "card2", "card3", "card5")
INTEGER_CATEGORICAL = (*CARD_KEY, "addr1", "addr2")
TRANSACTION_CATEGORICAL = (
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "M4",
)
IDENTITY_COLUMNS = ("DeviceType", "DeviceInfo", "id_30", "id_31", "id_33")
CATEGORICAL_FEATURES = (
    *INTEGER_CATEGORICAL, *TRANSACTION_CATEGORICAL, *IDENTITY_COLUMNS,
)
TRANSACTION_NUMERIC = (
    AMOUNT, "dist1", "dist2", "C1", "C2", "C5", "C6", "C8", "C9", "C10",
    "C11", "C12", "C13", "C14", "D1", "D2", "D3", "D4", "D10", "D15",
)
NUMERIC_FEATURES = (*TRANSACTION_NUMERIC, HISTORY_FEATURE)
TRANSACTION_INPUTS = (
    ID, TARGET, TIME, *TRANSACTION_NUMERIC, *INTEGER_CATEGORICAL,
    *TRANSACTION_CATEGORICAL,
)


class CardHistory:
    """Count earlier observations in [timestamp - 3600, timestamp).

    Feed transactions in nondecreasing time order. Same-second observations
    remain pending until time advances, including across separate calls.
    Instantiate one history per chronological stream.
    """

    def __init__(self):
        self.timestamp = None
        self._pending = Counter()
        self._buckets = deque()
        self._counts = Counter()

    def count_and_observe(self, timestamp, card_key):
        if self.timestamp is not None and timestamp < self.timestamp:
            raise ValueError("Card history received an out-of-order transaction")
        if timestamp != self.timestamp:
            if self._pending:
                self._buckets.append((self.timestamp, self._pending))
                self._counts.update(self._pending)
                self._pending = Counter()
            self.timestamp = timestamp
            cutoff = timestamp - HISTORY_WINDOW_SECONDS
            while self._buckets and self._buckets[0][0] < cutoff:
                _, expired = self._buckets.popleft()
                self._counts.subtract(expired)
                for key in expired:
                    if self._counts[key] == 0:
                        del self._counts[key]
        if card_key is None:
            return 0
        self._pending[card_key] += 1
        return self._counts[card_key]


def _optional_column(rows, name):
    return rows[name] if name in rows else pd.Series(np.nan, index=rows.index)


def build_features(rows: pd.DataFrame, history: CardHistory) -> pd.DataFrame:
    """Transform chronological raw rows, advancing history without labels."""
    timestamps = pd.to_numeric(rows[TIME], errors="raise").to_numpy(dtype=np.float64)
    if (
        not np.isfinite(timestamps).all()
        or (timestamps != np.floor(timestamps)).any()
        or (timestamps < 0).any()
        or (timestamps >= 2**53).any()
    ):
        raise ValueError("TransactionDT must contain nonnegative integer seconds")
    times = timestamps.astype(np.int64)
    if times.size and (
        (times[1:] < times[:-1]).any()
        or (history.timestamp is not None and times[0] < history.timestamp)
    ):
        raise ValueError("Transactions must be in nondecreasing TransactionDT order")

    amounts = pd.to_numeric(rows[AMOUNT], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("TransactionAmt must contain finite nonnegative amounts")

    features = {}
    for name in TRANSACTION_NUMERIC:
        values = pd.to_numeric(_optional_column(rows, name), errors="coerce")
        features[name] = values.replace([np.inf, -np.inf], np.nan).astype("float32")
    for name in CATEGORICAL_FEATURES:
        values = _optional_column(rows, name)
        if name in INTEGER_CATEGORICAL:
            numbers = pd.to_numeric(values, errors="coerce")
            valid = numbers.between(-(2**53), 2**53) & numbers.mod(1).eq(0)
            values = numbers.where(valid).astype("Int64")
        features[name] = values.astype("string").replace("", pd.NA)

    card_parts = [features[name].fillna("").to_numpy() for name in CARD_KEY]
    features[HISTORY_FEATURE] = np.fromiter(
        (
            history.count_and_observe(int(timestamp), parts if parts[0] else None)
            for timestamp, parts in zip(times, zip(*card_parts))
        ),
        dtype=np.float32,
        count=len(rows),
    )
    return pd.DataFrame(features, index=rows.index)[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]]
