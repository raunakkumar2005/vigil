"""Replay held-out transactions through the API in time order.

    python -m simulator.replay --data-dir data --speed 600

Labels stay in this process. They are used only to report the realized result.
"""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from vigil.evaluation import CostPolicy, evaluate
from vigil.features import (
    AMOUNT, HISTORY_WINDOW_SECONDS, ID, IDENTITY_COLUMNS, TARGET, TIME, TRANSACTION_INPUTS,
)


def load_window(data_dir, first_dt, last_dt):
    """Read one time window in chunks so the full CSV never sits in memory."""
    data_dir = Path(data_dir)
    chunks = pd.read_csv(
        data_dir / "train_transaction.csv", usecols=list(TRANSACTION_INPUTS), chunksize=50_000
    )
    rows = pd.concat([chunk[chunk[TIME].between(first_dt, last_dt)] for chunk in chunks])
    identity = pd.read_csv(data_dir / "train_identity.csv", usecols=[ID, *IDENTITY_COLUMNS])
    rows = rows.merge(identity, on=ID, how="left", validate="one_to_one")
    return rows.sort_values([TIME, ID], ignore_index=True)


def to_payload(row):
    """Convert one row to JSON values, omitting the label and missing fields."""
    return {
        name: value.item() if isinstance(value, np.generic) else value
        for name, value in row.items()
        if name != TARGET and pd.notna(value)
    }


def post(client, payload, attempts=5):
    """Scoring is idempotent, so connection failures and 5xx responses are retried."""
    for attempt in range(attempts):
        try:
            response = client.post("/v1/score", json=payload)
            if response.status_code < 500:
                response.raise_for_status()
                return response.json()
            error = f"HTTP {response.status_code}"
        except httpx.TransportError as failure:
            error = repr(failure)
        if attempt < attempts - 1:
            time.sleep(2**attempt)
    raise RuntimeError(f"Scoring failed for transaction {payload[ID]}: {error}")


def replay(client, rows, first_dt, speed=0.0, progress_every=1000):
    """Send rows in order. Return the results for rows at or after first_dt.

    speed is dataset seconds per real second; 0 sends without waiting.
    """
    results = []
    started = time.monotonic()
    origin = rows[TIME].iloc[0] if len(rows) else 0
    for number, row in enumerate(rows.to_dict("records"), start=1):
        if speed:
            delay = (row[TIME] - origin) / speed - (time.monotonic() - started)
            if delay > 0:
                time.sleep(delay)
        scored = post(client, to_payload(row))
        if row[TIME] >= first_dt:
            results.append({
                "label": row[TARGET], "amount": row[AMOUNT],
                "probability": scored["fraud_probability"], "decision": scored["decision"],
                "model_version": scored["model_version"],
            })
        if number % progress_every == 0:
            print(f"{number}/{len(rows)} sent, TransactionDT {row[TIME]}", flush=True)
    return pd.DataFrame(results)


def summarize(results, model):
    """Measure the replay with the same evaluation code as the notebook."""
    if set(results["model_version"]) != {model["version"]}:
        return {"note": "Some rows were scored by another model version; metrics omitted.",
                "action_counts": dict(Counter(results["decision"]))}
    if results["label"].nunique() != 2:
        return {"note": "Metrics need both fraud and legitimate rows.",
                "action_counts": dict(Counter(results["decision"]))}
    costs = model["metrics"]["cost_assumptions"]
    policy = CostPolicy(costs["review_cost"], costs["legitimate_block_cost"])
    return evaluate(
        results["probability"].to_numpy(), results["label"].to_numpy(),
        results["amount"].to_numpy(), model["thresholds"], policy,
    )


def dashboard_report(results, summary):
    """Share aggregate labeled metrics while keeping individual labels in the simulator."""
    fraud = results["label"].eq(1)
    precision, recall, _ = precision_recall_curve(fraud, results["probability"])
    indices = np.linspace(0, len(recall) - 1, min(len(recall), 300), dtype=int)
    return {
        **summary,
        "fraud_caught": int((fraud & results["decision"].ne("approve")).sum()),
        "false_positives": int((~fraud & results["decision"].eq("block")).sum()),
        "precision_recall": np.column_stack((recall[indices], precision[indices])).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--speed", type=float, default=0.0,
                        help="dataset seconds per real second; 0 (default) sends without waiting")
    parser.add_argument("--limit", type=int, help="replay only the first N held-out transactions")
    args = parser.parse_args()
    if args.speed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--speed cannot be negative and --limit must be positive")

    api_key = os.getenv("VIGIL_API_KEY")
    if not api_key:
        parser.error("Set VIGIL_API_KEY to the scoring API key")
    with httpx.Client(base_url=args.api, timeout=30, headers={"X-API-Key": api_key}) as client:
        response = client.get("/model")
        response.raise_for_status()
        model = response.json()
        window = model["metrics"]["splits"]["test"]
        first_dt = window["first_transaction_dt"]
        # The preceding hour fills the card history, as it did in the notebook.
        rows = load_window(
            args.data_dir, first_dt - HISTORY_WINDOW_SECONDS, window["last_transaction_dt"]
        )
        warmup = int((rows[TIME] < first_dt).sum())
        if args.limit:
            rows = rows.iloc[:warmup + args.limit]
        print(f"Replaying {len(rows) - warmup} held-out transactions after {warmup} warm-up rows")
        results = replay(client, rows, first_dt, args.speed)
        if results.empty:
            raise SystemExit("No held-out transactions found in the dataset")
        summary = summarize(results, model)
        print(json.dumps({"replay": summary}, indent=2))
        if "note" not in summary:
            client.put(f"/replay-reports/{model['version']}", json=dashboard_report(results, summary)).raise_for_status()
        if len(results) == window["rows"]:
            print(json.dumps({"notebook": model["metrics"]["test_winner"]}, indent=2))


if __name__ == "__main__":
    main()
