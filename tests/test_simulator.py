import httpx
import pandas as pd
import pytest

from simulator.replay import load_window, post, replay, summarize
from tests.conftest import TEST_START, make_rows
from vigil.artifacts import ArtifactScorer
from vigil.evaluation import CostPolicy, evaluate
from vigil.features import (
    AMOUNT, ID, IDENTITY_COLUMNS, TARGET, TIME, TRANSACTION_INPUTS, CardHistory,
)


def test_replay_reproduces_offline_metrics(client, bundle, tmp_path):
    rows = make_rows(200, seed=4, start=TEST_START - 8_000, span=16_000)
    # Written out of order to check that the simulator sorts by time.
    shuffled = rows.sample(frac=1, random_state=0)
    shuffled.reindex(columns=list(TRANSACTION_INPUTS)).to_csv(
        tmp_path / "train_transaction.csv", index=False
    )
    shuffled.dropna(subset="DeviceType").reindex(columns=[ID, *IDENTITY_COLUMNS]).to_csv(
        tmp_path / "train_identity.csv", index=False
    )

    window = load_window(tmp_path, TEST_START - 3600, 99_999)
    assert window[TIME].is_monotonic_increasing
    assert TEST_START - 3600 <= window[TIME].min() < TEST_START
    model = client.get("/model").json()
    results = replay(client, window, TEST_START)

    offline = ArtifactScorer(bundle).score(rows, CardHistory())
    held_out = rows[TIME] >= TEST_START
    assert len(results) == held_out.sum()
    expected = evaluate(
        offline.loc[held_out, "fraud_probability"], rows.loc[held_out, TARGET].to_numpy(),
        rows.loc[held_out, AMOUNT].to_numpy(), model["thresholds"], CostPolicy(),
    )
    summary = summarize(results, model)
    assert summary.pop("action_counts") == expected.pop("action_counts")
    assert summary == pytest.approx(expected)


def test_summary_without_both_classes():
    results = pd.DataFrame({"label": [0], "decision": ["approve"], "model_version": ["a"]})
    assert summarize(results, {"version": "a"})["action_counts"] == {"approve": 1}


def test_post_retries_server_errors_only(monkeypatch):
    monkeypatch.setattr("simulator.replay.time.sleep", lambda seconds: None)
    codes = iter([503, 200, 409])
    transport = httpx.MockTransport(lambda request: httpx.Response(next(codes), json={}))
    with httpx.Client(transport=transport, base_url="http://test") as client:
        assert post(client, {ID: 1}) == {}
        with pytest.raises(httpx.HTTPStatusError):
            post(client, {ID: 1})
