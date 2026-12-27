import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from simulator.replay import to_payload
from tests.conftest import make_rows
from vigil.artifacts import ArtifactScorer
from vigil.features import AMOUNT, ID, TIME, CardHistory


def payload(transaction_id=1, dt=10_000, amount=20.0, **fields):
    return {ID: transaction_id, TIME: dt, AMOUNT: amount, "card1": 1000, **fields}


def score(client, *args, **fields):
    response = client.post("/transactions/score", json=payload(*args, **fields))
    assert response.status_code == 201, response.text
    return response.json()


def add_reviews(client, wanted=2):
    """Send synthetic traffic until enough cases reach the review queue."""
    for row in make_rows(200, seed=3).to_dict("records"):
        client.post("/transactions/score", json=to_payload(row)).raise_for_status()
        page = client.get("/reviews").json()
        if page["total"] >= wanted:
            return page["items"]
    pytest.fail("Synthetic traffic produced too few review cases")


def test_online_scores_match_offline_batch(client, bundle):
    rows = make_rows(150, seed=2)
    offline = ArtifactScorer(bundle).score(rows, CardHistory())
    online = []
    for row in rows.to_dict("records"):
        response = client.post("/transactions/score", json=to_payload(row))
        assert response.status_code == 201, response.text
        online.append(response.json())
    np.testing.assert_allclose(
        [item["fraud_probability"] for item in online], offline["fraud_probability"], rtol=1e-12
    )
    assert [item["decision"] for item in online] == offline["decision"].tolist()
    assert {item["decision"] for item in online} == {"approve", "review", "block"}
    assert max(item["card_transactions_last_hour"] for item in online) > 1
    reviewed = sum(item["decision"] == "review" for item in online)
    assert client.get("/reviews").json()["total"] == reviewed


def test_history_window_and_late_arrival(client):
    def count(*args, **fields):
        return score(client, *args, **fields)["card_transactions_last_hour"]

    assert count(1, 10_000) == 0
    assert count(2, 10_000) == 0  # The same second is excluded.
    assert count(3, 13_600) == 2  # The window's lower bound is inclusive.
    assert count(4, 13_601) == 1
    assert count(5, 13_601, card1=2000) == 0
    assert count(6, 10_001) == 2  # A late arrival sees only earlier transactions.
    assert count(7, 13_602, card1=None) == 0


def test_repeat_returns_stored_result_and_conflict_is_rejected(client):
    first = score(client, 1, C1=0.1)
    repeat = client.post("/transactions/score", json=payload(1, C1=0.1))
    assert repeat.status_code == 200 and repeat.json() == first
    assert client.post("/transactions/score", json=payload(1, amount=21)).status_code == 409


def test_concurrent_requests(client):
    def send(body):
        return client.post("/transactions/score", json=body)

    with ThreadPoolExecutor(8) as pool:
        same = list(pool.map(send, [payload(1)] * 8))
        burst = list(pool.map(send, [payload(i, 10_000 + i) for i in range(2, 22)]))
    assert sorted(r.status_code for r in same) == [200] * 7 + [201]
    assert len({r.text for r in same}) == 1
    assert {r.status_code for r in burst} == {201}


@pytest.mark.parametrize("change", [
    {"isFraud": 1}, {TIME: -1}, {TIME: 1.5}, {AMOUNT: -1}, {AMOUNT: None}, {AMOUNT: 1e300},
    {AMOUNT: float("nan")}, {"card1": 1.5}, {"DeviceInfo": "a\x00b"},
])
def test_invalid_transactions(client, change):
    response = client.post("/transactions/score", content=json.dumps({**payload(), **change}))
    assert response.status_code == 422
    assert client.get("/transactions/1").status_code == 404


def test_review_lifecycle(client):
    cases = add_reviews(client)
    assert cases == sorted(cases, key=lambda case: -case["expected_loss"])
    top = cases[0]
    expected = top["transaction"]["fraud_probability"] * top["transaction"]["amount"]
    assert top["expected_loss"] == pytest.approx(expected)

    url = f"/reviews/{top['transaction_id']}/resolve"
    assert client.post(url, json={"outcome": "maybe"}).status_code == 422
    with ThreadPoolExecutor(4) as pool:
        codes = list(pool.map(
            lambda _: client.post(url, json={"outcome": "fraud", "note": "Card stolen"}).status_code,
            range(4),
        ))
    assert sorted(codes) == [200, 409, 409, 409]

    assert client.get("/reviews").json()["total"] == len(cases) - 1
    resolved = client.get("/reviews", params={"status": "resolved"}).json()["items"]
    assert [case["transaction_id"] for case in resolved] == [top["transaction_id"]]
    detail = client.get(f"/transactions/{top['transaction_id']}").json()
    assert detail["decision"] == "review"  # The automated decision is never rewritten.
    assert detail["review"]["outcome"] == "fraud" and detail["review"]["note"] == "Card stolen"
    assert client.post("/reviews/999999/resolve", json={"outcome": "fraud"}).status_code == 404


def test_health_and_model(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model").json()["thresholds"] == {"review_at": 0.1, "block_at": 0.8}
