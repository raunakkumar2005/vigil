from time import monotonic

import pytest
from fastapi import HTTPException
from starlette.websockets import WebSocketDisconnect

from api.auth import ACCOUNT_FAILURES, CLIENT_FAILURES, LOGIN_WINDOW_SECONDS, LoginLimiter
from api.config import database_url
from tests.test_api import payload, score


def test_dashboard_authentication_and_roles(client):
    client.delete("/api/session").raise_for_status()
    assert client.get("/api/transactions").status_code == 401
    assert client.post("/v1/score", headers={"X-API-Key": "wrong"}, json=payload()).status_code == 401
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/live"):
            pass

    client.post("/api/session", json={"username": "analyst", "password": "test-analyst"}).raise_for_status()
    thresholds = {"review_at": 0.1, "block_at": 0.8}
    assert client.post("/api/policy/preview", json=thresholds).status_code == 403
    with client.websocket_connect("/api/live") as socket:
        assert socket.receive_json() == {"type": "refresh"}
        score(client)
        assert socket.receive_json() == {"type": "refresh"}

    client.post("/api/session", json={"username": "admin", "password": "test-admin"}).raise_for_status()
    result = client.post("/api/policy/preview", json={"review_at": 0, "block_at": 1}).json()
    assert result["counts"] == {"approve": 0, "review": 1, "block": 0}
    assert result["expected_cost"] == 5
    assert client.post("/api/policy/preview", json={"review_at": 0.8, "block_at": 0.1}).status_code == 422


def test_case_evidence_and_random_sample_keep_the_automated_decision(client):
    client.app.state.scoring.review_sample_rate = 1
    first = score(client, 2**53 + 1, 10_000, 20)
    second = client.post("/v1/score", json=payload(2**53 + 2, 10_001, 20)).json()
    score(client, 3, 10_001, 20)
    assert second["id"] == str(2**53 + 2)
    assert second["card_transactions_last_hour"] == 1
    detail_path = f"/api/transactions/{second['id']}"
    assert [item["id"] for item in client.get(f"{detail_path}/history").json()] == [first["id"]]
    detail = client.get(detail_path).json()
    assert detail["review"]["sampled"] is (second["decision"] != "review")
    assert all(reason["contribution"] > 0 for reason in detail["reasons"])
    client.post(f"/api/reviews/{second['id']}/resolve", json={"outcome": "legitimate", "note": "Verified"}).raise_for_status()
    reviewed = client.get(detail_path).json()
    assert reviewed["review"]["resolved_by"] == "analyst"
    assert reviewed["decision"] == second["decision"]


def test_replay_report_uses_aggregate_labels(client):
    model = client.get("/model").json()
    assert client.get("/api/performance").json()["replay"] is None
    report = {"rows": 2, "fraud_rows": 1, "fraud_caught": 1, "false_positives": 0,
              "pr_auc_average_precision": 1, "ece_15_bins": 0.1, "recall_at_1pct_fpr": 1,
              "total_fraud_cost": 5, "approve_all_cost": 100, "action_counts": {"approve": 1, "review": 1},
              "precision_recall": [[1, 0.5], [0, 1]]}
    client.put(f"/replay-reports/{model['version']}", json=report).raise_for_status()
    assert client.get("/api/performance").json()["replay"] == report


def test_repeated_login_failures_are_limited(client, monkeypatch):
    def login(password, username="admin"):
        return client.post("/api/session", json={"username": username, "password": password})

    assert [login("wrong").status_code for _ in range(CLIENT_FAILURES)] == [401] * CLIENT_FAILURES
    blocked = login("test-admin")
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) == LOGIN_WINDOW_SECONDS
    assert login("test-analyst", "analyst").status_code == 200  # The other account is unaffected.
    later = monotonic() + LOGIN_WINDOW_SECONDS
    monkeypatch.setattr("api.auth.monotonic", lambda: later)
    assert login("test-admin").status_code == 200


def test_account_limit_covers_many_clients():
    limiter = LoginLimiter()
    codes = []
    for number in range(ACCOUNT_FAILURES + 1):
        with pytest.raises(HTTPException) as error:
            limiter.verify("admin", f"client-{number}", "wrong", "right")
        codes.append(error.value.status_code)
    assert codes == [401] * ACCOUNT_FAILURES + [429]


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg"])
def test_hosted_database_urls_use_the_installed_driver(monkeypatch, scheme):
    monkeypatch.setenv("DATABASE_URL", f"{scheme}://user:pw@host/db?sslmode=require")
    assert database_url() == "postgresql+psycopg://user:pw@host/db?sslmode=require"
