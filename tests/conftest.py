"""Fixtures: a small synthetic model bundle and a disposable PostgreSQL database."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from api.config import Settings, database_url
from api.main import create_app
from vigil.artifacts import export_artifacts
from vigil.evaluation import CostPolicy
from vigil.features import AMOUNT, ID, TARGET, TIME, CardHistory, build_features
from vigil.modeling import Preprocessor, fit_lightgbm

DEFAULT_URL = "postgresql+psycopg://vigil:vigil@127.0.0.1:5432/vigil_test"
TEST_START = 50_000


def make_rows(count, seed, start=0, span=40_000, first_id=1):
    """Synthetic rows: high amounts are usually fraud. A few cards repeat often."""
    rng = np.random.default_rng(seed)
    amount = rng.uniform(1, 500, count).round(3)
    return pd.DataFrame({
        ID: np.arange(first_id, first_id + count),
        TARGET: (rng.random(count) < np.where(amount > 350, 0.8, 0.05)).astype(int),
        TIME: np.sort(rng.integers(start, start + span, count)),
        AMOUNT: amount,
        "card1": rng.integers(1000, 1005, count),
        "card2": np.where(rng.random(count) < 0.3, np.nan, 111.0),
        "C1": rng.integers(0, 9, count).astype(float),
        "ProductCD": rng.choice(["W", "C"], count),
        "DeviceType": rng.choice(np.array(["mobile", None], dtype=object), count),
    })


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    directory = tmp_path_factory.mktemp("bundle")
    rows = make_rows(2000, seed=1)
    features = build_features(rows, CardHistory())
    preprocessor = Preprocessor().fit(features)
    model = fit_lightgbm(preprocessor.transform(features), rows[TARGET], seed=1, threads=1)
    metrics = {
        "cost_assumptions": CostPolicy().assumptions(),
        "splits": {"test": {"first_transaction_dt": TEST_START, "last_transaction_dt": 99_999}},
    }
    export_artifacts(
        directory, "lightgbm", model, preprocessor, {"slope": 1.0, "intercept": 0.0},
        {"review_at": 0.1, "block_at": 0.8}, metrics,
    )
    return directory


@pytest.fixture(scope="session")
def test_database():
    url = os.environ.get("TEST_DATABASE_URL", DEFAULT_URL)
    # These tests erase all rows, so refuse anything that is not a test database.
    if not (make_url(url).database or "").endswith("_test"):
        pytest.exit("TEST_DATABASE_URL must name a database ending in _test", returncode=2)
    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = url
    try:
        url = database_url()
        config = Config(str(Path(__file__).parents[1] / "alembic.ini"))
        command.upgrade(config, "head")
        command.check(config)  # Fails if the models and migrations disagree.
    finally:
        if previous is None:
            del os.environ["DATABASE_URL"]
        else:
            os.environ["DATABASE_URL"] = previous
    return url


@pytest.fixture
def client(bundle, test_database):
    engine = create_engine(test_database)
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE dashboard_sessions, replay_reports, reviews, transactions, model_versions"))
    engine.dispose()
    settings = Settings(test_database, bundle, analyst_password="test-analyst", admin_password="test-admin",
                        api_key="test-key", secure_cookie=False, review_sample_rate=0)
    with TestClient(create_app(settings), headers={"X-API-Key": "test-key"}) as client:
        client.post("/session", json={"username": "analyst", "password": "test-analyst"}).raise_for_status()
        yield client
