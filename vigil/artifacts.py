"""Save and load the winning scorer with its API-facing contract."""

import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vigil.evaluation import decide
from vigil.features import (
    AMOUNT, CATEGORICAL_FEATURES, HISTORY_FEATURE, HISTORY_WINDOW_SECONDS, NUMERIC_FEATURES, TIME,
    build_features,
)
from vigil.modeling import calibrate, predict_raw


MODEL_FILES = {
    "logistic_regression": "model.joblib",
    "lightgbm": "model.txt",
    "pytorch_embeddings": "model.pt",
}
MODEL_DEPENDENCIES = {
    "logistic_regression": (),
    "lightgbm": ("lightgbm",),
    "pytorch_embeddings": ("torch",),
}

REASON_LABELS = {
    AMOUNT: "Transaction amount",
    HISTORY_FEATURE: "Card activity in the previous hour",
    "P_emaildomain": "Purchaser email domain",
    "R_emaildomain": "Recipient email domain",
    "DeviceType": "Device type",
    "DeviceInfo": "Device information",
    "card4": "Card network",
    "card6": "Card type",
}


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_artifacts(directory, name, model, preprocessor, calibration, thresholds, metrics):
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    model_file = MODEL_FILES[name]
    model_path = destination / model_file
    if name == "lightgbm":
        model.save_model(str(model_path))
    elif name == "pytorch_embeddings":
        import torch

        torch.save(model.state_dict(), model_path)
    else:
        joblib.dump(model, model_path)
    joblib.dump(preprocessor, destination / "preprocessing.joblib")
    _write_json(destination / "calibration.json", calibration)
    _write_json(destination / "thresholds.json", thresholds)
    _write_json(destination / "features.json", {
        "numeric": list(NUMERIC_FEATURES),
        "categorical": list(CATEGORICAL_FEATURES),
        "required_raw_fields": [TIME, AMOUNT],
        "history_window_seconds": HISTORY_WINDOW_SECONDS,
    })
    _write_json(destination / "metrics.json", metrics)
    dependencies = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", *MODEL_DEPENDENCIES[name])
    _write_json(destination / "manifest.json", {
        "artifact_version": 1,
        "model_family": name,
        "model_file": model_file,
        "dependency_versions": {dependency: version(dependency) for dependency in dependencies},
    })


class ArtifactScorer:
    """Load a trusted export and score a chronological stream of raw rows."""

    def __init__(self, directory):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["artifact_version"] != 1:
            raise ValueError("Unsupported Vigil artifact version")
        self.name = manifest["model_family"]
        model_path = directory / MODEL_FILES[self.name]
        self.preprocessor = joblib.load(directory / "preprocessing.joblib")
        self.calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
        self.thresholds = json.loads((directory / "thresholds.json").read_text(encoding="utf-8"))
        if self.name == "lightgbm":
            from lightgbm import Booster

            self.model = Booster(model_file=str(model_path))
        elif self.name == "pytorch_embeddings":
            import torch

            from vigil.network import EmbeddingNetwork

            self.model = EmbeddingNetwork(self.preprocessor.cardinalities, len(NUMERIC_FEATURES))
            self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
            self.model.eval()
        else:
            self.model = joblib.load(model_path)

    def score(self, rows: pd.DataFrame, history, *, explain=False) -> pd.DataFrame:
        if rows.empty:
            return pd.DataFrame(
                {"fraud_probability": np.array([], dtype=float), "decision": np.array([], dtype=str)},
                index=rows.index,
            )
        encoded = self.preprocessor.transform(build_features(rows, history))
        raw = predict_raw(self.name, self.model, self.preprocessor, encoded)
        probability = calibrate(raw, self.calibration)
        scores = pd.DataFrame(
            {"fraud_probability": probability, "decision": decide(probability, self.thresholds)},
            index=rows.index,
        )
        if explain:
            scores["reasons"] = self.risk_reasons(encoded, len(rows))
        return scores

    def risk_reasons(self, encoded, count):
        if self.name != "lightgbm":
            return [[] for _ in range(count)]
        # LightGBM returns TreeSHAP contributions in raw model log-odds.
        contributions = self.model.predict(encoded.tree_matrix(), pred_contrib=True, num_threads=2)
        features = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
        return [sorted(
            ({"label": REASON_LABELS[name], "contribution": float(value)}
             for name, value in zip(features, row) if name in REASON_LABELS and value > 0),
            key=lambda reason: -reason["contribution"],
        )[:3] for row in contributions]
