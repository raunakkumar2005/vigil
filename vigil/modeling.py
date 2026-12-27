"""Train-only preprocessing and the three model adapters."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from vigil.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class EncodedFeatures:
    numeric: np.ndarray
    scaled: np.ndarray
    categories: np.ndarray

    def tree_matrix(self):
        return np.hstack((self.numeric, self.categories.astype(np.float32)))


class Preprocessor:
    """IDs 0 and 1 represent missing and rare/unseen categories respectively."""

    def __init__(self, max_categories=2048, min_frequency=5):
        self.max_categories = max_categories
        self.min_frequency = min_frequency

    def fit(self, features):
        self.vocabularies = {}
        for name in CATEGORICAL_FEATURES:
            counts = features[name].value_counts()
            retained = counts[counts >= self.min_frequency].head(self.max_categories)
            self.vocabularies[name] = {
                value: index for index, value in enumerate(retained.index, start=2)
            }
        self.cardinalities = [len(vocab) + 2 for vocab in self.vocabularies.values()]
        category_ids = [np.arange(size, dtype=np.int32) for size in self.cardinalities]
        self.one_hot = OneHotEncoder(categories=category_ids, dtype=np.float32)
        self.one_hot.fit(np.zeros((1, len(category_ids)), dtype=np.int32))
        self.medians = features[list(NUMERIC_FEATURES)].median().fillna(0).to_numpy(
            dtype=np.float32
        )
        numeric = features[list(NUMERIC_FEATURES)].to_numpy(dtype=np.float32, copy=True)
        self.scaler = StandardScaler().fit(self._impute(numeric))
        return self

    def _impute(self, numeric):
        return np.where(np.isnan(numeric), self.medians, numeric)

    def transform(self, features):
        numeric = features[list(NUMERIC_FEATURES)].to_numpy(dtype=np.float32, copy=True)
        categories = np.empty((len(features), len(CATEGORICAL_FEATURES)), dtype=np.int32)
        for index, name in enumerate(CATEGORICAL_FEATURES):
            # Plain lookups avoid rebuilding the vocabulary as a Series on every request.
            vocabulary = self.vocabularies[name]
            categories[:, index] = [
                0 if value is pd.NA else vocabulary.get(value, 1) for value in features[name]
            ]
        scaled = self.scaler.transform(self._impute(numeric))
        np.clip(scaled, -10.0, 10.0, out=scaled)
        return EncodedFeatures(numeric, scaled, categories)

    def linear_matrix(self, encoded):
        return sparse.hstack(
            (sparse.csr_matrix(encoded.scaled), self.one_hot.transform(encoded.categories)),
            format="csr",
            dtype=np.float32,
        )


def fit_logistic(preprocessor, encoded, labels, seed):
    model = LogisticRegression(solver="saga", max_iter=200, tol=0.002, random_state=seed)
    return model.fit(preprocessor.linear_matrix(encoded), labels)


def fit_lightgbm(encoded, labels, seed, threads):
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        n_jobs=threads,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    feature_names = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    model.fit(
        encoded.tree_matrix(),
        labels,
        feature_name=feature_names,
        categorical_feature=list(CATEGORICAL_FEATURES),
    )
    return model.booster_


def predict_raw(name, model, preprocessor, encoded):
    if name == "logistic_regression":
        return model.predict_proba(preprocessor.linear_matrix(encoded))[:, 1]
    if name == "lightgbm":
        return model.predict(encoded.tree_matrix(), num_threads=2)
    if name == "pytorch_embeddings":
        from vigil.network import predict_network

        return predict_network(model, encoded.scaled, encoded.categories)
    raise ValueError(f"Unknown model family: {name}")


def _log_odds(probability):
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


def fit_calibrator(probability, labels):
    model = LogisticRegression(C=1e6).fit(_log_odds(probability).reshape(-1, 1), labels)
    return {"slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}


def calibrate(probability, parameters):
    return expit(parameters["slope"] * _log_odds(probability) + parameters["intercept"])
