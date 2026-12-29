"""Binary classification with an explicit, disjoint holdout by subject."""

from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def metrics(y, predictions):
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def paired_split(y, groups, seed, test_size):
    if groups is None or len(groups) != len(y) or pd.isna(groups).any():
        raise ValueError("Every recording needs a subject ID.")
    groups = np.asarray(groups)
    if groups.ndim != 1 or y.ndim != 1 or any(not str(item).strip() for item in groups):
        raise ValueError("Supply one label and one nonempty group ID per recording.")
    subjects = np.unique(groups)
    if len(subjects) < 4:
        raise ValueError("Evaluation requires at least four paired subjects.")
    if any(sorted(y[groups == subject]) != [0, 1] for subject in subjects):
        raise ValueError(
            "Each subject must have one recording of each condition (0 and 1)."
        )
    if not 0 < test_size < 1:
        raise ValueError("Test fraction must be between zero and one.")
    n_test = max(2, int(np.ceil(test_size * len(subjects))))
    if len(subjects) - n_test < 2:
        raise ValueError("Need at least two subjects in each split.")
    split = GroupShuffleSplit(n_splits=1, test_size=n_test, random_state=seed)
    return next(split.split(y, y, groups))


class MentalStateClassifier:
    """Fit on supplied rows only. Evaluation always requires complete subject pairs."""

    MODEL_TYPES: ClassVar = {
        "logistic": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "neural_network": MLPClassifier,
        "svm": SVC,
    }

    def __init__(self, model_type="logistic", random_state=42):
        if model_type not in self.MODEL_TYPES:
            raise ValueError(f"Unknown model type {model_type}.")
        self.model_type, self.random_state = model_type, random_state
        options = {"max_iter": 2000} if model_type == "neural_network" else {}
        estimator = self.MODEL_TYPES[model_type](random_state=random_state, **options)
        self.pipeline = Pipeline(
            [("scaler", StandardScaler()), ("classifier", estimator)]
        )

    def fit(self, X, y):
        if sorted(np.unique(y)) != [0, 1]:
            raise ValueError("Training requires both binary labels, 0 and 1.")
        if {"subject_id", "label", "condition"} & set(X.columns):
            raise ValueError("Exclude identifiers and labels from the features.")
        self.pipeline.fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        if not hasattr(self.pipeline, "predict_proba"):
            raise ValueError("This estimator does not produce probability scores.")
        return self.pipeline.predict_proba(X)

    def evaluate(self, X, y):
        return metrics(y, self.predict(X))

    def train_and_evaluate(self, X, y, *, groups, test_size=0.25):
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError("Supply one label per feature row.")
        train, test = paired_split(y, groups, self.random_state, test_size)
        self.fit(X.iloc[train], y[train])
        dummy = DummyClassifier(strategy="most_frequent").fit(X.iloc[train], y[train])
        self.baseline_ = dummy.predict(X.iloc[test])
        self.baseline_metrics_ = metrics(y[test], self.baseline_)
        self.train_indices_, self.test_indices_ = train, test
        return self.evaluate(X.iloc[test], y[test])
