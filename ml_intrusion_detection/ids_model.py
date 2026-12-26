from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


DROP_COLUMNS = {
    "flow id", "source ip", "src ip", "destination ip", "dst ip",
    "timestamp", "simillarhttp", "similarhttp"
}


def clean_frame(frame: pd.DataFrame, target_column: str | None = None):
    """Normalize column names, remove identifiers, and retain numeric features."""
    data = frame.copy()
    data.columns = [str(c).strip() for c in data.columns]
    data = data.loc[:, ~data.columns.duplicated()]
    data = data.replace([np.inf, -np.inf], np.nan)

    drop = [c for c in data.columns if c.strip().lower() in DROP_COLUMNS]
    if drop:
        data = data.drop(columns=drop)

    if target_column and target_column in data.columns:
        y = data[target_column].astype(str).str.strip()
        X = data.drop(columns=[target_column])
    else:
        y = None
        X = data

    # CIC-IDS exports sometimes contain whitespace or non-numeric values.
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.dropna(axis=1, how="all")
    if X.empty:
        raise ValueError("No usable numeric feature columns were found.")

    return X, y


@dataclass
class TrainingResult:
    model: Any
    feature_columns: list[str]
    labels: list[str]
    metrics: dict
    report: str
    matrix: list[list[int]]


def train_model(frame: pd.DataFrame, target_column: str = "Label") -> TrainingResult:
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")

    X, y = clean_frame(frame, target_column)
    if y is None or y.nunique() < 2:
        raise ValueError("Training data must contain at least two classes.")

    # Remove rows with missing labels.
    valid = y.notna() & (y.astype(str).str.len() > 0)
    X, y = X.loc[valid], y.loc[valid]
    if len(X) < 20:
        raise ValueError("Please provide at least 20 labeled rows.")

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    class_counts = pd.Series(y_encoded).value_counts()
    stratify = y_encoded if class_counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.25, random_state=42, stratify=stratify
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipeline, list(X.columns))
    ])

    model = Pipeline([
        ("preprocess", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=160, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    names = [str(x) for x in encoder.classes_]
    report = classification_report(
        y_test, predictions, labels=list(range(len(names))),
        target_names=names, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=list(range(len(names)))).tolist()

    # Keep the label encoder with the pipeline for future predictions.
    model.label_encoder_ = encoder
    return TrainingResult(model, list(X.columns), names, metrics, report, matrix)


def predict_frame(model, feature_columns: list[str], frame: pd.DataFrame) -> pd.DataFrame:
    X, _ = clean_frame(frame)
    missing = [c for c in feature_columns if c not in X.columns]
    if missing:
        raise ValueError("Input file is missing required feature columns: " + ", ".join(missing[:10]))
    X = X[feature_columns]
    encoded = model.predict(X)
    labels = model.label_encoder_.inverse_transform(encoded.astype(int))
    result = frame.copy()
    result["Predicted_Label"] = labels
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        result["Confidence"] = probabilities.max(axis=1).round(4)
    return result
