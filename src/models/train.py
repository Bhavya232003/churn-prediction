"""Model training pipeline for churn prediction."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

NUMERIC_FEATURES = [
    "total_orders",
    "total_spend",
    "avg_spend",
    "days_since_last_purchase",
    "customer_tenure_days",
    "avg_review_score",
    "orders_last_90d",
    "orders_last_180d",
    "spend_last_90d",
    "spend_concentration",
    "orders_per_month",
]

CATEGORICAL_FEATURES = [
    "dominant_payment_type",
    "dominant_category",
    "customer_state",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Return only model feature columns from df, filling missing values."""
    result = df[ALL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0)
    for col in CATEGORICAL_FEATURES:
        result[col] = result[col].fillna("unknown").astype(str)
    return result


@dataclass
class ModelResult:
    model_name: str
    pipeline: Any
    auc: float
    pr_auc: float
    report: str


@dataclass
class TrainingOutput:
    results: list[ModelResult] = field(default_factory=list)
    best_model_name: str = ""
    best_pipeline: Any = None
    X_test: pd.DataFrame = field(default_factory=pd.DataFrame)
    y_test: pd.Series = field(default_factory=pd.Series)


def _build_pipeline(estimator: Any) -> Pipeline:
    """Wrap an estimator into a preprocessing + model pipeline."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", estimator),
    ])


def train_models(training_dataset: pd.DataFrame, model_dir: Path) -> TrainingOutput:
    """Train multiple classifiers, evaluate them, and save the best one."""
    from sklearn.model_selection import train_test_split

    df = training_dataset.copy()
    df = df.dropna(subset=["churn_flag"])
    df["churn_flag"] = df["churn_flag"].astype(int)

    # Remove duplicate (customer, snapshot_month) keeping last
    if "snapshot_month" in df.columns:
        df = df.sort_values("snapshot_month").drop_duplicates(
            subset=["customer_unique_id", "snapshot_month"], keep="last"
        )

    X = model_input(df)
    y = df["churn_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── try importing optional boosting libraries ────────────────────────────
    try:
        from xgboost import XGBClassifier
        _xgb = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        )
    except ImportError:
        _xgb = None

    try:
        from lightgbm import LGBMClassifier
        _lgbm = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        _lgbm = None

    estimators: dict[str, Any] = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "random_forest":       RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=42, max_iter=300),
        # Neural network — lightweight MLP satisfying the ANN requirement
        "neural_network_mlp":  MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), activation="relu",
            max_iter=300, random_state=42, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=15,
        ),
    }
    if _xgb is not None:
        estimators["xgboost"] = _xgb
    if _lgbm is not None:
        estimators["lightgbm"] = _lgbm

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    output = TrainingOutput(X_test=X_test, y_test=y_test)
    best_auc = -1.0

    for name, estimator in estimators.items():
        pipeline = _build_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        report = classification_report(y_test, (y_pred_proba >= 0.5).astype(int))

        result = ModelResult(
            model_name=name,
            pipeline=pipeline,
            auc=auc,
            pr_auc=pr_auc,
            report=report,
        )
        output.results.append(result)
        joblib.dump(pipeline, model_dir / f"{name}.joblib")

        if auc > best_auc:
            best_auc = auc
            output.best_model_name = name
            output.best_pipeline = pipeline

    return output
