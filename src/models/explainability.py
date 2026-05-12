"""Model explainability: SHAP and permutation importance."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.models.train import model_input


def explain_model(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    latest_snapshot: pd.DataFrame,
    processed_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute permutation importance and SHAP feature importance.
    Returns (permutation_importance_df, shap_importance_df).
    """
    import shap

    # Permutation importance
    perm_result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )

    feature_names = list(X_test.columns)
    perm_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": perm_result.importances_mean,
            "importance_std": perm_result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    # SHAP importance using a sample of latest snapshot
    try:
        sample = latest_snapshot.sample(n=min(500, len(latest_snapshot)), random_state=42)
        X_sample = model_input(sample)

        # Use TreeExplainer if possible, else KernelExplainer
        classifier = pipeline.named_steps["classifier"]
        preprocessor = pipeline.named_steps["preprocessor"]
        X_sample_transformed = preprocessor.transform(X_sample)

        try:
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_sample_transformed)
        except Exception:
            explainer = shap.LinearExplainer(classifier, X_sample_transformed)
            shap_values = explainer.shap_values(X_sample_transformed)

        # Handle every possible SHAP output shape:
        # list of arrays  → binary classification (old shap)
        # 3-D ndarray     → (samples, features, classes) new shap
        # 2-D ndarray     → (samples, features)
        if isinstance(shap_values, list):
            sv = np.array(shap_values)          # (classes, samples, features)
            shap_matrix = np.abs(sv[-1])        # positive class
        elif isinstance(shap_values, np.ndarray):
            if shap_values.ndim == 3:           # (samples, features, classes)
                shap_matrix = np.abs(shap_values[:, :, -1])
            else:
                shap_matrix = np.abs(shap_values)
        else:
            shap_matrix = np.abs(np.array(shap_values))

        # Map transformed feature names back
        try:
            transformed_feature_names = (
                list(preprocessor.transformers_[0][1].get_feature_names_out())
                + list(preprocessor.transformers_[1][1].get_feature_names_out())
            )
        except Exception:
            transformed_feature_names = [f"feature_{i}" for i in range(shap_matrix.shape[1])]

        mean_abs_shap = shap_matrix.mean(axis=0)
        shap_df = pd.DataFrame(
            {
                "feature": transformed_feature_names[: len(mean_abs_shap)],
                "mean_abs_shap": mean_abs_shap,
            }
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    except Exception as e:
        print(f"SHAP computation failed with {type(e).__name__}: {e}. Falling back to permutation importance.")
        shap_df = perm_df.rename(columns={"importance_mean": "mean_abs_shap"}).drop(columns=["importance_std"])

    return perm_df, shap_df
