from __future__ import annotations

import pandas as pd

from config import (
    CATEGORY_TRANSLATION_FILE,
    CUSTOMERS_FILE,
    MODEL_DIR,
    ORDERS_FILE,
    ORDER_ITEMS_FILE,
    ORDER_PAYMENTS_FILE,
    PRODUCTS_FILE,
    PROCESSED_DATA_DIR,
    REVIEWS_FILE,
)
from src.data.loader import load_olist_data
from src.features.build_features import (
    build_category_sales, build_customer_features,
    build_monthly_sales, build_quarterly_sales,
    build_order_level_dataset,
)
from src.models.explainability import explain_model
from src.models.segmentation import build_customer_segments
from src.models.train import model_input, train_models


def main() -> None:
    file_map = {
        "customers": CUSTOMERS_FILE,
        "orders": ORDERS_FILE,
        "order_items": ORDER_ITEMS_FILE,
        "payments": ORDER_PAYMENTS_FILE,
        "products": PRODUCTS_FILE,
        "category_translation": CATEGORY_TRANSLATION_FILE,
        "reviews": REVIEWS_FILE,
    }

    datasets = load_olist_data(file_map)
    order_level = build_order_level_dataset(datasets)
    training_dataset, latest_snapshot, cohort_summary = build_customer_features(order_level)
    monthly_sales = build_monthly_sales(order_level)
    category_sales = build_category_sales(order_level)

    training = train_models(training_dataset, MODEL_DIR)
    latest_snapshot = latest_snapshot.copy()
    latest_snapshot["churn_probability"] = training.best_pipeline.predict_proba(model_input(latest_snapshot))[:, 1]

    segmented_customers, segment_summary, kmeans_summary = build_customer_segments(latest_snapshot, PROCESSED_DATA_DIR)
    permutation_importance_df, shap_importance_df = explain_model(
        training.best_pipeline,
        training.X_test,
        training.y_test,
        segmented_customers,
        PROCESSED_DATA_DIR,
    )

    quarterly_sales = build_quarterly_sales(order_level)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    order_level.to_csv(PROCESSED_DATA_DIR / "order_level.csv", index=False)
    training_dataset.to_csv(PROCESSED_DATA_DIR / "customer_features_training.csv", index=False)
    segmented_customers.to_csv(PROCESSED_DATA_DIR / "customer_features_latest_snapshot.csv", index=False)
    segmented_customers.to_csv(PROCESSED_DATA_DIR / "customer_segments.csv", index=False)
    monthly_sales.to_csv(PROCESSED_DATA_DIR / "monthly_sales.csv", index=False)
    quarterly_sales.to_csv(PROCESSED_DATA_DIR / "quarterly_sales.csv", index=False)
    category_sales.to_csv(PROCESSED_DATA_DIR / "category_sales.csv", index=False)
    cohort_summary.to_csv(PROCESSED_DATA_DIR / "cohort_summary.csv", index=False)
    segment_summary.to_csv(PROCESSED_DATA_DIR / "segment_summary.csv", index=False)
    if not kmeans_summary.empty:
        kmeans_summary.to_csv(PROCESSED_DATA_DIR / "kmeans_summary.csv", index=False)
    permutation_importance_df.to_csv(PROCESSED_DATA_DIR / "feature_importance_permutation.csv", index=False)
    shap_importance_df.to_csv(PROCESSED_DATA_DIR / "feature_importance_shap.csv", index=False)

    model_summary = pd.DataFrame([
        {
            "model_name": result.model_name,
            "roc_auc": result.auc,
            "pr_auc": result.pr_auc,
            "classification_report": result.report,
        }
        for result in training.results
    ])
    model_summary.to_csv(PROCESSED_DATA_DIR / "model_summary.csv", index=False)

    print("Processed files saved in data/processed/")
    print(f"Training rows: {len(training_dataset):,}")
    print(f"Latest snapshot customers: {len(segmented_customers):,}")
    print(f"Training churn rate: {training_dataset['churn_flag'].mean() * 100:.2f}%")
    print(f"Latest revenue at risk: {segmented_customers['revenue_at_risk'].sum():,.2f}")
    print(f"Best model: {training.best_model_name}")
    print("\nModel comparison:")
    for result in training.results:
        print(f"- {result.model_name}: ROC-AUC = {result.auc:.4f}, PR-AUC = {result.pr_auc:.4f}")
        print(result.report)


if __name__ == "__main__":
    main()
