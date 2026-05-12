"""Customer segmentation module.

Two complementary approaches:
1. Rule-based (RFM thresholds) — interpretable, business-friendly labels
2. K-Means clustering — data-driven, discovers natural groupings in the data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SEGMENT_LABELS = {
    (True, True): "High-Value Active",
    (True, False): "Dormant High Risk",
    (False, True): "Frequent Engaged",
    (False, False): "Mid-Value Watchlist",
}

# Human-readable labels for K-Means clusters (assigned after sorting by value)
KMEANS_LABELS = ["Champions", "Loyal Customers", "At-Risk", "Lost Customers"]


def build_customer_segments(
    latest_snapshot: pd.DataFrame,
    processed_dir: Path,
    n_clusters: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Assign segment labels (rule-based) and K-Means clusters.
    Returns (segmented_customers_df, segment_summary_df, kmeans_summary_df).
    """
    df = latest_snapshot.copy()

    # ── Rule-based segmentation (existing, interpretable) ─────────────────────
    spend_threshold = df["total_spend"].quantile(0.67)
    df["is_high_value"] = df["total_spend"] >= spend_threshold
    df["is_active"]     = df["days_since_last_purchase"] <= 90

    df["segment_label"] = df.apply(
        lambda row: SEGMENT_LABELS[(row["is_high_value"], row["is_active"])], axis=1
    )

    churn_prob = df.get("churn_probability", pd.Series(np.zeros(len(df)), index=df.index))
    df["revenue_at_risk"] = df["avg_spend"] * churn_prob

    segment_summary = (
        df.groupby("segment_label")
        .agg(
            customers=("customer_unique_id", "count"),
            avg_spend=("total_spend", "mean"),
            churn_probability_mean=("churn_probability", "mean"),
            churn_rate=("churn_flag", lambda x: x.dropna().mean() if x.dropna().shape[0] > 0 else np.nan),
            revenue_at_risk=("revenue_at_risk", "sum"),
        )
        .reset_index()
    )

    # ── K-Means clustering on RFM features ────────────────────────────────────
    rfm_cols = ["days_since_last_purchase", "total_orders", "total_spend"]
    kmeans_summary = pd.DataFrame()

    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        rfm = df[rfm_cols].copy()
        rfm = rfm.fillna(rfm.median())

        scaler = StandardScaler()
        rfm_scaled = scaler.fit_transform(rfm)

        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df["kmeans_cluster"] = km.fit_predict(rfm_scaled)

        # Sort clusters by avg total_spend descending so cluster 0 = best customers
        cluster_avg_spend = (
            df.groupby("kmeans_cluster")["total_spend"].mean()
            .sort_values(ascending=False)
        )
        rank_map = {old: new for new, old in enumerate(cluster_avg_spend.index)}
        df["kmeans_cluster"] = df["kmeans_cluster"].map(rank_map)
        df["kmeans_label"] = df["kmeans_cluster"].map(
            {i: lbl for i, lbl in enumerate(KMEANS_LABELS[:n_clusters])}
        )

        kmeans_summary = (
            df.groupby("kmeans_label")
            .agg(
                customers=("customer_unique_id", "count"),
                avg_recency=("days_since_last_purchase", "mean"),
                avg_frequency=("total_orders", "mean"),
                avg_monetary=("total_spend", "mean"),
                churn_probability_mean=("churn_probability", "mean"),
                revenue_at_risk=("revenue_at_risk", "sum"),
            )
            .reset_index()
            .sort_values("avg_monetary", ascending=False)
            .reset_index(drop=True)
        )

        # Save K-Means results
        processed_dir = Path(processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True)
        kmeans_summary.to_csv(processed_dir / "kmeans_summary.csv", index=False)
        df[["customer_unique_id", "kmeans_cluster", "kmeans_label"]].to_csv(
            processed_dir / "kmeans_assignments.csv", index=False
        )

    except Exception as e:
        print(f"K-Means segmentation failed: {e}. Skipping.")
        df["kmeans_cluster"] = -1
        df["kmeans_label"] = "Unknown"

    return df, segment_summary, kmeans_summary
