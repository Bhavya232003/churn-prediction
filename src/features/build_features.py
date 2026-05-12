"""Feature engineering for Olist churn prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_order_level_dataset(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge all Olist tables into a single order-level DataFrame."""
    orders = datasets["orders"].copy()
    order_items = datasets["order_items"].copy()
    payments = datasets["payments"].copy()
    products = datasets["products"].copy()
    category_translation = datasets["category_translation"].copy()
    customers = datasets["customers"].copy()
    reviews = datasets["reviews"].copy()

    # Parse dates
    date_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in date_cols:
        if col in orders.columns:
            orders[col] = pd.to_datetime(orders[col], errors="coerce")

    # Aggregate payments per order
    payments_agg = (
        payments.groupby("order_id")
        .agg(
            payment_value=("payment_value", "sum"),
            dominant_payment_type=("payment_type", lambda x: x.mode().iloc[0] if len(x) > 0 else "unknown"),
            installments=("payment_installments", "max"),
        )
        .reset_index()
    )

    # Aggregate items per order
    products = products.merge(
        category_translation[["product_category_name", "product_category_name_english"]],
        on="product_category_name",
        how="left",
    )
    products["category_english"] = products["product_category_name_english"].fillna(
        products["product_category_name"].fillna("unknown")
    )

    items_agg = (
        order_items.merge(products[["product_id", "category_english"]], on="product_id", how="left")
        .groupby("order_id")
        .agg(
            item_count=("order_item_id", "count"),
            primary_category=("category_english", lambda x: x.mode().iloc[0] if len(x) > 0 else "unknown"),
            avg_item_price=("price", "mean"),
        )
        .reset_index()
    )

    # Aggregate reviews
    reviews_agg = (
        reviews.groupby("order_id")
        .agg(avg_review_score=("review_score", "mean"))
        .reset_index()
    )

    # Merge everything
    df = (
        orders[orders["order_status"] == "delivered"]
        .merge(customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="left")
        .merge(payments_agg, on="order_id", how="left")
        .merge(items_agg, on="order_id", how="left")
        .merge(reviews_agg, on="order_id", how="left")
    )

    df["order_year_month"] = df["order_purchase_timestamp"].dt.to_period("M")
    return df


def build_customer_features(
    order_level: pd.DataFrame,
    snapshot_col: str = "order_purchase_timestamp",
    churn_gap_days: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build customer-level RFM + churn features.
    Returns (training_dataset, latest_snapshot_df, cohort_summary).
    """
    df = order_level.copy()
    df = df.dropna(subset=[snapshot_col, "customer_unique_id"])

    # Define snapshots: use end of each month as a snapshot
    df["snapshot_month"] = df[snapshot_col].dt.to_period("M")
    all_months = sorted(df["snapshot_month"].unique())

    if len(all_months) < 2:
        raise ValueError("Not enough data months to build training snapshots.")

    # Use all months except last 2 as training snapshots; last month as latest
    training_months = all_months[:-2]
    latest_month = all_months[-1]

    records = []

    def _features_for_snapshot(sub: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
        """Build features for customers active before snapshot_date."""
        active = sub[sub[snapshot_col] < snapshot_date].copy()
        if active.empty:
            return pd.DataFrame()

        # Reference: 90-day and 180-day windows before snapshot
        window_90 = snapshot_date - pd.Timedelta(days=90)
        window_180 = snapshot_date - pd.Timedelta(days=180)

        agg = active.groupby("customer_unique_id").agg(
            total_orders=("order_id", "count"),
            total_spend=("payment_value", "sum"),
            avg_spend=("payment_value", "mean"),
            last_purchase=(snapshot_col, "max"),
            first_purchase=(snapshot_col, "min"),
            avg_review_score=("avg_review_score", "mean"),
            dominant_payment_type=("dominant_payment_type", lambda x: x.mode().iloc[0] if len(x) > 0 else "unknown"),
            dominant_category=("primary_category", lambda x: x.mode().iloc[0] if len(x) > 0 else "unknown"),
            customer_state=("customer_state", "first"),
        ).reset_index()

        agg["days_since_last_purchase"] = (snapshot_date - agg["last_purchase"]).dt.days
        agg["customer_tenure_days"] = (agg["last_purchase"] - agg["first_purchase"]).dt.days

        # Orders in last 90 and 180 days
        recent_90 = (
            active[active[snapshot_col] >= window_90]
            .groupby("customer_unique_id")["order_id"]
            .count()
            .rename("orders_last_90d")
        )
        recent_180 = (
            active[active[snapshot_col] >= window_180]
            .groupby("customer_unique_id")["order_id"]
            .count()
            .rename("orders_last_180d")
        )
        spend_90 = (
            active[active[snapshot_col] >= window_90]
            .groupby("customer_unique_id")["payment_value"]
            .sum()
            .rename("spend_last_90d")
        )

        agg = agg.merge(recent_90, on="customer_unique_id", how="left")
        agg = agg.merge(recent_180, on="customer_unique_id", how="left")
        agg = agg.merge(spend_90, on="customer_unique_id", how="left")
        agg["orders_last_90d"] = agg["orders_last_90d"].fillna(0)
        agg["orders_last_180d"] = agg["orders_last_180d"].fillna(0)
        agg["spend_last_90d"] = agg["spend_last_90d"].fillna(0)

        # Spend concentration index (last-90-day fraction)
        agg["spend_concentration"] = np.where(
            agg["total_spend"] > 0, agg["spend_last_90d"] / agg["total_spend"], 0
        )
        agg["orders_per_month"] = np.where(
            agg["customer_tenure_days"] > 0,
            agg["total_orders"] / (agg["customer_tenure_days"] / 30.5),
            agg["total_orders"],
        )
        agg["snapshot_date"] = snapshot_date
        # Only keep repeat customers (more than 1 order OR at least 1 order with a review)
        agg = agg[agg["total_orders"] >= 1]
        return agg

    for month in training_months:
        snap_date = month.to_timestamp("M") + pd.Timedelta(days=1)
        features = _features_for_snapshot(df, snap_date)
        if features.empty:
            continue

        # Build churn label: did this customer NOT purchase in the next `churn_gap_days`?
        future_end = snap_date + pd.Timedelta(days=churn_gap_days)
        future_orders = df[
            (df[snapshot_col] >= snap_date) & (df[snapshot_col] < future_end)
        ]["customer_unique_id"].unique()
        features["churn_flag"] = (~features["customer_unique_id"].isin(future_orders)).astype(int)
        features["snapshot_month"] = str(month)
        records.append(features)

    if not records:
        raise ValueError("No training records could be built. Check your data dates.")

    training_dataset = pd.concat(records, ignore_index=True)

    # Latest snapshot — use very last month
    latest_snap_date = latest_month.to_timestamp("M") + pd.Timedelta(days=1)
    latest_snapshot = _features_for_snapshot(df, latest_snap_date)
    if latest_snapshot.empty:
        # Fall back to full dataset up to now
        latest_snapshot = _features_for_snapshot(df, df[snapshot_col].max() + pd.Timedelta(days=1))
    latest_snapshot["churn_flag"] = np.nan
    latest_snapshot["snapshot_month"] = str(latest_month)

    # Cohort summary
    cohort_summary = (
        training_dataset.groupby("snapshot_month")
        .agg(
            customers=("customer_unique_id", "count"),
            churn_rate=("churn_flag", "mean"),
        )
        .reset_index()
        .rename(columns={"snapshot_month": "snapshot_date"})
    )

    return training_dataset, latest_snapshot, cohort_summary


def build_monthly_sales(order_level: pd.DataFrame) -> pd.DataFrame:
    """Aggregate delivered revenue by month."""
    df = order_level.copy()
    df["order_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    monthly = (
        df.groupby("order_month")
        .agg(
            monthly_revenue=("payment_value", "sum"),
            order_count=("order_id", "count"),
        )
        .reset_index()
        .sort_values("order_month")
    )
    return monthly


def build_category_sales(order_level: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue by product category."""
    df = order_level.copy()
    category = (
        df.groupby("primary_category")
        .agg(
            total_revenue=("payment_value", "sum"),
            order_count=("order_id", "count"),
            avg_review_score=("avg_review_score", "mean"),
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
        .dropna(subset=["primary_category"])
    )
    return category


def build_quarterly_sales(order_level: pd.DataFrame) -> pd.DataFrame:
    """Aggregate delivered revenue by quarter (Q1-Q4) for YoY comparison."""
    df = order_level.copy()
    df["order_quarter"] = df["order_purchase_timestamp"].dt.to_period("Q").astype(str)
    df["year"] = df["order_purchase_timestamp"].dt.year
    df["quarter"] = df["order_purchase_timestamp"].dt.quarter.map(
        {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}
    )

    quarterly = (
        df.groupby(["order_quarter", "year", "quarter"])
        .agg(
            quarterly_revenue=("payment_value", "sum"),
            order_count=("order_id", "count"),
            unique_customers=("customer_unique_id", "nunique"),
        )
        .reset_index()
        .sort_values("order_quarter")
        .reset_index(drop=True)
    )

    # Quarter-over-quarter growth
    quarterly["qoq_growth"] = quarterly["quarterly_revenue"].pct_change()
    return quarterly

