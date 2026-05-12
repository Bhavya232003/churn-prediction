"""
Generate synthetic Olist-like CSV data for local development / demo.
Run:  .venv\\Scripts\\python generate_synthetic_data.py
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)
random.seed(42)

# â”€â”€ dimensions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
N_CUSTOMERS   = 12_000
N_ORDERS      = 32_000
N_SELLERS     = 800
N_PRODUCTS    = 3_000

STATES = ["SP","RJ","MG","RS","PR","SC","BA","GO","ES","PE",
          "CE","AM","MT","MS","PA","DF","PB","RN","AL","SE"]
_sw = [0.40,0.14,0.10,0.05,0.05,0.04,0.04,0.03,0.02,
       0.02,0.02,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.005,0.005]
STATE_WEIGHTS = [w / sum(_sw) for w in _sw]

CATEGORIES_EN = [
    "bed_bath_table","health_beauty","sports_leisure","furniture_decor",
    "computers_accessories","housewares","watches_gifts","telephony",
    "auto","toys","cool_stuff","garden_tools","baby","electronics",
    "fashion_bags_accessories","stationery","food_drink","perfumery",
    "art","books_general_interest",
]
_cw = [0.12,0.11,0.09,0.08,0.08,0.07,0.06,0.06,
       0.05,0.05,0.04,0.04,0.04,0.04,0.03,0.02,
       0.02,0.02,0.01,0.01]
CAT_WEIGHTS = [w / sum(_cw) for w in _cw]

PAYMENT_TYPES = ["credit_card","boleto","voucher","debit_card"]
PAY_WEIGHTS   = [0.75, 0.19, 0.04, 0.02]

ORDER_STATUSES_DELIVERED = ["delivered"] * 92 + ["canceled"] * 3 + ["shipped"] * 5

START_DATE = pd.Timestamp("2017-01-01")
END_DATE   = pd.Timestamp("2018-09-30")
DATE_RANGE_DAYS = (END_DATE - START_DATE).days


# â”€â”€ helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def rand_id(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_{i:06d}" for i in range(n)]

def rand_dates(n: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    offsets = RNG.integers(0, (end - start).days, size=n)
    minutes = RNG.integers(0, 1440, size=n)
    return pd.Series([start + pd.Timedelta(days=int(d), minutes=int(m))
                      for d, m in zip(offsets, minutes)])


# â”€â”€ customers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Generating customers â€¦")
customer_ids     = rand_id("cust", N_CUSTOMERS)
customer_unique  = rand_id("ucust", N_CUSTOMERS)
customer_states  = RNG.choice(STATES, size=N_CUSTOMERS, p=STATE_WEIGHTS)
customer_cities  = [f"city_{s}_{i%50}" for i, s in enumerate(customer_states)]
customer_zips    = RNG.integers(10000, 99999, size=N_CUSTOMERS)

customers_df = pd.DataFrame({
    "customer_id":          customer_ids,
    "customer_unique_id":   customer_unique,
    "customer_zip_code_prefix": customer_zips,
    "customer_city":        customer_cities,
    "customer_state":       customer_states,
})
customers_df.to_csv(RAW_DIR / "olist_customers_dataset.csv", index=False)
print(f"  â†’ {len(customers_df):,} customers")


# â”€â”€ products â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Generating products â€¦")
category_pt = [c.replace("_", " ") for c in CATEGORIES_EN]
prod_cats_pt = RNG.choice(category_pt, size=N_PRODUCTS, p=CAT_WEIGHTS)
products_df = pd.DataFrame({
    "product_id":                   rand_id("prod", N_PRODUCTS),
    "product_category_name":        prod_cats_pt,
    "product_name_lenght":          RNG.integers(20, 80, size=N_PRODUCTS),
    "product_description_lenght":   RNG.integers(100, 2000, size=N_PRODUCTS),
    "product_photos_qty":           RNG.integers(1, 6, size=N_PRODUCTS),
    "product_weight_g":             RNG.integers(100, 10000, size=N_PRODUCTS),
    "product_length_cm":            RNG.integers(10, 80, size=N_PRODUCTS),
    "product_height_cm":            RNG.integers(5, 40, size=N_PRODUCTS),
    "product_width_cm":             RNG.integers(10, 60, size=N_PRODUCTS),
})
products_df.to_csv(RAW_DIR / "olist_products_dataset.csv", index=False)

# category translation
trans_df = pd.DataFrame({
    "product_category_name":         category_pt,
    "product_category_name_english": CATEGORIES_EN,
})
trans_df.to_csv(RAW_DIR / "product_category_name_translation.csv", index=False)
print(f"  â†’ {len(products_df):,} products, {len(trans_df)} categories")


# â”€â”€ sellers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Generating sellers â€¦")
seller_ids = rand_id("seller", N_SELLERS)
sellers_df = pd.DataFrame({
    "seller_id":          seller_ids,
    "seller_zip_code_prefix": RNG.integers(10000, 99999, size=N_SELLERS),
    "seller_city":        [f"scity_{i%30}" for i in range(N_SELLERS)],
    "seller_state":       RNG.choice(STATES, size=N_SELLERS, p=STATE_WEIGHTS),
})
sellers_df.to_csv(RAW_DIR / "olist_sellers_dataset.csv", index=False)


# â”€â”€ orders â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Generating orders â€¦")
order_ids      = rand_id("order", N_ORDERS)
# Assign customers â€” allow some repeat customers (key for churn modelling)
n_unique_buyers = int(N_CUSTOMERS * 0.55)        # 55% ever buy
buyer_pool      = RNG.choice(customer_ids, size=n_unique_buyers, replace=False)

# Give some customers multiple orders (repeat buyers are the focus)
repeat_mask = RNG.random(n_unique_buyers) < 0.35  # 35% are repeat
repeat_buyers = buyer_pool[repeat_mask]

order_customer_ids = list(buyer_pool)             # 1 order each
# Add extra orders for repeat buyers
for cid in repeat_buyers:
    n_extra = int(RNG.integers(1, 4))
    order_customer_ids.extend([cid] * n_extra)

# Trim / pad to exactly N_ORDERS
order_customer_ids = order_customer_ids[:N_ORDERS]
while len(order_customer_ids) < N_ORDERS:
    order_customer_ids.append(RNG.choice(buyer_pool))

RNG.shuffle(order_customer_ids)

purchase_ts = rand_dates(N_ORDERS, START_DATE, END_DATE)
approved_ts = purchase_ts + pd.to_timedelta(RNG.integers(0, 48, size=N_ORDERS), unit="h")
delivery_ts = approved_ts + pd.to_timedelta(RNG.integers(3, 25, size=N_ORDERS), unit="d")
estimated_ts = approved_ts + pd.to_timedelta(RNG.integers(10, 35, size=N_ORDERS), unit="d")
statuses = RNG.choice(ORDER_STATUSES_DELIVERED, size=N_ORDERS)

orders_df = pd.DataFrame({
    "order_id":                          order_ids,
    "customer_id":                       order_customer_ids,
    "order_status":                      statuses,
    "order_purchase_timestamp":          purchase_ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
    "order_approved_at":                 approved_ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
    "order_delivered_carrier_date":      (approved_ts + pd.to_timedelta(RNG.integers(1,5,N_ORDERS),"d")).dt.strftime("%Y-%m-%d %H:%M:%S"),
    "order_delivered_customer_date":     delivery_ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
    "order_estimated_delivery_date":     estimated_ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
})
orders_df.to_csv(RAW_DIR / "olist_orders_dataset.csv", index=False)
print(f"  â†’ {len(orders_df):,} orders, {len(set(order_customer_ids)):,} unique buyers")


# â”€â”€ order items â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Generating order items â€¦")
product_ids_pool = products_df["product_id"].values
item_records = []
for oid in order_ids:
    n_items = int(RNG.choice([1, 2, 3, 4], p=[0.65, 0.22, 0.09, 0.04]))
    for seq in range(1, n_items + 1):
        price = float(RNG.lognormal(4.0, 0.8))
        price = round(min(max(price, 10.0), 2000.0), 2)
        freight = round(float(RNG.uniform(5, 60)), 2)
        item_records.append({
            "order_id":         oid,
            "order_item_id":    seq,
            "product_id":       RNG.choice(product_ids_pool),
            "seller_id":        RNG.choice(seller_ids),
            "shipping_limit_date": "",
            "price":            price,
            "freight_value":    freight,
        })

order_items_df = pd.DataFrame(item_records)
order_items_df.to_csv(RAW_DIR / "olist_order_items_dataset.csv", index=False)
print(f"  â†’ {len(order_items_df):,} items across {N_ORDERS:,} orders")


# â”€â”€ payments â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Generating payments â€¦")
payment_records = []
for oid in order_ids:
    ptype = RNG.choice(PAYMENT_TYPES, p=PAY_WEIGHTS)
    total_value = round(float(RNG.lognormal(4.2, 0.7)), 2)
    total_value = min(max(total_value, 15.0), 3000.0)
    installments = int(RNG.choice([1,2,3,4,6,8,10,12], p=[0.35,0.15,0.12,0.10,0.10,0.07,0.06,0.05]))
    payment_records.append({
        "order_id":             oid,
        "payment_sequential":   1,
        "payment_type":         ptype,
        "payment_installments": installments,
        "payment_value":        total_value,
    })

payments_df = pd.DataFrame(payment_records)
payments_df.to_csv(RAW_DIR / "olist_order_payments_dataset.csv", index=False)
print(f"  â†’ {len(payments_df):,} payments")


# â”€â”€ reviews â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Generating reviews â€¦")
reviews_mask = RNG.random(N_ORDERS) < 0.78   # 78% of orders have reviews
reviewed_orders = [oid for oid, m in zip(order_ids, reviews_mask) if m]
review_ids = rand_id("rev", len(reviewed_orders))
scores = RNG.choice([1,2,3,4,5], size=len(reviewed_orders), p=[0.05,0.05,0.10,0.25,0.55])

reviews_df = pd.DataFrame({
    "review_id":                  review_ids,
    "order_id":                   reviewed_orders,
    "review_score":               scores,
    "review_comment_title":       [""] * len(reviewed_orders),
    "review_comment_message":     [""] * len(reviewed_orders),
    "review_creation_date":       "",
    "review_answer_timestamp":    "",
})
reviews_df.to_csv(RAW_DIR / "olist_order_reviews_dataset.csv", index=False)
print(f"  â†’ {len(reviews_df):,} reviews")


# â”€â”€ geolocation (stub) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
geo_df = pd.DataFrame({
    "geolocation_zip_code_prefix": RNG.integers(10000, 99999, size=500),
    "geolocation_lat": RNG.uniform(-33, 5, size=500),
    "geolocation_lng": RNG.uniform(-73, -35, size=500),
    "geolocation_city": [f"city_{i}" for i in range(500)],
    "geolocation_state": RNG.choice(STATES, size=500, p=STATE_WEIGHTS),
})
geo_df.to_csv(RAW_DIR / "olist_geolocation_dataset.csv", index=False)

print("\nâœ… Synthetic Olist dataset generated in data/raw/")
print("   Files created:")
for f in sorted(RAW_DIR.glob("*.csv")):
    size_kb = f.stat().st_size // 1024
    print(f"   {f.name:<55} {size_kb:>6} KB")

