from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

CUSTOMERS_FILE = RAW_DATA_DIR / "olist_customers_dataset.csv"
ORDERS_FILE = RAW_DATA_DIR / "olist_orders_dataset.csv"
ORDER_ITEMS_FILE = RAW_DATA_DIR / "olist_order_items_dataset.csv"
ORDER_PAYMENTS_FILE = RAW_DATA_DIR / "olist_order_payments_dataset.csv"
PRODUCTS_FILE = RAW_DATA_DIR / "olist_products_dataset.csv"
CATEGORY_TRANSLATION_FILE = RAW_DATA_DIR / "product_category_name_translation.csv"
REVIEWS_FILE = RAW_DATA_DIR / "olist_order_reviews_dataset.csv"
SELLERS_FILE = RAW_DATA_DIR / "olist_sellers_dataset.csv"
GEOLOCATION_FILE = RAW_DATA_DIR / "olist_geolocation_dataset.csv"
