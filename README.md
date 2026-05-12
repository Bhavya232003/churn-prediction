# 🛒 Customer Churn Prediction & Sales Dashboard

A machine learning project that predicts customer churn using the **Olist Brazilian E-Commerce** dataset. Includes a fully interactive **Streamlit dashboard** for churn analysis, customer segmentation, SHAP explainability, and sales insights.

---

## ✨ Features

- **Churn Prediction** — Multiple ML models (XGBoost, LightGBM, Random Forest, Logistic Regression, Neural Network, HistGradientBoosting)
- **Customer Segmentation** — K-Means clustering with business-friendly labels
- **SHAP Explainability** — Feature importance via SHAP and permutation importance
- **Sales Dashboard** — Monthly and category-level sales trends
- **Cohort Analysis** — Repeat customer cohort definitions to avoid target leakage

---

## 📁 Project Structure

```
CHURN PREDICTION/
├── app.py                          # Streamlit dashboard
├── main.py                         # Full pipeline runner
├── config.py                       # Configuration settings
├── generate_synthetic_data.py      # Synthetic data generator
├── download_data.py                # Dataset download helper
├── requirements.txt
├── src/
│   ├── data/                       # Data loading & preprocessing
│   ├── features/                   # Feature engineering
│   └── models/                     # Model training & evaluation
├── models/                         # Saved trained models (.joblib)
└── data/
    ├── raw/                        # Raw Olist CSV files (not included)
    └── processed/                  # Generated outputs (not included)
```

---

## 📦 Dataset

Download the **Olist Brazilian E-Commerce** dataset from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place the following files inside `data/raw/`:

- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_products_dataset.csv`
- `product_category_name_translation.csv`
- `olist_order_reviews_dataset.csv`

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Bhavya232003/churn-prediction.git
cd churn-prediction
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the raw dataset files
Place the Olist CSV files inside `data/raw/` (see Dataset section above).

### 5. Run the pipeline
```bash
python main.py
```

### 6. Launch the dashboard
```bash
streamlit run app.py
```

---

## 🤖 Models Included

| Model | File |
|---|---|
| XGBoost | `models/xgboost.joblib` |
| LightGBM | `models/lightgbm.joblib` |
| Random Forest | `models/random_forest.joblib` *(large, not in repo — run `main.py` to regenerate)* |
| Logistic Regression | `models/logistic_regression.joblib` |
| Neural Network (MLP) | `models/neural_network_mlp.joblib` |
| Hist Gradient Boosting | `models/hist_gradient_boosting.joblib` |

> ⚠️ `random_forest.joblib` exceeds GitHub's 100 MB file limit and is excluded. Run `python main.py` to regenerate it locally.

---

## 📊 Cohort Definition

Customers are included in the churn cohort only if they:
- Have at least **3 lifetime delivered orders**
- Have at least **2 delivered orders** in the last 180 days before the snapshot
- Were **active within the last 90 days** before the snapshot
- Have at least **90 days of customer history**

A customer is labeled as **churned** if they place no delivered order in the next 90 days after the snapshot.

---

## 🛠️ Tech Stack

- **Python** — Core language
- **Streamlit** — Interactive dashboard
- **scikit-learn** — ML models and preprocessing
- **XGBoost / LightGBM** — Gradient boosting
- **SHAP** — Model explainability
- **Pandas / NumPy** — Data manipulation
- **Plotly** — Interactive visualizations

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
