"""
Customer Churn Prediction & Sales Intelligence Dashboard
Single-page premium dark UI — no tabs, full glassmorphism design.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FILES = {
    "customers":    PROCESSED_DIR / "customer_features_latest_snapshot.csv",
    "monthly_sales":PROCESSED_DIR / "monthly_sales.csv",
    "quarterly_sales": PROCESSED_DIR / "quarterly_sales.csv",
    "category_sales":PROCESSED_DIR / "category_sales.csv",
    "segments":     PROCESSED_DIR / "segment_summary.csv",
    "cohort":       PROCESSED_DIR / "cohort_summary.csv",
    "shap":         PROCESSED_DIR / "feature_importance_shap.csv",
    "perm":         PROCESSED_DIR / "feature_importance_permutation.csv",
    "models":       PROCESSED_DIR / "model_summary.csv",
    "kmeans":       PROCESSED_DIR / "kmeans_summary.csv",
}

# ── colour palette ────────────────────────────────────────────────────────────
C = {
    "bg":          "#07090f",
    "surface":     "#0e1117",
    "card":        "#13171f",
    "card2":       "#181d28",
    "border":      "#1e2533",
    "border2":     "#252c3b",
    "text":        "#e8eaf0",
    "muted":       "#8b93a7",
    "accent":      "#6366f1",       # indigo
    "accent2":     "#8b5cf6",       # violet
    "green":       "#10b981",
    "yellow":      "#f59e0b",
    "orange":      "#f97316",
    "red":         "#ef4444",
    "blue":        "#60a5fa",
}

SEGMENT_COLORS = {
    "High-Value Active":   C["accent2"],
    "Frequent Engaged":    C["green"],
    "Dormant High Risk":   C["red"],
    "Mid-Value Watchlist": C["blue"],
}
RISK_COLORS = {
    "Low":      C["green"],
    "Moderate": C["yellow"],
    "High":     C["orange"],
    "Critical": C["red"],
}
RISK_BAND_RULES = {
    "Critical": "Immediate outreach & concierge recovery within 24 h.",
    "High":     "Run retention offers & personalized reactivation.",
    "Moderate": "Reminder campaigns & cross-sell nudges for 2–4 weeks.",
    "Low":      "Loyalty messaging, recommendations & review requests.",
}
SEGMENT_RULES = {
    "High-Value Active":   "Protect margin with premium benefits & service priority.",
    "Frequent Engaged":    "Drive repeat with bundles, subscriptions & replenishment.",
    "Dormant High Risk":   "Win-back campaigns with time-bound category offers.",
    "Mid-Value Watchlist": "Lightweight nudges, shipping offers & email journeys.",
}

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence | Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── reset & base ── */
*, *::before, *::after {{ box-sizing: border-box; }}
html, body, [class*="css"], .stApp {{
    font-family: 'Inter', sans-serif !important;
    background: {bg} !important;
    color: {text} !important;
}}
.main .block-container {{
    padding: 0 2.5rem 4rem 2.5rem !important;
    max-width: 1600px !important;
}}
section[data-testid="stSidebar"] {{
    background: {card} !important;
    border-right: 1px solid {border} !important;
}}
section[data-testid="stSidebar"] * {{ color: {text} !important; }}

/* ── hide streamlit chrome ── */
#MainMenu, footer, header {{ visibility: hidden; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="collapsedControl"] {{
    color: {muted} !important;
    background: {card} !important;
    border: 1px solid {border} !important;
    border-radius: 8px !important;
}}

/* ── hero banner ── */
.hero {{
    background: linear-gradient(135deg, #0f1320 0%, #13172a 40%, #1a1035 100%);
    border: 1px solid {border2};
    border-radius: 20px;
    padding: 2.8rem 3rem 2.2rem;
    margin: 1.5rem 0 2rem;
    position: relative;
    overflow: hidden;
}}
.hero::before {{
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 320px; height: 320px;
    background: radial-gradient(circle, rgba(99,102,241,0.18) 0%, transparent 70%);
    pointer-events: none;
}}
.hero::after {{
    content: '';
    position: absolute;
    bottom: -80px; left: 20%;
    width: 280px; height: 280px;
    background: radial-gradient(circle, rgba(139,92,246,0.12) 0%, transparent 70%);
    pointer-events: none;
}}
.hero-badge {{
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.72rem; font-weight: 600;
    color: #a5b4fc !important;
    letter-spacing: 0.08em; text-transform: uppercase;
    margin-bottom: 1rem;
}}
.hero h1 {{
    font-size: 2.7rem !important; font-weight: 800 !important;
    background: linear-gradient(135deg, #e8eaf0 0%, #a5b4fc 60%, #c4b5fd 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15 !important; margin: 0 0 0.6rem !important;
    color: transparent !important;
}}
.hero p {{
    color: {muted} !important;
    font-size: 1rem !important;
    margin: 0 !important;
    max-width: 620px;
}}

/* ── KPI cards ── */
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}}
.kpi-card {{
    background: {card};
    border: 1px solid {border};
    border-radius: 16px;
    padding: 1.3rem 1.4rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, border-color 0.2s;
}}
.kpi-card:hover {{
    transform: translateY(-3px);
    border-color: {border2};
}}
.kpi-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 16px 16px 0 0;
    background: var(--accent-color, {accent});
}}
.kpi-label {{
    font-size: 0.72rem; font-weight: 600;
    letter-spacing: 0.07em; text-transform: uppercase;
    color: {muted} !important; margin-bottom: 0.5rem;
}}
.kpi-value {{
    font-size: 2rem; font-weight: 800;
    color: {text} !important; line-height: 1;
    margin-bottom: 0.25rem;
}}
.kpi-sub {{
    font-size: 0.75rem; color: {muted} !important;
}}

/* ── section headings ── */
.section-head {{
    display: flex; align-items: center; gap: 10px;
    margin: 2.5rem 0 1.2rem;
}}
.section-head .dot {{
    width: 10px; height: 10px;
    border-radius: 50%;
    background: linear-gradient(135deg, {accent}, {accent2});
    flex-shrink: 0;
}}
.section-head h2 {{
    font-size: 1.15rem !important; font-weight: 700 !important;
    color: {text} !important; margin: 0 !important;
}}
.section-head span.badge {{
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.25);
    color: #a5b4fc !important;
    font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.06em; text-transform: uppercase;
    border-radius: 12px; padding: 2px 10px;
}}
.divider {{
    border: none;
    border-top: 1px solid {border};
    margin: 2rem 0;
}}

/* ── chart cards ── */
.chart-card {{
    background: {card};
    border: 1px solid {border};
    border-radius: 16px;
    padding: 1.5rem 1.5rem 0.8rem;
    transition: border-color 0.2s;
}}
.chart-card:hover {{ border-color: {border2}; }}
.chart-title {{
    font-size: 0.85rem; font-weight: 700;
    color: {text} !important;
    letter-spacing: 0.02em;
    margin-bottom: 0.25rem;
}}
.chart-sub {{
    font-size: 0.72rem; color: {muted} !important;
    margin-bottom: 0.8rem;
}}

/* ── model cards ── */
.model-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.9rem;
    margin-top: 0.5rem;
}}
.model-card {{
    background: {card2};
    border: 1px solid {border};
    border-radius: 12px;
    padding: 1rem 1.2rem;
    transition: border-color 0.2s, transform 0.2s;
}}
.model-card:hover {{
    border-color: {accent};
    transform: translateY(-2px);
}}
.model-card.best {{
    border-color: rgba(99,102,241,0.5);
    background: linear-gradient(135deg, rgba(99,102,241,0.07), rgba(139,92,246,0.05));
}}
.model-name {{
    font-size: 0.8rem; font-weight: 700;
    color: {text} !important; margin-bottom: 0.5rem;
}}
.model-badge {{
    display: inline-block;
    background: rgba(99,102,241,0.2);
    color: #a5b4fc !important;
    font-size: 0.62rem; font-weight: 700;
    border-radius: 8px; padding: 2px 8px;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-bottom: 0.6rem;
}}
.model-metric {{
    display: flex; justify-content: space-between;
    align-items: center;
    font-size: 0.78rem; color: {muted} !important;
    margin-bottom: 0.3rem;
}}
.model-metric span {{
    font-weight: 700; color: {text} !important;
}}

/* ── insight card ── */
.insight-card {{
    background: {card2};
    border: 1px solid {border};
    border-left: 4px solid {accent};
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.75rem;
    transition: border-color 0.2s;
}}
.insight-card:hover {{ border-color: {accent}; border-left-color: {accent2}; }}
.insight-title {{
    font-size: 0.78rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.07em;
    color: #a5b4fc !important; margin-bottom: 0.4rem;
}}
.insight-body {{
    font-size: 0.85rem; color: {muted} !important; line-height: 1.55;
}}

/* ── risk badge colors ── */
.badge-critical {{ color: {red} !important; background: rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.3); border-radius:8px; padding:2px 8px; font-size:0.72rem; font-weight:700; }}
.badge-high     {{ color: {orange} !important; background: rgba(249,115,22,0.12); border:1px solid rgba(249,115,22,0.3); border-radius:8px; padding:2px 8px; font-size:0.72rem; font-weight:700; }}
.badge-moderate {{ color: {yellow} !important; background: rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.3); border-radius:8px; padding:2px 8px; font-size:0.72rem; font-weight:700; }}
.badge-low      {{ color: {green} !important;  background: rgba(16,185,129,0.12);  border:1px solid rgba(16,185,129,0.3);  border-radius:8px; padding:2px 8px; font-size:0.72rem; font-weight:700; }}

/* ── streamlit dataframe ── */
[data-testid="stDataFrame"] {{
    border-radius: 12px !important;
    border: 1px solid {border} !important;
    overflow: hidden !important;
}}
.stDataFrame div[class*="dvn"] {{
    background: {card} !important;
    color: {text} !important;
}}

/* ── streamlit elements ── */
[data-testid="stMetric"] {{ display: none; }}
div[data-testid="stSelectbox"] > div,
div[data-testid="stMultiSelect"] > div {{
    background: {card} !important;
    border: 1px solid {border} !important;
    border-radius: 10px !important;
    color: {text} !important;
}}
.stSlider [data-baseweb="slider"] {{ margin-top: 0.5rem; }}
[data-testid="stSlider"] > div {{ color: {text} !important; }}
label[data-testid="stWidgetLabel"] {{ color: {muted} !important; font-size: 0.78rem !important; font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.06em; }}
.stDownloadButton button {{
    background: linear-gradient(135deg, {accent}, {accent2}) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    padding: 0.5rem 1.2rem !important;
    transition: opacity 0.2s !important;
}}
.stDownloadButton button:hover {{ opacity: 0.85 !important; }}
h1,h2,h3,h4,h5,h6,p,li,span,div {{ color: {text}; }}
</style>
""".format(**C), unsafe_allow_html=True)

# ── load data ─────────────────────────────────────────────────────────────────
missing = [n for n, p in FILES.items() if not p.exists()]
if missing:
    st.error(f"⚠️ Run `python main.py` first. Missing: {', '.join(missing)}")
    st.stop()

@st.cache_data(show_spinner=False)
def load_all() -> dict[str, pd.DataFrame]:
    out = {}
    for k, v in FILES.items():
        try:
            out[k] = pd.read_csv(v)
        except FileNotFoundError:
            out[k] = pd.DataFrame()   # graceful fallback for optional files
    return out

data            = load_all()
raw_customers   = data["customers"].copy()
monthly_df      = data["monthly_sales"]
quarterly_df    = data["quarterly_sales"]
category_df     = data["category_sales"]
segment_sum_df  = data["segments"]
cohort_df       = data["cohort"]
shap_df         = data["shap"]
perm_df         = data["perm"]
model_df        = data["models"]
kmeans_df       = data["kmeans"]

# add risk band
raw_customers["risk_band"] = pd.cut(
    raw_customers["churn_probability"],
    bins=[0, 0.4, 0.7, 0.85, 1.0],
    labels=["Low", "Moderate", "High", "Critical"],
    include_lowest=True,
)

# ── sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<div style='font-size:1.1rem;font-weight:800;color:{C['text']};padding:1rem 0 1.5rem;'>🔮 Filters</div>", unsafe_allow_html=True)
    state_filter   = st.multiselect("Customer State",   sorted(raw_customers["customer_state"].dropna().unique()),   placeholder="All states")
    segment_filter = st.multiselect("Segment",          sorted(raw_customers["segment_label"].dropna().unique()),    placeholder="All segments")
    risk_filter    = st.multiselect("Risk Band",        ["Critical", "High", "Moderate", "Low"],                     default=["Critical", "High", "Moderate", "Low"])
    risk_threshold = st.slider("Min Churn Probability", 0.0, 1.0, 0.5, 0.05)
    show_top_n     = st.slider("Top-risk table rows", 10, 100, 20, 5)
    st.divider()
    st.markdown(f"<div style='font-size:0.7rem;color:{C['muted']};'>Built on synthetic Olist data.<br>Swap data/raw/ for real CSVs & re-run main.py.</div>", unsafe_allow_html=True)

# apply filters
df = raw_customers.copy()
if state_filter:   df = df[df["customer_state"].isin(state_filter)]
if segment_filter: df = df[df["segment_label"].isin(segment_filter)]
if risk_filter:    df = df[df["risk_band"].astype(str).isin(risk_filter)]
df = df[df["churn_probability"] >= risk_threshold]

if df.empty:
    st.warning("No customers match the current filters. Try widening your selection.")
    st.stop()

# ── derived stats ─────────────────────────────────────────────────────────────
best_model    = model_df.sort_values("roc_auc", ascending=False).iloc[0]
top_segment   = segment_sum_df.sort_values("churn_probability_mean", ascending=False).iloc[0]
top_driver    = shap_df.iloc[0]["feature"] if not shap_df.empty else "N/A"
critical_df   = df[df["risk_band"].astype(str) == "Critical"]
high_risk_df  = df.sort_values(["churn_probability", "total_spend"], ascending=[False, False])
revenue_at_risk = df["revenue_at_risk"].sum()

export_cols = [
    "customer_unique_id", "customer_state", "segment_label", "risk_band",
    "churn_probability", "total_spend", "orders_last_90d",
    "days_since_last_purchase", "dominant_category", "dominant_payment_type",
]

# ── helpers ───────────────────────────────────────────────────────────────────
PLOT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=C["text"], family="Inter, sans-serif", size=12),
    margin=dict(l=12, r=12, t=40, b=12),
    title=dict(font=dict(color=C["text"], size=14, family="Inter, sans-serif")),
    xaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"], tickfont=dict(color=C["muted"]), title_font=dict(color=C["muted"])),
    yaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"], tickfont=dict(color=C["muted"]), title_font=dict(color=C["muted"])),
)

def sf(fig, **extra):
    """Apply base styling then extra overrides (avoids duplicate key errors)."""
    fig.update_layout(**PLOT_BASE)
    if extra:
        fig.update_layout(**extra)
    return fig

def section(title: str, badge: str = ""):
    badge_html = f'<span class="badge">{badge}</span>' if badge else ""
    st.markdown(f"""
    <div class="section-head">
        <div class="dot"></div>
        <h2>{title}</h2>
        {badge_html}
    </div>""", unsafe_allow_html=True)


def html_table(df: pd.DataFrame, col_formats: dict | None = None,
               risk_col: str | None = None, prob_col: str | None = None,
               max_height: int = 480) -> None:
    """Render a DataFrame as a fully styled dark-theme HTML table."""
    _RISK_C = {"Critical": C["red"], "High": C["orange"], "Moderate": C["yellow"], "Low": C["green"]}
    col_formats = col_formats or {}

    # build header
    header_cells = "".join(
        f'<th style="padding:10px 14px;text-align:left;font-size:0.72rem;'
        f'font-weight:700;text-transform:uppercase;letter-spacing:0.07em;'
        f'color:{C["muted"]};border-bottom:1px solid {C["border2"]};'
        f'white-space:nowrap;background:{C["card2"]};">{col}</th>'
        for col in df.columns
    )

    # build rows
    row_html = ""
    for i, (_, row) in enumerate(df.iterrows()):
        bg = C["card"] if i % 2 == 0 else C["card2"]
        cells = ""
        for col in df.columns:
            val = row[col]
            # Format values
            if col in col_formats:
                fmt = col_formats[col]
                if callable(fmt):
                    display = fmt(val)
                else:
                    try:
                        display = fmt.format(val)
                    except Exception:
                        display = str(val)
            else:
                display = str(val) if not pd.isna(val) else "—"

            # Colour risk band column
            extra_style = ""
            if col == risk_col:
                rc = _RISK_C.get(str(val), C["muted"])
                display = (f'<span style="background:rgba(255,255,255,0.06);'
                           f'color:{rc};border:1px solid {rc}33;'
                           f'border-radius:6px;padding:2px 8px;'
                           f'font-size:0.72rem;font-weight:700;">{val}</span>')
                extra_style = f"color:{rc};"

            # Colour probability column as a mini progress bar
            elif col == prob_col:
                try:
                    pct = float(str(val).rstrip("%")) if "%" in str(val) else float(val) * 100
                    bar_color = _RISK_C["Critical"] if pct > 85 else (
                        _RISK_C["High"] if pct > 70 else (
                        _RISK_C["Moderate"] if pct > 40 else _RISK_C["Low"]))
                    display = (
                        f'<div style="display:flex;align-items:center;gap:8px;">'
                        f'<div style="flex:1;height:6px;background:{C["border2"]};'
                        f'border-radius:3px;overflow:hidden;">'
                        f'<div style="width:{min(pct,100):.0f}%;height:100%;'
                        f'background:{bar_color};border-radius:3px;"></div></div>'
                        f'<span style="font-size:0.78rem;color:{bar_color};font-weight:700;'
                        f'min-width:38px;">{pct:.1f}%</span></div>'
                    )
                except Exception:
                    pass

            cells += (
                f'<td style="padding:10px 14px;font-size:0.82rem;'
                f'color:{C["text"]};border-bottom:1px solid {C["border"]};'
                f'max-width:320px;overflow:hidden;text-overflow:ellipsis;'
                f'white-space:nowrap;background:{bg};{extra_style}">{display}</td>'
            )
        row_html += f'<tr>{cells}</tr>'

    html = (
        f'<div style="overflow-x:auto;overflow-y:auto;max-height:{max_height}px;'
        f'border:1px solid {C["border"]};border-radius:12px;margin-top:0.5rem;">'
        f'<table style="width:100%;border-collapse:collapse;font-family:Inter,sans-serif;">'
        f'<thead><tr>{header_cells}</tr></thead>'
        f'<tbody>{row_html}</tbody>'
        f'</table></div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def card_wrap(inner_html: str):
    st.markdown(f'<div class="chart-card">{inner_html}</div>', unsafe_allow_html=True)

def insight(title: str, body: str):
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">{title}</div>
        <div class="insight-body">{body}</div>
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# HERO
# ════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero">
    <div class="hero-badge">⬡ AI-Powered &nbsp;·&nbsp; Customer Retention Intelligence</div>
    <h1>Churn Prediction &amp; Sales Intelligence</h1>
    <p>Identify at-risk customers, estimate revenue exposure, and act on segment-specific retention
       playbooks — powered by machine learning on the Olist e-commerce dataset.</p>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# KPI ROW
# ════════════════════════════════════════════════════════════════════════════
churn_rate_val   = df["churn_probability"].mean() * 100
avg_spend_val    = df["total_spend"].mean()
n_customers      = len(df)
n_critical       = len(critical_df)

kpi_colors = [C["accent"], C["red"], C["yellow"], C["orange"], C["green"]]
kpi_data = [
    ("Customers in View",    f"{n_customers:,}",           f"after active filters", kpi_colors[0]),
    ("Critical Accounts",    f"{n_critical:,}",             "churn prob > 85%",      kpi_colors[1]),
    ("Avg Predicted Risk",   f"{churn_rate_val:.1f}%",     "mean churn probability", kpi_colors[2]),
    ("Revenue At Risk",      f"${revenue_at_risk:,.0f}",   "projected exposure",    kpi_colors[3]),
    ("Best Model ROC-AUC",   f"{best_model['roc_auc']:.3f}", best_model['model_name'].replace('_',' ').title(), kpi_colors[4]),
]

cols = st.columns(5)
for col, (label, val, sub, color) in zip(cols, kpi_data):
    with col:
        st.markdown(f"""
        <div class="kpi-card" style="--accent-color:{color}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{color} !important;">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# ROW A — Risk Distribution  ·  Spend vs Risk
# ════════════════════════════════════════════════════════════════════════════
section("Churn Risk Monitoring", "Risk Intelligence")
c1, c2 = st.columns(2, gap="medium")

with c1:
    st.markdown('<div class="chart-card"><div class="chart-title">Predicted Risk Distribution</div><div class="chart-sub">Histogram of churn probabilities by customer segment</div>', unsafe_allow_html=True)
    fig = px.histogram(
        df, x="churn_probability", nbins=30,
        color="segment_label", color_discrete_map=SEGMENT_COLORS,
        labels={"churn_probability": "Churn Probability", "count": "Customers"},
        opacity=0.85,
    )
    fig.update_traces(marker_line_width=0)
    sf(fig, showlegend=True, height=300,
        xaxis_title="Churn Probability", yaxis_title="Customers",
        legend=dict(orientation="h", y=-0.25, x=0, font=dict(color=C["muted"], size=10), bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.markdown('<div class="chart-card"><div class="chart-title">Spend vs Predicted Risk</div><div class="chart-sub">Bubble size = recent 90-day order volume</div>', unsafe_allow_html=True)
    plot_df = df.copy()
    plot_df["bubble"] = (plot_df["orders_last_90d"].fillna(0).clip(lower=0) + 1.5)
    fig = px.scatter(
        plot_df, x="total_spend", y="churn_probability",
        size="bubble", color="risk_band",
        color_discrete_map=RISK_COLORS,
        hover_data=["customer_state", "segment_label", "dominant_category"],
        labels={"total_spend": "Total Spend", "churn_probability": "Churn Probability"},
        opacity=0.75,
    )
    fig.update_traces(marker=dict(line=dict(width=0.5, color=C["border2"])))
    sf(fig, height=300,
        legend=dict(orientation="h", y=-0.25, x=0, font=dict(color=C["muted"], size=10), bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# risk band summary
band_summary = df.groupby("risk_band", observed=False).agg(
    customers=("customer_unique_id", "count"),
    avg_spend=("total_spend", "mean"),
    revenue_at_risk=("revenue_at_risk", "sum"),
).reset_index().dropna()

c3, c4, c5, c6 = st.columns(4, gap="small")
for col, (_, row) in zip([c3, c4, c5, c6], band_summary.iterrows()):
    band = str(row["risk_band"])
    badge_class = f"badge-{band.lower()}"
    color_map = {"Critical": C["red"], "High": C["orange"], "Moderate": C["yellow"], "Low": C["green"]}
    col_color = color_map.get(band, C["accent"])
    with col:
        st.markdown(f"""
        <div class="kpi-card" style="--accent-color:{col_color}; padding:1rem 1.2rem;">
            <div style="margin-bottom:0.4rem;"><span class="{badge_class}">{band}</span></div>
            <div class="kpi-value" style="font-size:1.6rem;color:{col_color} !important;">{int(row['customers']):,}</div>
            <div class="kpi-sub">customers</div>
            <div style="margin-top:0.6rem;font-size:0.75rem;color:{C['muted']};">
                Avg spend: <b style="color:{C['text']};">${row['avg_spend']:,.0f}</b><br>
                Rev@risk: <b style="color:{col_color};">${row['revenue_at_risk']:,.0f}</b>
            </div>
        </div>""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# ROW B — Revenue Trends  ·  Category Performance
# ════════════════════════════════════════════════════════════════════════════
section("Revenue & Sales Trends", "Market Intelligence")
c1, c2 = st.columns(2, gap="medium")

with c1:
    st.markdown('<div class="chart-card"><div class="chart-title">Monthly Revenue</div><div class="chart-sub">Delivered order revenue over time</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_df["order_month"], y=monthly_df["monthly_revenue"],
        mode="lines+markers",
        line=dict(color=C["accent"], width=2.5),
        marker=dict(color=C["accent"], size=6, symbol="circle"),
        fill="tozeroy",
        fillcolor="rgba(99,102,241,0.08)",
        name="Revenue",
    ))
    sf(fig, height=290,
        xaxis_title="Month", yaxis_title="Revenue ($)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.markdown('<div class="chart-card"><div class="chart-title">Top Categories by Revenue</div><div class="chart-sub">Colour = avg review score</div>', unsafe_allow_html=True)
    fig = px.bar(
        category_df.head(10), x="primary_category", y="total_revenue",
        color="avg_review_score",
        color_continuous_scale=[[0,"#ef4444"],[0.5,"#f59e0b"],[1,"#10b981"]],
        labels={"primary_category": "Category", "total_revenue": "Revenue ($)", "avg_review_score": "Avg Score"},
    )
    fig.update_traces(marker_line_width=0)
    sf(fig, height=290,
        xaxis_tickangle=-35,
        coloraxis_colorbar=dict(tickfont=dict(color=C["muted"]), title=dict(font=dict(color=C["muted"]))),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# cohort churn trend
st.markdown('<div class="chart-card"><div class="chart-title">Churn Rate by Snapshot Cohort</div><div class="chart-sub">Tracks how monthly churn rate evolves across training cohorts</div>', unsafe_allow_html=True)
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=cohort_df["snapshot_date"], y=cohort_df["churn_rate"],
    mode="lines+markers",
    line=dict(color=C["red"], width=2.5),
    marker=dict(color=C["red"], size=6),
    fill="tozeroy", fillcolor="rgba(239,68,68,0.07)",
    name="Churn Rate",
))
sf(fig, height=240,
    xaxis_title="Snapshot Month", yaxis_title="Churn Rate",
    yaxis_tickformat=".0%",
    showlegend=False,
)
st.plotly_chart(fig, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── quarterly revenue chart ────────────────────────────────────────────────────
if not quarterly_df.empty:
    st.markdown('<div class="chart-card"><div class="chart-title">Quarterly Revenue</div><div class="chart-sub">Quarter-over-quarter revenue with growth rate</div>', unsafe_allow_html=True)
    QUARTER_COLORS = [C["accent"], C["accent2"], C["green"], C["blue"]]
    fig = go.Figure()
    for i, yr in enumerate(sorted(quarterly_df["year"].unique())):
        yr_df = quarterly_df[quarterly_df["year"] == yr]
        fig.add_trace(go.Bar(
            x=yr_df["quarter"], y=yr_df["quarterly_revenue"],
            name=str(yr),
            marker_color=QUARTER_COLORS[i % len(QUARTER_COLORS)],
            marker_line_width=0,
            text=yr_df["quarterly_revenue"].apply(lambda v: f"${v/1e3:.0f}k"),
            textposition="outside",
            textfont=dict(color=C["muted"], size=10),
        ))
    sf(fig, height=280, barmode="group",
        xaxis_title="Quarter", yaxis_title="Revenue ($)",
        legend=dict(orientation="h", y=-0.25, x=0, font=dict(color=C["muted"], size=10), bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── geographic churn heatmap ───────────────────────────────────────────────────
state_churn = (
    raw_customers.groupby("customer_state")
    .agg(
        customers=("customer_unique_id", "count"),
        avg_churn=("churn_probability", "mean"),
        revenue_at_risk=("revenue_at_risk", "sum"),
    )
    .reset_index()
    .sort_values("avg_churn", ascending=False)
)

section("Geographic Churn Heatmap", "State Analysis")
st.markdown('<div class="chart-card"><div class="chart-title">Avg Churn Probability by State</div><div class="chart-sub">Which states carry the highest at-risk customer concentration</div>', unsafe_allow_html=True)
fig = px.bar(
    state_churn.head(20), x="customer_state", y="avg_churn",
    color="avg_churn",
    color_continuous_scale=[[0, C["green"]], [0.5, C["yellow"]], [1, C["red"]]],
    text=state_churn.head(20)["customers"].apply(lambda v: f"{v:,}"),
    labels={"customer_state": "State", "avg_churn": "Avg Churn Prob"},
    hover_data=["revenue_at_risk"],
)
fig.update_traces(
    marker_line_width=0,
    texttemplate="%{text}", textposition="outside",
    textfont=dict(color=C["muted"], size=9),
)
sf(fig, height=300, showlegend=False,
    yaxis_tickformat=".0%",
    coloraxis_colorbar=dict(
        tickfont=dict(color=C["muted"]),
        title=dict(text="Churn %", font=dict(color=C["muted"])),
        tickformat=".0%",
    ),
)
st.plotly_chart(fig, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# ROW C — Customer Segmentation
# ════════════════════════════════════════════════════════════════════════════
section("Customer Segmentation", "Segment Intelligence")
c1, c2 = st.columns([3, 2], gap="medium")

with c1:
    st.markdown('<div class="chart-card"><div class="chart-title">Segment Landscape</div><div class="chart-sub">Recency vs spend coloured by segment — bubble = 90-day activity</div>', unsafe_allow_html=True)
    seg_plot = raw_customers.copy()
    seg_plot["bubble"] = seg_plot["orders_last_90d"].fillna(0).clip(lower=0) + 1.5
    fig = px.scatter(
        seg_plot, x="days_since_last_purchase", y="total_spend",
        color="segment_label", color_discrete_map=SEGMENT_COLORS,
        size="bubble",
        hover_data=["customer_state", "churn_probability", "risk_band"],
        labels={"days_since_last_purchase": "Days Since Last Purchase", "total_spend": "Total Spend ($)"},
        opacity=0.7,
    )
    fig.update_traces(marker=dict(line=dict(width=0.4, color=C["border2"])))
    sf(fig, height=350,
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(color=C["muted"], size=10), bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.markdown('<div class="chart-card"><div class="chart-title">Segment Size vs Churn Rate</div><div class="chart-sub">Which segments have the most customers and highest risk</div>', unsafe_allow_html=True)
    fig = px.bar(
        segment_sum_df, x="churn_probability_mean", y="segment_label",
        orientation="h", color="segment_label",
        color_discrete_map=SEGMENT_COLORS,
        labels={"churn_probability_mean": "Avg Churn Probability", "segment_label": "Segment"},
        text="customers",
    )
    fig.update_traces(marker_line_width=0, texttemplate="%{text:,}", textposition="outside",
                      textfont=dict(color=C["muted"], size=10))
    sf(fig, height=350, showlegend=False,
        xaxis=dict(
            gridcolor=C["border"], tickformat=".0%",
            tickfont=dict(color=C["muted"]), title_font=dict(color=C["muted"]),
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C["text"]), title_font=dict(color=C["muted"])),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# segment rules grid
c_segs = st.columns(4, gap="small")
for col, (seg, rule) in zip(c_segs, SEGMENT_RULES.items()):
    seg_color = SEGMENT_COLORS.get(seg, C["accent"])
    with col:
        st.markdown(f"""
        <div class="insight-card" style="border-left-color:{seg_color};">
            <div class="insight-title" style="color:{seg_color} !important;">{seg}</div>
            <div class="insight-body">{rule}</div>
        </div>""", unsafe_allow_html=True)

# ── K-Means clustering section ─────────────────────────────────────────────────
if not kmeans_df.empty:
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    section("K-Means Customer Clusters", "ML Clustering")
    st.markdown(f"""
    <div class="insight-card" style="border-left-color:{C['blue']};margin-bottom:1rem;">
        <div class="insight-title" style="color:{C['blue']} !important;">🤖 Data-Driven Segmentation</div>
        <div class="insight-body">
            K-Means (k=4) clusters customers on <b style="color:{C['text']};">Recency · Frequency · Monetary</b>
            features after StandardScaler normalization. Clusters are ranked by average spend
            so Cluster 0 = highest-value customers.
        </div>
    </div>""", unsafe_allow_html=True)

    KMEANS_COLORS = {
        "Champions":      C["green"],
        "Loyal Customers":C["accent"],
        "At-Risk":        C["orange"],
        "Lost Customers": C["red"],
    }

    ck1, ck2 = st.columns([3, 2], gap="medium")
    with ck1:
        st.markdown('<div class="chart-card"><div class="chart-title">RFM Cluster Profile</div><div class="chart-sub">Avg Recency · Frequency · Monetary by cluster</div>', unsafe_allow_html=True)
        fig = go.Figure()
        metrics = [
            ("avg_recency",   "Avg Recency (days)",  C["red"]),
            ("avg_frequency", "Avg Orders",           C["accent"]),
            ("avg_monetary",  "Avg Spend ($)",         C["green"]),
        ]
        for col_name, label, color in metrics:
            if col_name in kmeans_df.columns:
                fig.add_trace(go.Bar(
                    name=label,
                    x=kmeans_df["kmeans_label"],
                    y=kmeans_df[col_name],
                    marker_color=color,
                    marker_line_width=0,
                ))
        sf(fig, height=320, barmode="group",
            xaxis_title="Cluster", yaxis_title="Value",
            legend=dict(orientation="h", y=-0.28, x=0, font=dict(color=C["muted"], size=10), bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with ck2:
        st.markdown('<div class="chart-card"><div class="chart-title">Cluster Size & Risk</div><div class="chart-sub">Customer count and avg churn probability per cluster</div>', unsafe_allow_html=True)
        fig = px.bar(
            kmeans_df, x="churn_probability_mean", y="kmeans_label",
            orientation="h",
            color="kmeans_label",
            color_discrete_map=KMEANS_COLORS,
            text="customers",
            labels={"churn_probability_mean": "Avg Churn Prob", "kmeans_label": "Cluster"},
        )
        fig.update_traces(
            marker_line_width=0,
            texttemplate="%{text:,}", textposition="outside",
            textfont=dict(color=C["muted"], size=10),
        )
        sf(fig, height=320, showlegend=False,
            xaxis=dict(
                gridcolor=C["border"], tickformat=".0%",
                tickfont=dict(color=C["muted"]), title_font=dict(color=C["muted"]),
            ),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C["text"]), title_font=dict(color=C["muted"])),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # K-Means summary table
    if "revenue_at_risk" in kmeans_df.columns:
        km_display = kmeans_df.copy().rename(columns={
            "kmeans_label":          "Cluster",
            "customers":             "Customers",
            "avg_recency":           "Avg Recency (d)",
            "avg_frequency":         "Avg Orders",
            "avg_monetary":          "Avg Spend",
            "churn_probability_mean":"Churn Prob",
            "revenue_at_risk":       "Revenue @ Risk",
        })
        html_table(
            km_display[["Cluster","Customers","Avg Recency (d)","Avg Orders","Avg Spend","Churn Prob","Revenue @ Risk"]],
            col_formats={
                "Customers":       lambda v: f"{int(v):,}",
                "Avg Recency (d)": lambda v: f"{float(v):.0f} d",
                "Avg Orders":      lambda v: f"{float(v):.1f}",
                "Avg Spend":       lambda v: f"${float(v):,.0f}",
                "Revenue @ Risk":  lambda v: f"${float(v):,.0f}",
            },
            prob_col="Churn Prob",
            max_height=220,
        )

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# ROW D — Model Explainability
# ════════════════════════════════════════════════════════════════════════════
section("Model Explainability", "XAI")
c1, c2 = st.columns(2, gap="medium")

with c1:
    st.markdown('<div class="chart-card"><div class="chart-title">Top SHAP Drivers</div><div class="chart-sub">Mean absolute SHAP value — higher = stronger churn driver</div>', unsafe_allow_html=True)
    fig = px.bar(
        shap_df.head(12), x="mean_abs_shap", y="feature",
        orientation="h",
        color="mean_abs_shap",
        color_continuous_scale=[[0,"#1e2533"],[0.5,C["accent"]],[1,C["accent2"]]],
        labels={"mean_abs_shap": "Mean |SHAP|", "feature": "Feature"},
    )
    fig.update_traces(marker_line_width=0)
    sf(fig, height=340, showlegend=False,
        coloraxis_showscale=False,
        yaxis=dict(categoryorder="total ascending", gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C["text"])),
        xaxis=dict(gridcolor=C["border"], tickfont=dict(color=C["muted"])),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.markdown('<div class="chart-card"><div class="chart-title">Permutation Feature Importance</div><div class="chart-sub">Model-agnostic check — how much each feature affects ROC-AUC</div>', unsafe_allow_html=True)
    fig = px.bar(
        perm_df.head(12), x="importance_mean", y="feature",
        orientation="h",
        color="importance_mean",
        color_continuous_scale=[[0,"#1e2533"],[0.5,C["green"]],[1,"#34d399"]],
        labels={"importance_mean": "Mean Importance", "feature": "Feature"},
        error_x="importance_std" if "importance_std" in perm_df.columns else None,
    )
    fig.update_traces(marker_line_width=0,
        error_x=dict(color=C["border2"], thickness=1.5))
    sf(fig, height=340, showlegend=False,
        coloraxis_showscale=False,
        yaxis=dict(categoryorder="total ascending", gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C["text"])),
        xaxis=dict(gridcolor=C["border"], tickfont=dict(color=C["muted"])),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── model comparison — single HTML block (avoids per-column rendering sandbox) ─
best_name     = best_model["model_name"]
sorted_models = model_df.sort_values("roc_auc", ascending=False).reset_index(drop=True)

_card_parts = []
for _, _mrow in sorted_models.iterrows():
    _is_best = _mrow["model_name"] == best_name
    _accent  = "#a5b4fc" if _is_best else C["text"]
    _border  = f"2px solid {C['accent']}" if _is_best else f"1px solid {C['border']}"
    _bg      = C["card2"] if _is_best else C["card"]
    _badge   = (f'<div style="display:inline-block;background:{C["accent"]};color:#fff;'
                f'font-size:0.62rem;font-weight:800;letter-spacing:0.08em;'
                f'padding:2px 8px;border-radius:4px;margin-bottom:8px;">&#11088; BEST MODEL</div>') if _is_best else ""
    _name    = _mrow["model_name"].replace("_", " ").title()
    _auc     = float(_mrow["roc_auc"])
    _pr      = float(_mrow["pr_auc"])
    _bar_w   = int(min(max(_auc * 100, 30), 100))
    _bar_c   = C["green"] if _auc >= 0.85 else (C["yellow"] if _auc >= 0.65 else C["orange"])
    _auc_fs  = "1.15rem" if _is_best else "0.95rem"
    _card_parts.append(
        f'<div style="background:{_bg};border:{_border};border-radius:14px;padding:18px 20px;'
        f'box-shadow:0 2px 12px rgba(0,0,0,0.35);">'
        f'{_badge}'
        f'<div style="font-weight:700;font-size:0.95rem;color:{C["text"]};margin-bottom:10px;">{_name}</div>'
        f'<div style="font-size:0.7rem;color:{C["muted"]};text-transform:uppercase;letter-spacing:0.06em;">ROC-AUC</div>'
        f'<div style="font-size:{_auc_fs};font-weight:800;color:{_accent};margin:2px 0 6px;">{_auc:.4f}</div>'
        f'<div style="height:5px;background:{C["border2"]};border-radius:3px;margin-bottom:12px;">'
        f'<div style="width:{_bar_w}%;height:100%;background:{_bar_c};border-radius:3px;"></div></div>'
        f'<div style="font-size:0.7rem;color:{C["muted"]};text-transform:uppercase;letter-spacing:0.06em;">PR-AUC</div>'
        f'<div style="font-size:0.88rem;font-weight:600;color:{_accent};margin-top:2px;">{_pr:.4f}</div>'
        f'</div>'
    )

st.markdown(
    f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:1rem;">'
    + "".join(_card_parts)
    + '</div>',
    unsafe_allow_html=True,
)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# ROW E — Top At-Risk Customers
# ════════════════════════════════════════════════════════════════════════════
section("Top At-Risk Customers", f"Top {show_top_n}")

_display = high_risk_df[export_cols].head(show_top_n).copy().rename(columns={
    "customer_unique_id":       "Customer ID",
    "customer_state":           "State",
    "segment_label":            "Segment",
    "risk_band":                "Risk Band",
    "churn_probability":        "Churn Prob",
    "total_spend":              "Total Spend",
    "orders_last_90d":          "Orders 90d",
    "days_since_last_purchase": "Days Since",
    "dominant_category":        "Category",
    "dominant_payment_type":    "Payment",
})

html_table(
    _display,
    col_formats={
        "Total Spend": lambda v: f"${float(v):,.0f}",
        "Orders 90d":  lambda v: f"{int(v) if pd.notna(v) else 0}",
        "Days Since":  lambda v: f"{int(v) if pd.notna(v) else '—'} d",
    },
    risk_col="Risk Band",
    prob_col="Churn Prob",
    max_height=520,
)

dl1, dl2, _ = st.columns([1, 1, 4])
with dl1:
    st.download_button(
        "📥 High-Risk CSV",
        data=high_risk_df[export_cols].to_csv(index=False).encode(),
        file_name="high_risk_customers.csv",
        mime="text/csv",
    )
with dl2:
    st.download_button(
        "🚨 Critical-Risk CSV",
        data=critical_df[export_cols].to_csv(index=False).encode(),
        file_name="critical_risk_customers.csv",
        mime="text/csv",
    )

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# ROW F — Retention Actions
# ════════════════════════════════════════════════════════════════════════════
section("Retention Action Center", "Playbooks")

# build recommendations
_grp = df.groupby(["segment_label", "risk_band"], observed=False).agg(
    customers=("customer_unique_id","count"),
    avg_spend=("total_spend","mean"),
    avg_probability=("churn_probability","mean"),
    revenue_at_risk=("revenue_at_risk","sum"),
).reset_index()
_grp = _grp[_grp["customers"] > 0].copy()
_grp["action"] = (
    _grp["segment_label"].map(SEGMENT_RULES).fillna("") + " " +
    _grp["risk_band"].astype(str).map(RISK_BAND_RULES).fillna("")
)
rec_df = _grp.sort_values(["revenue_at_risk", "avg_probability"], ascending=[False, False])

if not rec_df.empty:
    top_action = rec_df.iloc[0]
    st.markdown(f"""
    <div class="insight-card" style="border-left-color:{C['accent2']}; background:linear-gradient(135deg,rgba(99,102,241,0.06),rgba(139,92,246,0.04));">
        <div class="insight-title" style="color:{C['accent2']} !important;">🎯 Top Priority Action</div>
        <div class="insight-body">
            <b style="color:{C['text']};">{top_action['segment_label']}</b> customers in the
            <b style="color:{C['text']};">{top_action['risk_band']}</b> risk band —
            estimated revenue at risk <b style="color:{C['orange']};">${top_action['revenue_at_risk']:,.0f}</b>.<br/>
            <span style="margin-top:0.4rem;display:block;">{top_action['action']}</span>
        </div>
    </div>""", unsafe_allow_html=True)

    rec_display = rec_df[["segment_label","risk_band","customers","avg_spend",
                           "avg_probability","revenue_at_risk","action"]].copy().rename(columns={
        "segment_label":  "Segment",
        "risk_band":      "Risk",
        "customers":      "Customers",
        "avg_spend":      "Avg Spend",
        "avg_probability":"Churn Prob",
        "revenue_at_risk":"Revenue @ Risk",
        "action":         "Recommended Action",
    })

    html_table(
        rec_display,
        col_formats={
            "Customers":       lambda v: f"{int(v):,}",
            "Avg Spend":       lambda v: f"${float(v):,.0f}",
            "Revenue @ Risk":  lambda v: f"${float(v):,.0f}",
            "Recommended Action": lambda v: str(v)[:120] + ("…" if len(str(v)) > 120 else ""),
        },
        risk_col="Risk",
        prob_col="Churn Prob",
        max_height=480,
    )

    st.download_button(
        "📋 Download Action Plan CSV",
        data=rec_df.to_csv(index=False).encode(),
        file_name="retention_action_plan.csv",
        mime="text/csv",
    )

# ── footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="margin-top:3rem;padding:1.5rem 0;border-top:1px solid {C['border']};
     display:flex;justify-content:space-between;align-items:center;">
    <span style="font-size:0.75rem;color:{C['muted']};">
        🔮 <b style="color:{C['text']};">Churn Intelligence Dashboard</b> 
        &nbsp;·&nbsp; Best model: <b style="color:{C['accent']};">{best_model['model_name'].replace('_',' ').title()}</b>
        &nbsp;·&nbsp; ROC-AUC <b style="color:{C['green']};">{best_model['roc_auc']:.3f}</b>
    </span>
    <span style="font-size:0.72rem;color:{C['muted']};">
        {n_customers:,} customers · ${revenue_at_risk:,.0f} at risk
    </span>
</div>
""", unsafe_allow_html=True)
