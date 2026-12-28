from pathlib import Path
import html
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODELS_DIR / "final_random_forest_pipeline.joblib"

CLASSIFICATION_PATH = REPORTS_DIR / "classification_report.csv"
CONFUSION_PATH = REPORTS_DIR / "confusion_matrix.csv"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
IMBALANCE_PATH = REPORTS_DIR / "class_imbalance_report.csv"
METRICS_PATH = REPORTS_DIR / "final_model_metrics.csv"
DEMO_PREDICTIONS_PATH = REPORTS_DIR / "demo_traffic_predictions.csv"
PREDICTION_DISTRIBUTION_PATH = (
    REPORTS_DIR / "prediction_class_distribution.csv"
)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Network Security — ML Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 3. CYBER-SOC THEME, COLLAPSIBLE SIDEBAR & COLORFUL TABLES
# ============================================================

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

        /* Main app background & subtle SOC grid */
        [data-testid="stAppViewContainer"] {
            background-color: #050811;
            background-image:
                radial-gradient(circle at 15% 0%, rgba(16, 185, 129, 0.07), transparent 36%),
                radial-gradient(circle at 85% 5%, rgba(56, 189, 248, 0.07), transparent 36%),
                linear-gradient(to right, rgba(148, 163, 184, 0.03) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(148, 163, 184, 0.03) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 38px 38px, 38px 38px;
            color: #f8fafc;
            font-family: 'Inter', sans-serif;
        }

        /* Transparent top header so it never draws a black strip over page borders */
        [data-testid="stHeader"] {
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }

        [data-testid="stToolbar"] {
            background: transparent !important;
        }

        /* Extra top breathing room so the dashboard top border sits cleanly below the header */
        [data-testid="stMain"] .block-container {
            max-width: 1280px;
            margin-left: auto;
            margin-right: auto;
            padding-top: 3.2rem !important;
            padding-bottom: 1.6rem;
        }

        h1, h2, h3 {
            font-family: 'Space Grotesk', sans-serif !important;
            color: #f8fafc !important;
            letter-spacing: -0.02em;
        }

        /* ============================================================
           SIDEBAR & HIGH-VISIBILITY COLLAPSE/EXPAND BUTTON
           ============================================================ */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b101d 0%, #070a13 100%);
            border-right: 1.5px solid rgba(56, 189, 248, 0.32);
        }

        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 1.05rem;
            padding-bottom: 1rem;
        }

        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {
            opacity: 1 !important;
            visibility: visible !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            z-index: 999999 !important;
        }

        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="collapsedControl"] button,
        [data-testid="stSidebarCollapseButton"] > button,
        [data-testid="collapsedControl"] > button {
            opacity: 1 !important;
            visibility: visible !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            min-width: 38px !important;
            min-height: 38px !important;
            background: linear-gradient(135deg, #0e7490 0%, #065f46 100%) !important;
            border: 1.5px solid #22d3ee !important;
            border-radius: 10px !important;
            color: #ffffff !important;
            box-shadow: 0 0 16px rgba(34, 211, 238, 0.45) !important;
        }

        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="collapsedControl"] svg {
            width: 20px !important;
            height: 20px !important;
            color: #ffffff !important;
            fill: #ffffff !important;
            stroke: #ffffff !important;
            opacity: 1 !important;
            visibility: visible !important;
        }

        .sb-brand-header {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 14px;
        }

        .sb-shield-badge {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(14, 116, 144, 0.45), rgba(109, 40, 217, 0.35));
            border: 1.5px solid #22d3ee;
            box-shadow: 0 0 16px rgba(34, 211, 238, 0.25);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        .sb-brand-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 18px;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.15;
        }

        .sb-brand-sub {
            font-size: 11.5px;
            color: #94a3b8;
            line-height: 1.3;
            margin-top: 2px;
        }

        .sb-section-cap {
            display: flex;
            align-items: center;
            gap: 7px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.1em;
            color: #cbd5e1;
            text-transform: uppercase;
            margin: 8px 0 8px 2px;
        }

        [data-testid="stSidebar"] div.stButton > button {
            width: 100%;
            justify-content: flex-start !important;
            text-align: left !important;
            background: #0f172a !important;
            border: 1px solid rgba(56, 189, 248, 0.28) !important;
            border-radius: 11px !important;
            padding: 9px 14px !important;
            color: #f1f5f9 !important;
            font-family: 'Inter', sans-serif !important;
            font-size: 13.5px !important;
            font-weight: 600 !important;
            transition: all 0.18s ease !important;
            margin-bottom: 3px !important;
        }

        [data-testid="stSidebar"] div.stButton > button:hover {
            background: #1e293b !important;
            border-color: #38bdf8 !important;
            color: #ffffff !important;
            transform: translateX(2px);
        }

        [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #991b1b 0%, #ef4444 100%) !important;
            border: 1.5px solid #f87171 !important;
            color: #ffffff !important;
            box-shadow: 0 4px 16px rgba(239, 68, 68, 0.34) !important;
        }

        .sb-project-card {
            background: #0d1322;
            border: 1.5px solid rgba(168, 85, 247, 0.35);
            border-radius: 12px;
            padding: 12px 13px;
            margin-top: 6px;
        }

        .sb-project-heading {
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 10px;
        }

        .sb-meta-row {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 6px;
            font-size: 12.5px;
            color: #e2e8f0;
            margin-bottom: 8px;
        }

        .sb-meta-label {
            font-weight: 700;
            color: #f8fafc;
        }

        .sb-pill-green {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            color: #34d399;
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid #10b981;
            padding: 2px 8px;
            border-radius: 6px;
        }

        .sb-pill-cyan {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            color: #38bdf8;
            background: rgba(14, 165, 233, 0.15);
            border: 1px solid #0ea5e9;
            padding: 2px 8px;
            border-radius: 6px;
        }

        .sb-pill-amber {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            color: #fbbf24;
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid #f59e0b;
            padding: 2px 8px;
            border-radius: 6px;
        }

        .sb-status-ok {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-top: 10px;
            padding: 9px 12px;
            border-radius: 10px;
            background: rgba(6, 78, 59, 0.36);
            border: 1.5px solid #10b981;
            box-shadow: 0 0 14px rgba(16, 185, 129, 0.16);
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            color: #34d399;
        }

        .sb-status-err {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-top: 10px;
            padding: 9px 12px;
            border-radius: 10px;
            background: rgba(127, 29, 29, 0.38);
            border: 1.5px solid #f43f5e;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            color: #fda4af;
        }

        .sb-footer-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-top: 14px;
            padding-top: 10px;
            border-top: 1px solid rgba(56, 189, 248, 0.25);
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #94a3b8;
        }

        .sb-class-badge {
            color: #22d3ee;
            background: rgba(34, 211, 238, 0.12);
            border: 1px solid #22d3ee;
            padding: 2px 8px;
            border-radius: 6px;
            font-weight: 600;
        }

        /* ============================================================
           MAIN AREA BUTTONS & RADIO CONTROLS (HIGH CONTRAST, NO WHITE)
           ============================================================ */
        [data-testid="stMain"] div.stButton > button,
        [data-testid="stMain"] div.stDownloadButton > button {
            background-color: #101a30 !important;
            color: #f8fafc !important;
            border: 1.5px solid #38bdf8 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            transition: all 0.15s ease !important;
        }

        [data-testid="stMain"] div.stButton > button:hover,
        [data-testid="stMain"] div.stDownloadButton > button:hover {
            background-color: #172544 !important;
            border-color: #22d3ee !important;
            color: #ffffff !important;
        }

        [data-testid="stMain"] div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #059669 0%, #10b981 100%) !important;
            border: 1.5px solid #34d399 !important;
            color: #052e16 !important;
            font-weight: 700 !important;
        }

        [data-testid="stRadio"] label,
        [data-testid="stRadio"] div[role="radiogroup"] label p {
            color: #f1f5f9 !important;
            font-weight: 600 !important;
        }

        /* ============================================================
           ALL TABLE BORDERS & TEXT COLORFUL (NO WHITE)
           ============================================================ */
        .soc-table-wrap {
            background: #080d1a;
            border: 2px solid #a855f7;
            border-radius: 14px;
            overflow-x: auto;
            box-shadow:
                0 0 0 1px rgba(56, 189, 248, 0.25),
                0 10px 26px rgba(0, 0, 0, 0.4);
            margin-bottom: 10px;
        }

        table.soc-colorful-table {
            width: 100%;
            border-collapse: collapse;
            font-family: 'Inter', sans-serif;
            font-size: 13.5px;
        }

        table.soc-colorful-table thead th {
            background: #0c152b;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            text-align: left;
            padding: 13px 16px;
            border-bottom: 2px solid #38bdf8;
            border-right: 1px solid rgba(168, 85, 247, 0.35);
            white-space: nowrap;
        }

        table.soc-colorful-table thead th:last-child {
            border-right: none;
        }

        table.soc-colorful-table thead th.num-col {
            text-align: right;
        }

        table.soc-colorful-table tbody tr {
            background: #090f1d;
            border-bottom: 1.5px solid rgba(56, 189, 248, 0.28);
            transition: background 0.15s ease;
        }

        table.soc-colorful-table tbody tr:hover {
            background: #121e3a;
        }

        table.soc-colorful-table tbody tr.soc-row-best {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.16) 0%, rgba(168, 85, 247, 0.08) 55%, rgba(15, 23, 42, 0.9) 100%);
        }

        table.soc-colorful-table tbody td {
            padding: 12px 16px;
            border-right: 1px solid rgba(168, 85, 247, 0.28);
            vertical-align: middle;
            font-weight: 600;
        }

        table.soc-colorful-table tbody td:last-child {
            border-right: none;
        }

        table.soc-colorful-table tbody td.num-col {
            text-align: right;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
        }

        .soc-row-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 999px;
            margin-right: 9px;
        }

        .soc-best-tag {
            display: inline-block;
            margin-left: 8px;
            padding: 2px 7px;
            border-radius: 5px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: #34d399;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid #10b981;
        }

        /* ============================================================
           SOC PANEL & CARD COMPONENTS
           ============================================================ */
        .soc-hero-card {
            background: rgba(11, 17, 32, 0.92);
            border: 1.5px solid rgba(56, 189, 248, 0.35);
            border-radius: 16px;
            padding: 20px 22px;
            margin-bottom: 14px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }

        .soc-hero-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 26px;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
            line-height: 1.2;
        }

        .soc-hero-sub {
            font-size: 13.5px;
            color: #cbd5e1;
            margin: 6px 0 0 0;
        }

        .soc-pill-armed {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 700;
            color: #34d399;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid #10b981;
            padding: 4px 10px;
            border-radius: 999px;
            letter-spacing: 0.04em;
            white-space: nowrap;
        }

        .soc-section-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin: 8px 0 12px 0;
        }

        .soc-section-title {
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 17px;
            font-weight: 700;
            color: #f8fafc;
        }

        .soc-section-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            color: #94a3b8;
        }

        .soc-kpi-card {
            background: rgba(11, 17, 32, 0.92);
            border: 1.5px solid rgba(148, 163, 184, 0.25);
            border-radius: 14px;
            padding: 13px 14px;
            margin-bottom: 12px;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        .soc-kpi-card:hover {
            transform: translateY(-2px);
        }

        .soc-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            margin-bottom: 6px;
        }

        .soc-kpi-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            white-space: nowrap;
        }

        .soc-kpi-icon {
            width: 28px;
            height: 28px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 14px;
            flex-shrink: 0;
        }

        .soc-kpi-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 24px;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.15;
            margin-bottom: 10px;
            white-space: nowrap;
        }

        .soc-kpi-track {
            width: 100%;
            height: 5px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.18);
            overflow: hidden;
            margin-bottom: 8px;
        }

        .soc-kpi-fill {
            height: 100%;
            border-radius: 999px;
        }

        .soc-kpi-foot {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            font-size: 11px;
            color: #cbd5e1;
            white-space: nowrap;
        }

        .soc-panel {
            background: rgba(11, 17, 32, 0.92);
            border: 1.5px solid rgba(56, 189, 248, 0.25);
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }

        .soc-ds-card {
            background: #0d1426;
            border: 1.5px solid rgba(148, 163, 184, 0.28);
            border-radius: 13px;
            padding: 14px 16px;
        }

        .soc-ds-label {
            font-size: 12px;
            color: #e2e8f0;
            font-weight: 500;
        }

        .soc-ds-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 24px;
            font-weight: 700;
            color: #f8fafc;
            margin: 4px 0;
        }

        .soc-ds-sub {
            font-size: 11.5px;
            font-weight: 600;
        }

        .soc-corpus-bar {
            background: #090e1c;
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 12px;
            padding: 12px 14px;
            margin-top: 12px;
        }

        .soc-step-card {
            background: #0d1426;
            border: 1.5px solid rgba(168, 85, 247, 0.32);
            border-radius: 11px;
            padding: 11px 14px;
            display: flex;
            align-items: center;
            gap: 11px;
            margin-bottom: 10px;
            font-size: 13px;
            font-weight: 600;
            color: #f8fafc;
        }

        .soc-step-badge {
            width: 24px;
            height: 24px;
            border-radius: 999px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 700;
            flex-shrink: 0;
        }

        .soc-cap-card {
            background: #0d1426;
            border: 1.5px solid rgba(56, 189, 248, 0.28);
            border-radius: 13px;
            padding: 12px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            transition: border-color 0.15s ease, background 0.15s ease;
        }

        .soc-cap-card:hover {
            border-color: #22d3ee;
            background: #131d36;
        }

        .soc-cap-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .soc-cap-icon {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 17px;
            flex-shrink: 0;
        }

        .soc-cap-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: #f8fafc;
        }

        .soc-cap-desc {
            font-size: 12px;
            color: #cbd5e1;
            margin-top: 2px;
        }

        .soc-comp-footer {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 10px;
            font-size: 12px;
            color: #cbd5e1;
        }

        .footer {
            text-align: center;
            color: #94a3b8;
            padding: 16px 10px 8px 10px;
            font-size: 12px;
            font-family: 'JetBrains Mono', monospace;
        }

        hr {
            margin: 0.85rem 0 !important;
            border-color: rgba(56, 189, 248, 0.2) !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def load_csv(path):
    """Load a CSV report safely."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
        return None


@st.cache_resource
def load_model():
    """Load the existing trained machine learning pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def find_preprocessor(model):
    """Find the fitted preprocessing component inside a pipeline."""
    if hasattr(model, "named_steps"):
        for name, step in model.named_steps.items():
            if "preprocess" in name.lower() or "transform" in name.lower():
                if hasattr(step, "feature_names_in_"):
                    return step
        for step in model.named_steps.values():
            result = find_preprocessor(step)
            if result is not None:
                return result
    return None


def get_expected_features(model):
    """Get the original input feature names expected by the model."""
    preprocessor = find_preprocessor(model)
    if preprocessor is not None:
        return list(preprocessor.feature_names_in_)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    raise ValueError(
        "Could not identify the expected input features. "
        "Please check the saved model pipeline."
    )


def get_column(df, possible_names):
    """Find a column using possible column-name variations."""
    if df is None:
        return None
    for name in possible_names:
        for column in df.columns:
            if str(column).strip().lower() == name.lower():
                return column
    return None


def show_empty_message(message):
    st.info(message)


def format_percentage(value):
    return f"{value:.2f}%"


def render_colorful_table(df, max_rows=None):
    """Render any DataFrame with colorful borders and colorful text on every cell & header."""
    if df is None or df.empty:
        show_empty_message("No tabular data available.")
        return

    view_df = df.head(max_rows).copy() if max_rows else df.copy()
    palette = ["#38bdf8", "#34d399", "#c084fc", "#fbbf24", "#fb7185"]
    border_palette = ["#06b6d4", "#10b981", "#a855f7", "#f59e0b", "#f43f5e"]

    headers_html = []
    for idx, col in enumerate(view_df.columns):
        is_num = pd.api.types.is_numeric_dtype(view_df[col]) and idx > 0
        cls = "num-col" if is_num else ""
        h_color = palette[idx % len(palette)]
        h_border = border_palette[idx % len(border_palette)]
        headers_html.append(
            f'<th class="{cls}" style="color:{h_color}; border-bottom:2px solid {h_border};">{html.escape(str(col))}</th>'
        )

    body_rows_html = []
    for r_idx, (_, row) in enumerate(view_df.iterrows()):
        row_color = palette[r_idx % len(palette)]
        row_border = border_palette[r_idx % len(border_palette)]
        first_val_str = str(row.iloc[0]).strip().lower()
        is_best = r_idx == 0 and any(k in first_val_str for k in ["random forest", "best", "benign"])
        tr_cls = ' class="soc-row-best"' if is_best else ""

        cells_html = []
        for c_idx, col in enumerate(view_df.columns):
            val = row[col]
            col_low = str(col).strip().lower()
            is_num = pd.api.types.is_numeric_dtype(view_df[col]) and c_idx > 0

            if pd.isna(val):
                disp = "—"
            elif isinstance(val, (float, np.floating)):
                disp = f"{float(val):.4f}" if abs(float(val)) < 100 else f"{float(val):,.2f}"
            elif isinstance(val, (int, np.integer)):
                disp = f"{int(val):,}"
            else:
                disp = str(val)

            escaped_disp = html.escape(disp)
            cell_color = palette[(r_idx + c_idx) % len(palette)]
            cell_border = border_palette[(r_idx + c_idx) % len(border_palette)]

            if c_idx == 0:
                best_badge = '<span class="soc-best-tag">BEST</span>' if is_best else ""
                dot_html = f'<span class="soc-row-dot" style="background:{row_color}; box-shadow:0 0 8px {row_color};"></span>'
                cells_html.append(
                    f'<td style="font-weight:700; color:{row_color}; border-right:1px solid {cell_border}88; white-space:nowrap;">{dot_html}{escaped_disp}{best_badge}</td>'
                )
            elif is_num:
                chosen_num_color = cell_color
                if any(t in col_low for t in ["time", "duration", "sec", "loss", "error"]):
                    if r_idx == len(view_df) - 1 and len(view_df) >= 3:
                        chosen_num_color = "#fb7185"
                    elif r_idx == 1:
                        chosen_num_color = "#38bdf8"
                elif is_best:
                    chosen_num_color = "#34d399"

                cells_html.append(
                    f'<td class="num-col" style="color:{chosen_num_color}; border-right:1px solid {cell_border}88;">{escaped_disp}</td>'
                )
            else:
                val_low = disp.strip().lower()
                if "benign" in val_low:
                    cells_html.append(
                        f'<td style="border-right:1px solid {cell_border}88;"><span class="sb-pill-green">{escaped_disp}</span></td>'
                    )
                elif any(w in val_low for w in ["dos", "ddos", "attack", "brute", "xss", "bot", "infiltration", "portscan", "patator", "heartbleed"]):
                    cells_html.append(
                        f'<td style="border-right:1px solid {cell_border}88;"><span class="sb-pill-amber" style="color:#fb7185;border-color:#fb7185;background:rgba(251,113,133,0.14);">{escaped_disp}</span></td>'
                    )
                else:
                    cells_html.append(
                        f'<td style="color:{cell_color}; border-right:1px solid {cell_border}88;">{escaped_disp}</td>'
                    )

        body_rows_html.append(
            f'<tr{tr_cls} style="border-bottom:1.5px solid {row_border}66;">' + "".join(cells_html) + "</tr>"
        )

    table_html = (
        '<div class="soc-table-wrap"><table class="soc-colorful-table">'
        "<thead><tr>" + "".join(headers_html) + "</tr></thead>"
        "<tbody>" + "".join(body_rows_html) + "</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_soc_banner(title, subtitle, badge_text="SYSTEM ARMED • CICIDS2017"):
    """Render a consistent SOC page header card."""
    st.markdown(
        f"""
        <div class="soc-hero-card">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;">
                <div>
                    <div style="display:flex; align-items:center; flex-wrap:wrap; gap:10px;">
                        <h1 class="soc-hero-title">{title}</h1>
                        <span class="soc-pill-armed">● {badge_text}</span>
                    </div>
                    <p class="soc-hero-sub">{subtitle}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card_soc(
    label,
    value_str,
    pct_float,
    left_note,
    right_note,
    accent_hex,
    icon_char,
):
    """Render a bordered SOC KPI card with progress bar and footer notes."""
    clamped = max(0.0, min(100.0, float(pct_float)))
    st.markdown(
        f"""
        <div class="soc-kpi-card" style="border-color: {accent_hex}; box-shadow: 0 0 18px {accent_hex}18;">
            <div class="soc-kpi-top">
                <span class="soc-kpi-label" style="color: {accent_hex};">{label}</span>
                <span class="soc-kpi-icon" style="background: {accent_hex}20; border: 1px solid {accent_hex}; color: {accent_hex};">{icon_char}</span>
            </div>
            <div class="soc-kpi-val">{value_str}</div>
            <div class="soc-kpi-track">
                <div class="soc-kpi-fill" style="width: {clamped:.1f}%; background: {accent_hex};"></div>
            </div>
            <div class="soc-kpi-foot">
                <span>{left_note}</span>
                <span style="color: {accent_hex}; font-family: 'JetBrains Mono', monospace; font-size: 11px;">{right_note}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_soc(fig, height=280, showlegend=False):
    """Apply colorful, high-contrast SOC styling so all graph text is clearly visible."""
    is_dark = st.session_state.get("chart_theme", "Plotly dark") == "Plotly dark"

    title_col = "#38bdf8" if is_dark else "#0284c7"
    x_title_col = "#34d399" if is_dark else "#059669"
    y_title_col = "#c084fc" if is_dark else "#7e22ce"
    tick_col = "#f8fafc" if is_dark else "#0f172a"
    bar_text_col = "#ffffff" if is_dark else "#0f172a"
    plot_bg = "rgba(9, 15, 29, 0.72)" if is_dark else "rgba(241, 245, 249, 0.95)"
    grid_col = "rgba(56, 189, 248, 0.16)" if is_dark else "rgba(15, 23, 42, 0.14)"

    colorful_palette = [
        "#38bdf8",
        "#10b981",
        "#c084fc",
        "#fbbf24",
        "#fb7185",
        "#22d3ee",
        "#a3e635",
    ]

    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=44, b=18),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor=plot_bg,
        colorway=colorful_palette,
        font=dict(color=tick_col, family="JetBrains Mono, Inter, sans-serif", size=12),
        title=dict(
            font=dict(color=title_col, family="Space Grotesk, sans-serif", size=15),
        ),
        xaxis=dict(
            title=dict(font=dict(color=x_title_col, family="JetBrains Mono, sans-serif", size=12)),
            tickfont=dict(color="#38bdf8" if is_dark else "#0369a1", size=11),
            gridcolor=grid_col,
            zerolinecolor=grid_col,
            linecolor="rgba(56, 189, 248, 0.35)",
        ),
        yaxis=dict(
            title=dict(font=dict(color=y_title_col, family="JetBrains Mono, sans-serif", size=12)),
            tickfont=dict(color="#fbbf24" if is_dark else "#b45309", size=11),
            gridcolor=grid_col,
            zerolinecolor=grid_col,
            linecolor="rgba(168, 85, 247, 0.35)",
        ),
        legend=dict(
            bgcolor="rgba(11, 19, 43, 0.9)" if is_dark else "rgba(255, 255, 255, 0.92)",
            bordercolor="#38bdf8",
            borderwidth=1,
            font=dict(color="#f8fafc" if is_dark else "#0f172a", size=11.5),
        ),
        hoverlabel=dict(
            bgcolor="#0b132b",
            bordercolor="#22d3ee",
            font=dict(color="#34d399", family="JetBrains Mono, monospace", size=12),
        ),
        uniformtext=dict(mode="show", minsize=10),
        showlegend=showlegend,
    )

    fig.update_traces(
        textfont=dict(color=bar_text_col, family="JetBrains Mono, monospace", size=11.5),
        cliponaxis=False,
    )
    return fig


def extract_metric_from_df(df, keywords, default_val):
    """Extract a metric percentage from final_model_metrics.csv if available."""
    if df is None or df.empty:
        return default_val
    for _, row in df.iterrows():
        row_text = " ".join(str(v).lower() for v in row.values)
        if any(k in row_text for k in keywords):
            for val in row.values:
                try:
                    num = float(str(val).replace("%", "").strip())
                    if 0 <= num <= 1:
                        return num * 100.0
                    if 0 <= num <= 100:
                        return num
                except ValueError:
                    continue
    return default_val


# ============================================================
# 5. LOAD REPORTS
# ============================================================

model_comparison = load_csv(MODEL_COMPARISON_PATH)
classification_report = load_csv(CLASSIFICATION_PATH)
confusion_matrix = load_csv(CONFUSION_PATH)
feature_importance = load_csv(FEATURE_IMPORTANCE_PATH)
imbalance_report = load_csv(IMBALANCE_PATH)
final_metrics = load_csv(METRICS_PATH)
demo_predictions = load_csv(DEMO_PREDICTIONS_PATH)
prediction_distribution = load_csv(PREDICTION_DISTRIBUTION_PATH)


# ============================================================
# 6. COLORFUL SIDEBAR NAVIGATION
# ============================================================

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"

if "chart_theme" not in st.session_state:
    st.session_state["chart_theme"] = "Plotly dark"

st.sidebar.markdown(
    """
    <div class="sb-brand-header">
        <div class="sb-shield-badge">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#22d3ee" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
            </svg>
        </div>
        <div>
            <div class="sb-brand-title">Network Security</div>
            <div class="sb-brand-sub">Machine Learning Intrusion Detection</div>
        </div>
    </div>
    <div class="sb-section-cap">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2.2">
            <circle cx="12" cy="12" r="3"></circle>
            <circle cx="5" cy="5" r="2" stroke="#f43f5e"></circle>
            <circle cx="19" cy="5" r="2" stroke="#34d399"></circle>
            <circle cx="5" cy="19" r="2" stroke="#fbbf24"></circle>
            <circle cx="19" cy="19" r="2" stroke="#a855f7"></circle>
        </svg>
        <span>NAVIGATION</span>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_items = [
    ("Overview", "◉"),
    ("Intrusion Detection", "◎"),
    ("Traffic Analysis", "〰️"),
    ("Model Insights", "✦"),
    ("Prediction Reports", "📄"),
]

for label, glyph in nav_items:
    is_active = st.session_state["active_page"] == label
    if st.sidebar.button(
        f"{glyph}  {label}",
        key=f"sb_nav_{label}",
        type="primary" if is_active else "secondary",
        use_container_width=True,
    ):
        st.session_state["active_page"] = label
        st.rerun()

page = st.session_state["active_page"]

st.sidebar.markdown(
    """
    <style>
        [data-testid="stSidebar"] div.stButton:nth-of-type(2) > button:not([kind="primary"]) {
            border-left: 3.5px solid #f59e0b !important;
            color: #fde68a !important;
        }
        [data-testid="stSidebar"] div.stButton:nth-of-type(3) > button:not([kind="primary"]) {
            border-left: 3.5px solid #38bdf8 !important;
            color: #bae6fd !important;
        }
        [data-testid="stSidebar"] div.stButton:nth-of-type(4) > button:not([kind="primary"]) {
            border-left: 3.5px solid #a855f7 !important;
            background: rgba(88, 28, 135, 0.28) !important;
            color: #e9d5ff !important;
        }
        [data-testid="stSidebar"] div.stButton:nth-of-type(5) > button:not([kind="primary"]) {
            border-left: 3.5px solid #10b981 !important;
            color: #a7f3d0 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.divider()

model_status_badge = (
    '<div class="sb-status-ok"><span>●</span><span>Trained model file found.</span></div>'
    if MODEL_PATH.exists()
    else '<div class="sb-status-err"><span>●</span><span>Trained model missing.</span></div>'
)

st.sidebar.markdown(
    f"""
    <div class="sb-project-card">
        <div class="sb-project-heading">
            <span style="display:inline-block;width:14px;height:11px;border-radius:3px;background:linear-gradient(135deg,#38bdf8,#a855f7,#f43f5e);"></span>
            <span>Project Information</span>
        </div>
        <div class="sb-meta-row">
            <span class="sb-meta-label">Project:</span>
            <span>Network Intrusion Detection</span>
        </div>
        <div class="sb-meta-row">
            <span class="sb-meta-label">Algorithm:</span>
            <span class="sb-pill-green">Random Forest</span>
        </div>
        <div class="sb-meta-row">
            <span class="sb-meta-label">Dataset:</span>
            <span class="sb-pill-cyan">CICIDS2017</span>
        </div>
        <div class="sb-meta-row" style="margin-bottom:2px;">
            <span class="sb-meta-label">Classes:</span>
            <span class="sb-pill-amber">15</span>
        </div>
        {model_status_badge}
    </div>
    """,
    unsafe_allow_html=True,
)

theme = st.sidebar.selectbox(
    "Chart theme",
    ["Plotly dark", "Plotly white"],
    index=0 if st.session_state["chart_theme"] == "Plotly dark" else 1,
    key="sb_chart_theme",
)
st.session_state["chart_theme"] = theme
plot_theme = "plotly_dark" if theme == "Plotly dark" else "plotly_white"

st.sidebar.markdown(
    """
    <div class="sb-footer-bar">
        <span>SOC-IDS v2.4</span>
        <span class="sb-class-badge">15-CLASS</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 7. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.markdown(
        """
        <div class="soc-hero-card">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:14px;">
                <div>
                    <div style="display:flex; align-items:center; flex-wrap:wrap; gap:10px;">
                        <h1 class="soc-hero-title">Network Intrusion Detection Dashboard</h1>
                        <span class="soc-pill-armed">● SYSTEM ARMED • CICIDS2017</span>
                    </div>
                    <p class="soc-hero-sub">Monitor network traffic, identify malicious activity, and explore ML model performance.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    act_col1, act_col2, _ = st.columns([1.3, 1.0, 3.7])
    with act_col1:
        if st.button("⚡ Live Scanner", key="hero_live_scanner", type="primary", use_container_width=True):
            st.session_state["active_page"] = "Intrusion Detection"
            st.rerun()
    with act_col2:
        if st.button("⬇️ CSV Reports", key="hero_csv_reports", use_container_width=True):
            st.session_state["active_page"] = "Prediction Reports"
            st.rerun()

    # --- Model Performance (Single 4-Column Row) ---
    st.markdown(
        """
        <div class="soc-section-header">
            <div class="soc-section-title">
                <span style="color:#34d399;">〰️</span>
                <span>Model Performance</span>
            </div>
            <div class="soc-section-meta">Random Forest • Held-Out Test Evaluation</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    acc_val = extract_metric_from_df(final_metrics, ["accuracy"], 98.51)
    prec_val = extract_metric_from_df(final_metrics, ["precision", "macro_precision"], 90.08)
    rec_val = extract_metric_from_df(final_metrics, ["recall", "macro_recall"], 89.47)
    f1_val = extract_metric_from_df(final_metrics, ["f1", "macro_f1"], 89.45)

    m_c1, m_c2, m_c3, m_c4 = st.columns(4)
    with m_c1:
        render_kpi_card_soc(
            "ACCURACY",
            f"{acc_val:.2f}%",
            acc_val,
            "Test Set",
            "13,043 flows",
            "#10b981",
            "◎",
        )
    with m_c2:
        render_kpi_card_soc(
            "MACRO PRECISION",
            f"{prec_val:.2f}%",
            prec_val,
            "Low False Alarms",
            "15-Class Macro",
            "#06b6d4",
            "⌖",
        )
    with m_c3:
        render_kpi_card_soc(
            "MACRO RECALL",
            f"{rec_val:.2f}%",
            rec_val,
            "Threat Detection",
            "15-Class Macro",
            "#8b5cf6",
            "❖",
        )
    with m_c4:
        render_kpi_card_soc(
            "MACRO F1-SCORE",
            f"{f1_val:.2f}%",
            f1_val,
            "Harmonic Mean",
            "Balanced",
            "#f59e0b",
            "🏅",
        )

    # --- Dataset Overview ---
    train_count = 52168
    test_count = 13043
    num_classes = 15

    if imbalance_report is not None:
        c_col = get_column(imbalance_report, ["Class", "Label", "Attack", "Attack Type"])
        n_col = get_column(imbalance_report, ["Count", "Samples", "Records", "Training Count"])
        if c_col and n_col:
            num_classes = len(imbalance_report)
            parsed_sum = pd.to_numeric(imbalance_report[n_col], errors="coerce").sum()
            if pd.notna(parsed_sum) and parsed_sum > 0:
                train_count = int(parsed_sum)

    total_corpus = train_count + test_count
    train_pct = (train_count / max(1, total_corpus)) * 100.0
    test_pct = 100.0 - train_pct

    st.markdown(
        f"""
        <div class="soc-panel">
            <div class="soc-section-header" style="margin-top:0;">
                <div class="soc-section-title">
                    <span style="color:#38bdf8;">🗄️</span>
                    <span>Dataset Overview</span>
                </div>
                <span class="sb-pill-cyan">Show {num_classes} Classes</span>
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:14px;">
                <div class="soc-ds-card" style="border-color:#38bdf8;">
                    <div class="soc-ds-label">Training Records</div>
                    <div class="soc-ds-num">{train_count:,}</div>
                    <div class="soc-ds-sub" style="color:#38bdf8;">{train_pct:.0f}% Stratified</div>
                </div>
                <div class="soc-ds-card" style="border-color:#10b981;">
                    <div class="soc-ds-label">Testing Records</div>
                    <div class="soc-ds-num">{test_count:,}</div>
                    <div class="soc-ds-sub" style="color:#34d399;">{test_pct:.0f}% Held-Out</div>
                </div>
                <div class="soc-ds-card" style="border-color:#f43f5e;">
                    <div class="soc-ds-label">Attack Categories</div>
                    <div class="soc-ds-num">{num_classes}</div>
                    <div class="soc-ds-sub" style="color:#fb7185;">{max(0, num_classes - 1)} Attacks + Benign</div>
                </div>
            </div>
            <div class="soc-corpus-bar">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
                    <span style="font-family:'JetBrains Mono',monospace; font-size:11.5px; color:#e2e8f0; font-weight:700;">
                        TOTAL CORPUS: <span style="color:#f8fafc;">{total_corpus:,} FLOWS</span>
                    </span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:11.5px; color:#38bdf8;">
                        {train_pct:.0f}% TRAIN &nbsp;|&nbsp; <span style="color:#34d399;">{test_pct:.0f}% TEST</span>
                    </span>
                </div>
                <div style="display:flex; height:6px; border-radius:999px; overflow:hidden; background:rgba(148,163,184,0.18);">
                    <div style="width:{train_pct:.1f}%; background:linear-gradient(90deg,#38bdf8,#6366f1);"></div>
                    <div style="width:{test_pct:.1f}%; background:#10b981;"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Selected Model & Pipeline ---
    artifact_pill = (
        '<span class="sb-pill-green">✓ Trained model file found.</span>'
        if MODEL_PATH.exists()
        else '<span class="sb-status-err" style="margin-top:0;">● Model file missing.</span>'
    )
    size_caption = (
        f"Artifact size: {MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB"
        if MODEL_PATH.exists()
        else "Place final_random_forest_pipeline.joblib inside models/"
    )

    st.markdown(
        f"""
        <div class="soc-panel">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:14px;">
                <div style="display:flex; align-items:center; gap:12px;">
                    <div class="soc-kpi-icon" style="width:38px;height:38px;background:rgba(16,185,129,0.16);border:1px solid #10b981;color:#34d399;">🌲</div>
                    <div>
                        <div style="font-family:'Space Grotesk',sans-serif; font-size:16px; font-weight:700; color:#f8fafc;">
                            Selected Model: Random Forest Classifier
                        </div>
                        <div style="font-size:12px; color:#cbd5e1;">
                            Hyperparameter-tuned ML pipeline (numerical &amp; categorical preprocessing) • {size_caption}
                        </div>
                    </div>
                </div>
                {artifact_pill}
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:10.5px; letter-spacing:0.1em; color:#94a3b8; margin-bottom:10px;">
                MODEL DEVELOPMENT PIPELINE
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px;">
                <div class="soc-step-card">
                    <span class="soc-step-badge" style="background:rgba(56,189,248,0.2);border:1px solid #38bdf8;color:#38bdf8;">1</span>
                    <span>Baseline model comparison</span>
                </div>
                <div class="soc-step-card">
                    <span class="soc-step-badge" style="background:rgba(56,189,248,0.2);border:1px solid #38bdf8;color:#38bdf8;">2</span>
                    <span>Randomized hyperparameter search</span>
                </div>
                <div class="soc-step-card">
                    <span class="soc-step-badge" style="background:rgba(168,85,247,0.22);border:1px solid #a855f7;color:#c084fc;">3</span>
                    <span>Stratified cross-validation</span>
                </div>
                <div class="soc-step-card" style="border-color:#10b981; background:rgba(6,78,59,0.25);">
                    <span class="soc-step-badge" style="background:rgba(16,185,129,0.28);border:1px solid #10b981;color:#34d399;">4</span>
                    <span style="color:#34d399;">Final held-out test evaluation</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Model Comparison ---
    st.markdown('<div class="soc-panel" style="border-color:rgba(168,85,247,0.45);">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="soc-section-header" style="margin-top:0;">
            <div class="soc-section-title">
                <span style="color:#a855f7;">📊</span>
                <span>Model Comparison</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_comparison is not None:
        view_mode = st.radio(
            "Model comparison view",
            ["Table View", "Chart View"],
            horizontal=True,
            label_visibility="collapsed",
            key="ov_comp_view",
        )

        if view_mode == "Table View":
            render_colorful_table(model_comparison)
            st.markdown(
                """
                <div class="soc-comp-footer">
                    <span>Random Forest leads macro &amp; weighted F1 across held-out evaluation</span>
                    <span style="color:#38bdf8; font-family:'JetBrains Mono',monospace;">Pipeline: final_random_forest_pipeline.joblib</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            numeric_columns = model_comparison.select_dtypes(include=np.number).columns.tolist()
            if numeric_columns:
                model_column = model_comparison.columns[0]
                selected_metric = st.selectbox(
                    "Select metric",
                    numeric_columns,
                    key="overview_comparison_metric",
                )
                fig = px.bar(
                    model_comparison,
                    x=model_column,
                    y=selected_metric,
                    color=model_column,
                    title=f"Model Comparison — {selected_metric}",
                    text_auto=".4f",
                    template=plot_theme,
                )
                fig = style_plotly_soc(fig, height=260, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
    else:
        show_empty_message("Model comparison report is unavailable.")

    st.markdown("</div>", unsafe_allow_html=True)

    # --- Project Capabilities ---
    st.markdown('<div class="soc-panel" style="border-color:rgba(245,158,11,0.4);">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="soc-section-header" style="margin-top:0;">
            <div class="soc-section-title">
                <span style="color:#fbbf24;">✦</span>
                <span>Project Capabilities</span>
            </div>
            <div class="soc-section-meta">SOC MODULES</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    capabilities = [
        ("Intrusion Detection", "Analyze uploaded network traffic and predict attack categories.", "🔍", "#06b6d4", "Intrusion Detection"),
        ("Traffic Analysis", "Explore traffic patterns and attack distributions.", "📊", "#8b5cf6", "Traffic Analysis"),
        ("Model Insights", "Inspect feature importance, classification report, and confusion matrix.", "🧠", "#10b981", "Model Insights"),
        ("Prediction Reports", "Download batch predictions, class distributions, and probability summaries.", "📄", "#f59e0b", "Prediction Reports"),
    ]

    for cap_title, cap_desc, cap_icon, cap_hex, target_page in capabilities:
        c_card, c_btn = st.columns([4.7, 1.1])
        with c_card:
            st.markdown(
                f"""
                <div class="soc-cap-card" style="border-color:{cap_hex}88; margin-bottom:6px;">
                    <div class="soc-cap-left">
                        <div class="soc-cap-icon" style="background:{cap_hex}20; border:1px solid {cap_hex}; color:{cap_hex};">{cap_icon}</div>
                        <div>
                            <div class="soc-cap-title">{cap_title}</div>
                            <div class="soc-cap-desc">{cap_desc}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_btn:
            if st.button("Open →", key=f"cap_go_{target_page}", use_container_width=True):
                st.session_state["active_page"] = target_page
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# 8. INTRUSION DETECTION PAGE
# ============================================================

elif page == "Intrusion Detection":

    render_soc_banner(
        "🔍 Intrusion Detection",
        "Upload network traffic CSV records and classify flows using the trained Random Forest pipeline.",
        badge_text="CLASSIFIER READY",
    )

    st.warning(
        "Upload data with the same original feature columns used during model training. Do not include the target Label column."
    )

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload network traffic CSV",
        type=["csv"],
        help="Upload a CSV file containing the expected model input features.",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)

            st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
            st.subheader("Uploaded Dataset")
            st.caption(f"Records: {input_df.shape[0]:,} | Columns: {input_df.shape[1]}")
            render_colorful_table(input_df, max_rows=10)
            st.markdown("</div>", unsafe_allow_html=True)

            model = load_model()
            expected_features = get_expected_features(model)

            missing_features = [
                feature for feature in expected_features if feature not in input_df.columns
            ]
            extra_features = [
                column for column in input_df.columns if column not in expected_features
            ]

            if missing_features:
                st.error(f"Your file is missing {len(missing_features)} required model features.")
                with st.expander("View missing features"):
                    st.write(missing_features)
            else:
                if extra_features:
                    st.info(f"{len(extra_features)} extra columns will be ignored.")

                if st.button("🚀 Run Intrusion Detection", type="primary", use_container_width=True):
                    with st.spinner("Analyzing network traffic..."):
                        prediction_input = input_df[expected_features].copy()
                        predictions = model.predict(prediction_input)

                        result_df = input_df.copy()
                        result_df["Predicted_Label"] = predictions

                        if hasattr(model, "predict_proba"):
                            probabilities = model.predict_proba(prediction_input)
                            result_df["Max_Class_Probability"] = probabilities.max(axis=1)

                        st.session_state["latest_predictions"] = result_df
                        st.session_state["latest_upload_name"] = uploaded_file.name

                    st.success("Network traffic classification completed!")

            if "latest_predictions" in st.session_state:
                result_df = st.session_state["latest_predictions"]
                total_records = len(result_df)
                label_column = "Predicted_Label"

                benign_count = (
                    result_df[label_column].astype(str).str.lower().eq("benign").sum()
                )
                attack_count = total_records - benign_count
                benign_pct = (benign_count / max(1, total_records)) * 100.0
                attack_pct = (attack_count / max(1, total_records)) * 100.0

                st.markdown('<div class="soc-section-title" style="margin:12px 0;">📈 Prediction Summary</div>', unsafe_allow_html=True)
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card_soc("TOTAL RECORDS", f"{total_records:,}", 100.0, "Scored Flows", "100%", "#06b6d4", "📦")
                with k2:
                    render_kpi_card_soc("BENIGN RECORDS", f"{benign_count:,}", benign_pct, "Normal Traffic", f"{benign_pct:.1f}%", "#10b981", "🛡️")
                with k3:
                    render_kpi_card_soc("ATTACK RECORDS", f"{attack_count:,}", attack_pct, "Flagged Flows", f"{attack_pct:.1f}%", "#f43f5e", "🚨")

                st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
                distribution = (
                    result_df[label_column]
                    .value_counts()
                    .rename_axis("Attack Category")
                    .reset_index(name="Records")
                )

                fig = px.bar(
                    distribution,
                    x="Attack Category",
                    y="Records",
                    color="Attack Category",
                    text="Records",
                    title="Predicted Network Traffic Categories",
                    template=plot_theme,
                )
                fig = style_plotly_soc(fig, height=260, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
                st.subheader("Detailed Predictions")
                render_colorful_table(result_df, max_rows=50)

                csv_data = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Prediction Results",
                    data=csv_data,
                    file_name="network_intrusion_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                if "Max_Class_Probability" in result_df.columns:
                    st.caption(
                        "Max class probability is the model's highest predicted class probability. "
                        "It is not a calibrated measure of certainty."
                    )
                st.markdown("</div>", unsafe_allow_html=True)

        except Exception as error:
            st.error(f"An error occurred while processing the file: {error}")


# ============================================================
# 9. TRAFFIC ANALYSIS PAGE
# ============================================================

elif page == "Traffic Analysis":

    render_soc_banner(
        "📊 Traffic Analysis",
        "Explore the training dataset's attack distribution, class imbalance, and feature separability.",
        badge_text="TRAFFIC TELEMETRY",
    )

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Attack Class Distribution")

    if imbalance_report is not None:
        class_column = get_column(imbalance_report, ["Class", "Label", "Attack", "Attack Type"])
        count_column = get_column(imbalance_report, ["Count", "Samples", "Records", "Training Count"])

        if class_column is not None and count_column is not None:
            plot_df = imbalance_report.copy()
            plot_df[count_column] = pd.to_numeric(plot_df[count_column], errors="coerce")
            plot_df = plot_df.dropna(subset=[count_column]).sort_values(count_column, ascending=False)

            c1, c2 = st.columns(2)
            with c1:
                render_kpi_card_soc("ATTACK CATEGORIES", str(len(plot_df)), 100.0, "CICIDS2017", "Multi-Class", "#a855f7", "🏷️")
            with c2:
                total_tr = int(plot_df[count_column].sum())
                render_kpi_card_soc("TRAINING RECORDS", f"{total_tr:,}", 100.0, "Stratified Split", "Flows", "#06b6d4", "📦")

            fig_bar = px.bar(
                plot_df,
                x=class_column,
                y=count_column,
                color=class_column,
                title="Training Records per Attack Category",
                template=plot_theme,
            )
            fig_bar = style_plotly_soc(fig_bar, height=280, showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

            fig_pie = px.pie(
                plot_df,
                names=class_column,
                values=count_column,
                title="Training Dataset Class Distribution",
                hole=0.42,
                template=plot_theme,
            )
            fig_pie = style_plotly_soc(fig_pie, height=290, showlegend=True)
            fig_pie.update_traces(textinfo="label+percent", textfont=dict(color="#ffffff", size=11.5))
            st.plotly_chart(fig_pie, use_container_width=True)

            st.subheader("Class Distribution Details")
            render_colorful_table(plot_df)
        else:
            st.warning("Could not identify the class and count columns in the imbalance report.")
            render_colorful_table(imbalance_report)
    else:
        show_empty_message("Class imbalance report was not found.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Web Attack Feature Separability")

    web_attack_path = REPORTS_DIR / "web_attack_feature_separability.csv"
    web_attack_df = load_csv(web_attack_path)

    if web_attack_df is not None:
        st.write("Compares individual numerical features for Web Attack Brute Force and Web Attack XSS.")
        render_colorful_table(web_attack_df, max_rows=20)

        feature_column = get_column(web_attack_df, ["Feature"])
        score_column = get_column(web_attack_df, ["Separation_Score", "ROC_AUC"])

        if feature_column and score_column:
            chart_df = web_attack_df.head(15)
            fig_sep = px.bar(
                chart_df,
                x=score_column,
                y=feature_column,
                orientation="h",
                color=feature_column,
                title="Individual Feature Separation Scores",
                template=plot_theme,
            )
            fig_sep.update_layout(yaxis={"categoryorder": "total ascending"})
            fig_sep = style_plotly_soc(fig_sep, height=280, showlegend=False)
            st.plotly_chart(fig_sep, use_container_width=True)

            st.caption("Individual feature scores do not represent the performance of the complete model.")
    else:
        show_empty_message("Web attack separability report is unavailable.")
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# 10. MODEL INSIGHTS PAGE
# ============================================================

elif page == "Model Insights":

    render_soc_banner(
        "🧠 Model Insights",
        "Inspect feature importance, per-class evaluation metrics, and confusion matrix outputs.",
        badge_text="RANDOM FOREST • INSIGHTS",
    )

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Feature Importance")

    if feature_importance is not None:
        feature_column = get_column(feature_importance, ["Feature", "Feature Name", "Feature_Name"])
        importance_column = get_column(feature_importance, ["Importance", "Feature Importance", "Importance Score"])

        if feature_column and importance_column:
            feature_df = feature_importance.copy()
            feature_df[importance_column] = pd.to_numeric(feature_df[importance_column], errors="coerce")
            feature_df = feature_df.dropna(subset=[importance_column]).sort_values(importance_column, ascending=False)

            top_n = st.slider(
                "Number of important features",
                min_value=5,
                max_value=min(30, len(feature_df)),
                value=min(15, len(feature_df)),
            )
            top_features = feature_df.head(top_n)

            fig_imp = px.bar(
                top_features,
                x=importance_column,
                y=feature_column,
                orientation="h",
                color=feature_column,
                title=f"Top {top_n} Important Features",
                template=plot_theme,
            )
            fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
            fig_imp = style_plotly_soc(fig_imp, height=290, showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)

            render_colorful_table(top_features)
        else:
            st.warning("Could not identify feature and importance columns.")
            render_colorful_table(feature_importance)
    else:
        show_empty_message("Feature importance report was not found.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Classification Report")

    if classification_report is not None:
        render_colorful_table(classification_report)
        st.caption(
            "Precision, recall, and F1-score are class-level evaluation measures. "
            "Small test supports can make individual rare-class results unstable."
        )
    else:
        show_empty_message("Classification report was not found.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Confusion Matrix")

    if confusion_matrix is not None:
        try:
            matrix = confusion_matrix.copy()
            if matrix.shape[1] > 1:
                numeric_matrix = matrix.apply(pd.to_numeric, errors="coerce")
                if numeric_matrix.notna().all().all():
                    fig_cm = px.imshow(
                        numeric_matrix,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale="Tealgrn" if plot_theme == "plotly_dark" else "Blues",
                        title="Actual vs Predicted Classes",
                        template=plot_theme,
                    )
                    fig_cm.update_layout(xaxis_title="Predicted Class", yaxis_title="Actual Class")
                    fig_cm = style_plotly_soc(fig_cm, height=340, showlegend=False)
                    fig_cm.update_traces(textfont=dict(color="#ffffff", size=11.5))
                    st.plotly_chart(fig_cm, use_container_width=True)
                else:
                    render_colorful_table(confusion_matrix)
            else:
                render_colorful_table(confusion_matrix)
        except Exception as error:
            st.warning(f"Could not create confusion matrix chart: {error}")
            render_colorful_table(confusion_matrix)
    else:
        show_empty_message("Confusion matrix report was not found.")

    confusion_image = REPORTS_DIR / "confusion_matrix.png"
    if confusion_image.exists():
        st.subheader("Saved Confusion Matrix Image")
        st.image(str(confusion_image), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# 11. PREDICTION REPORTS PAGE
# ============================================================

elif page == "Prediction Reports":

    render_soc_banner(
        "📁 Prediction Reports",
        "Review generated batch predictions, class distributions, probability summaries, and project CSV reports.",
        badge_text="AUDIT & EXPORTS",
    )

    if "latest_predictions" in st.session_state:
        st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
        st.subheader("Latest Dashboard Predictions")
        latest_df = st.session_state["latest_predictions"]
        st.caption(f"Source file: {st.session_state.get('latest_upload_name', 'Uploaded CSV')}")
        render_colorful_table(latest_df, max_rows=50)
        st.download_button(
            "⬇️ Download Latest Predictions",
            data=latest_df.to_csv(index=False).encode("utf-8"),
            file_name="latest_predictions.csv",
            mime="text/csv",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Existing Demo Predictions")
    if demo_predictions is not None:
        st.caption("Predictions from the project's 10-record demonstration dataset.")
        render_colorful_table(demo_predictions)
        st.download_button(
            "⬇️ Download Demo Predictions",
            data=demo_predictions.to_csv(index=False).encode("utf-8"),
            file_name="demo_traffic_predictions.csv",
            mime="text/csv",
        )
    else:
        show_empty_message("Existing demo prediction report was not found.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Prediction Class Distribution")
    if prediction_distribution is not None:
        render_colorful_table(prediction_distribution)
    else:
        show_empty_message("Prediction distribution report was not found.")
    st.markdown("</div>", unsafe_allow_html=True)

    probability_path = REPORTS_DIR / "prediction_probability_summary.csv"
    probability_df = load_csv(probability_path)

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Prediction Probability Summary")
    if probability_df is not None:
        render_colorful_table(probability_df)
        st.caption("The maximum predicted class probability is not a calibrated measure of prediction certainty.")
    else:
        show_empty_message("Prediction probability summary was not found.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Other Project Reports")

    available_reports = [
        "final_model_metrics.csv",
        "model_comparison.csv",
        "best_random_forest_parameters.csv",
        "random_forest_tuning_results.csv",
        "class_imbalance_report.csv",
        "oversampling_comparison.csv",
        "web_attack_feature_differences.csv",
        "web_attack_feature_means.csv",
        "web_attack_feature_medians.csv",
        "web_attack_feature_separability.csv",
    ]

    found_any = False
    for report_name in available_reports:
        report_path = REPORTS_DIR / report_name
        if report_path.exists():
            found_any = True
            with st.expander(report_name):
                report_df = load_csv(report_path)
                if report_df is not None:
                    render_colorful_table(report_df, max_rows=50)
                    st.download_button(
                        f"Download {report_name}",
                        data=report_path.read_bytes(),
                        file_name=report_name,
                        mime="text/csv",
                        key=f"download_{report_name}",
                    )

    if not found_any:
        show_empty_message("No additional CSV reports found in the reports directory.")
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        NETWORK INTRUSION DETECTION ML PIPELINE • CICIDS2017 • SOC-IDS v2.4
        <br>
        Powered by Python, Streamlit, Scikit-learn &amp; Random Forest
    </div>
    """,
    unsafe_allow_html=True,
)