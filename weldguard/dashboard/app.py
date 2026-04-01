"""WeldGuard Dashboard -- Multimodal Weld Quality Assessment Platform.

Run: streamlit run weldguard/dashboard/app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import cv2
import os
import sys
import pickle
import tempfile
import time
import threading
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from weldguard.config import (
    ARTIFACTS_DIR, SPLITS_DIR, FEATURES_DIR, MODELS_DIR, DEFECT_LABELS,
    SENSOR_NUMERIC_COLS, THERMAL_HOT_THRESH, THERMAL_WARM_THRESH,
    THERMAL_SAMPLE_EVERY,
)
from weldguard.thermal.processor import (
    extract_thermal_channel, apply_thermal_colormap,
    compute_frame_features, process_video, detect_anomaly_frames,
    segment_weld_pool, generate_annotated_video,
    segment_arc_region, segment_trail, compute_trail_features,
    process_video_trail, render_trail_frame,
)
from weldguard.sensor.features import load_sensor_csv, extract_sensor_features
from weldguard.audio.features import extract_audio_features
from weldguard.thermal.features import summarize_thermal_features

st.set_page_config(
    page_title="WeldGuard",
    page_icon="https://img.icons8.com/fluency/48/welding.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════
# CUSTOM CSS -- DARK INDUSTRIAL THEME
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Import fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary: #0a0e17;
    --bg-secondary: #111827;
    --bg-card: #1a1f2e;
    --bg-card-hover: #1f2537;
    --border-color: #2a3042;
    --border-glow: #3b82f6;
    --text-primary: #e2e8f0;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --accent-blue: #3b82f6;
    --accent-cyan: #06b6d4;
    --accent-green: #10b981;
    --accent-red: #ef4444;
    --accent-orange: #f59e0b;
    --accent-purple: #8b5cf6;
    --gradient-blue: linear-gradient(135deg, #3b82f6, #06b6d4);
    --gradient-green: linear-gradient(135deg, #10b981, #06b6d4);
    --gradient-red: linear-gradient(135deg, #ef4444, #f59e0b);
    --shadow-card: 0 4px 24px rgba(0, 0, 0, 0.3);
    --shadow-glow-blue: 0 0 20px rgba(59, 130, 246, 0.15);
    --shadow-glow-green: 0 0 20px rgba(16, 185, 129, 0.15);
    --shadow-glow-red: 0 0 20px rgba(239, 68, 68, 0.15);
}

/* ── Global app styling ── */
.stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

.main .block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

/* ── Sidebar styling ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1524 0%, #111827 100%) !important;
    border-right: 1px solid var(--border-color) !important;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: var(--text-secondary) !important;
}

/* ── Sidebar nav radio buttons ── */
section[data-testid="stSidebar"] .stRadio > div {
    gap: 2px !important;
}

section[data-testid="stSidebar"] .stRadio > div > label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    padding: 8px 12px !important;
    margin: 0 !important;
    transition: all 0.2s ease !important;
    color: var(--text-secondary) !important;
    font-size: 0.9rem !important;
}

section[data-testid="stSidebar"] .stRadio > div > label:hover {
    background: rgba(59, 130, 246, 0.08) !important;
    border-color: rgba(59, 130, 246, 0.2) !important;
    color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] .stRadio > div > label[data-checked="true"],
section[data-testid="stSidebar"] .stRadio > div > label:has(input:checked) {
    background: rgba(59, 130, 246, 0.12) !important;
    border-color: var(--accent-blue) !important;
    color: white !important;
    box-shadow: var(--shadow-glow-blue) !important;
}

/* ── Custom metric cards ── */
div[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
    box-shadow: var(--shadow-card) !important;
    transition: all 0.2s ease !important;
}

div[data-testid="stMetric"]:hover {
    border-color: var(--accent-blue) !important;
    box-shadow: var(--shadow-glow-blue) !important;
    transform: translateY(-1px);
}

div[data-testid="stMetric"] label {
    color: var(--text-muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    font-weight: 600 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-weight: 700 !important;
    font-size: 1.5rem !important;
}

/* ── Headers ── */
h1 {
    color: white !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
    margin-bottom: 0.5rem !important;
}

h2, h3 {
    color: var(--text-primary) !important;
    font-weight: 700 !important;
}

h4 {
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
}

/* ── Page header component ── */
.page-header {
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.08) 0%, rgba(6, 182, 212, 0.08) 100%);
    border: 1px solid rgba(59, 130, 246, 0.15);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
}
.page-header h1 {
    margin: 0 0 4px 0 !important;
    font-size: 1.8rem !important;
}
.page-header p {
    color: var(--text-secondary);
    margin: 0;
    font-size: 0.95rem;
}

/* ── Stat cards ── */
.stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: var(--shadow-card);
    transition: all 0.3s ease;
}
.stat-card:hover {
    border-color: var(--accent-blue);
    box-shadow: var(--shadow-glow-blue);
    transform: translateY(-2px);
}
.stat-card .stat-value {
    font-size: 2rem;
    font-weight: 800;
    background: var(--gradient-blue);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
}
.stat-card .stat-label {
    font-size: 0.8rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-top: 4px;
    font-weight: 600;
}
.stat-card.green .stat-value {
    background: var(--gradient-green);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-card.red .stat-value {
    background: var(--gradient-red);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Prediction banner ── */
.prediction-good {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(6, 182, 212, 0.05) 100%);
    border: 2px solid rgba(16, 185, 129, 0.4);
    border-radius: 16px;
    padding: 24px 32px;
    box-shadow: 0 0 30px rgba(16, 185, 129, 0.1);
}
.prediction-defect {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(245, 158, 11, 0.05) 100%);
    border: 2px solid rgba(239, 68, 68, 0.4);
    border-radius: 16px;
    padding: 24px 32px;
    box-shadow: 0 0 30px rgba(239, 68, 68, 0.1);
}
.prediction-title {
    font-size: 1.5rem;
    font-weight: 800;
    margin-bottom: 8px;
}
.prediction-subtitle {
    color: var(--text-secondary);
    font-size: 0.9rem;
}

/* ── Info cards ── */
.info-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: var(--shadow-card);
}
.info-card h4 {
    margin-top: 0 !important;
    color: var(--text-primary) !important;
}
.info-card p {
    color: var(--text-secondary);
    margin-bottom: 0;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    border: 1px solid var(--border-color) !important;
}

button[kind="primary"], .stButton > button[kind="primary"],
button[data-testid="stFormSubmitButton"] {
    background: var(--gradient-blue) !important;
    border: none !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25) !important;
}

button[kind="primary"]:hover, .stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4) !important;
    transform: translateY(-1px);
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}

details {
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    background: var(--bg-card) !important;
}

/* ── DataFrames ── */
.stDataFrame {
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    overflow: hidden;
}

/* ── Selectboxes & inputs ── */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: var(--bg-secondary);
    border-radius: 10px;
    padding: 4px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    padding: 8px 16px !important;
}

.stTabs [aria-selected="true"] {
    background: var(--accent-blue) !important;
    color: white !important;
}

/* ── Dividers ── */
hr {
    border-color: var(--border-color) !important;
    opacity: 0.5;
}

/* ── Status messages ── */
.stSuccess {
    background: rgba(16, 185, 129, 0.08) !important;
    border: 1px solid rgba(16, 185, 129, 0.3) !important;
    border-radius: 10px !important;
    color: #34d399 !important;
}
.stWarning {
    background: rgba(245, 158, 11, 0.08) !important;
    border: 1px solid rgba(245, 158, 11, 0.3) !important;
    border-radius: 10px !important;
}
.stError {
    background: rgba(239, 68, 68, 0.08) !important;
    border: 1px solid rgba(239, 68, 68, 0.3) !important;
    border-radius: 10px !important;
}
.stInfo {
    background: rgba(59, 130, 246, 0.08) !important;
    border: 1px solid rgba(59, 130, 246, 0.3) !important;
    border-radius: 10px !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 2px dashed var(--border-color) !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

/* ── Progress bar ── */
.stProgress > div > div > div {
    background: var(--gradient-blue) !important;
    border-radius: 8px !important;
}

/* ── Sidebar branding ── */
.sidebar-brand {
    text-align: center;
    padding: 20px 0 16px 0;
    border-bottom: 1px solid var(--border-color);
    margin-bottom: 16px;
}
.sidebar-brand h2 {
    margin: 0;
    font-size: 1.6rem;
    font-weight: 800;
    background: var(--gradient-blue);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.sidebar-brand p {
    color: var(--text-muted);
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 4px 0 0 0;
}

/* ── Model status badge ── */
.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}
.model-badge.online {
    background: rgba(16, 185, 129, 0.15);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.3);
}
.model-badge.offline {
    background: rgba(239, 68, 68, 0.15);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.3);
}

/* ── Nav section labels ── */
.nav-section {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: var(--text-muted);
    padding: 12px 12px 4px 12px;
    font-weight: 700;
}

/* ── Dashboard KPI grid ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 16px;
    margin: 16px 0;
}

/* ── Anomaly tag ── */
.anomaly-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 2px;
}
.anomaly-tag.spike { background: rgba(239, 68, 68, 0.15); color: #f87171; }
.anomaly-tag.drop { background: rgba(59, 130, 246, 0.15); color: #60a5fa; }
.anomaly-tag.spatter { background: rgba(245, 158, 11, 0.15); color: #fbbf24; }
.anomaly-tag.asymmetric { background: rgba(139, 92, 246, 0.15); color: #a78bfa; }

/* ── Comparison card ── */
.compare-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 20px;
    height: 100%;
}
.compare-card.winner {
    border-color: var(--accent-green);
    box-shadow: var(--shadow-glow-green);
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-secondary); }
::-webkit-scrollbar-thumb { background: var(--border-color); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── Footer ── */
.app-footer {
    text-align: center;
    padding: 24px 0;
    color: var(--text-muted);
    font-size: 0.75rem;
    border-top: 1px solid var(--border-color);
    margin-top: 48px;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# DARK PLOTLY TEMPLATE
# ══════════════════════════════════════════════════════
PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,31,46,0.6)",
        font=dict(family="Inter, sans-serif", color="#94a3b8", size=12),
        title=dict(font=dict(color="#e2e8f0", size=16, family="Inter, sans-serif")),
        xaxis=dict(
            gridcolor="rgba(42,48,66,0.6)", zerolinecolor="rgba(42,48,66,0.8)",
            tickfont=dict(color="#64748b"),
        ),
        yaxis=dict(
            gridcolor="rgba(42,48,66,0.6)", zerolinecolor="rgba(42,48,66,0.8)",
            tickfont=dict(color="#64748b"),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
        margin=dict(l=50, r=20, t=50, b=40),
        hoverlabel=dict(bgcolor="#1a1f2e", bordercolor="#3b82f6", font=dict(color="#e2e8f0")),
    )
)


def apply_plotly_theme(fig):
    """Apply dark theme to any Plotly figure."""
    fig.update_layout(PLOTLY_TEMPLATE["layout"])
    return fig


# ══════════════════════════════════════════════════════
# COLORS & CONSTANTS
# ══════════════════════════════════════════════════════
DEFECT_COLORS = {
    "00": "#10b981", "01": "#ef4444", "02": "#f59e0b",
    "06": "#8b5cf6", "07": "#3b82f6", "08": "#f97316", "11": "#06b6d4",
}

THERMAL_OBS_LABELS = {
    "pool_area_spike": "Pool area spike",
    "pool_area_drop": "Pool area drop",
    "high_spatter": "High spatter",
    "asymmetric_pool": "Asymmetric pool",
}
THERMAL_OBS_COLORS = {
    "pool_area_spike": "#ef4444",
    "pool_area_drop": "#3b82f6",
    "high_spatter": "#f59e0b",
    "asymmetric_pool": "#8b5cf6",
}

PAGE_ICONS = {
    "Dashboard": "grid-3x3-gap",
    "Dataset Overview": "database",
    "Sample Explorer": "search",
    "Thermal Analysis": "fire",
    "Trail Analysis": "thermometer-half",
    "Model Performance": "graph-up",
    "Failure Analysis": "exclamation-triangle",
    "Run Inference": "play-circle",
    "Real-Time Detection": "broadcast",
    "Compare Runs": "columns-gap",
}


# ══════════════════════════════════════════════════════
# UI COMPONENTS
# ══════════════════════════════════════════════════════

def page_header(title, subtitle="", icon=""):
    """Render a styled page header."""
    icon_html = f'<span style="font-size:1.6rem;margin-right:10px;">{icon}</span>' if icon else ""
    st.markdown(f"""
    <div class="page-header">
        <h1>{icon_html}{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def stat_card(value, label, variant=""):
    """Render a styled stat card."""
    cls = f"stat-card {variant}" if variant else "stat-card"
    return f"""
    <div class="{cls}">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
    </div>
    """


def render_stat_cards(cards):
    """Render a row of stat cards. cards = [(value, label, variant), ...]"""
    cols = st.columns(len(cards))
    for i, (val, label, *variant) in enumerate(cards):
        v = variant[0] if variant else ""
        with cols[i]:
            st.markdown(stat_card(val, label, v), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# HELPERS (business logic -- unchanged)
# ══════════════════════════════════════════════════════

@st.cache_data
def load_manifest():
    path = ARTIFACTS_DIR / "manifest.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "raw_code" in df.columns:
        df["raw_code"] = df["raw_code"].apply(lambda x: str(int(x)).zfill(2))
    return df

@st.cache_data
def load_all_models():
    """Load both primary (thermal+audio) and boosted (all 3) models."""
    result = {"primary": None, "boosted": None, "label_maps": None}
    try:
        with open(MODELS_DIR / "label_maps.pkl", "rb") as f:
            result["label_maps"] = pickle.load(f)
    except Exception:
        return result

    try:
        with open(MODELS_DIR / "primary_binary_clf.pkl", "rb") as f:
            pbin = pickle.load(f)
        with open(MODELS_DIR / "primary_multi_clf.pkl", "rb") as f:
            pmulti = pickle.load(f)
        with open(MODELS_DIR / "primary_feature_cols.pkl", "rb") as f:
            pcols = pickle.load(f)
        with open(MODELS_DIR / "primary_threshold.pkl", "rb") as f:
            pthresh = pickle.load(f)
        result["primary"] = (pbin, pmulti, pcols, pthresh)
    except Exception:
        pass

    try:
        with open(MODELS_DIR / "boosted_binary_clf.pkl", "rb") as f:
            bbin = pickle.load(f)
        with open(MODELS_DIR / "boosted_multi_clf.pkl", "rb") as f:
            bmulti = pickle.load(f)
        with open(MODELS_DIR / "boosted_feature_cols.pkl", "rb") as f:
            bcols = pickle.load(f)
        with open(MODELS_DIR / "boosted_threshold.pkl", "rb") as f:
            bthresh = pickle.load(f)
        result["boosted"] = (bbin, bmulti, bcols, bthresh)
    except Exception:
        pass

    result["is_fallback"] = False
    if result["primary"] is None and result["boosted"] is None:
        try:
            with open(MODELS_DIR / "binary_clf.pkl", "rb") as f:
                obin = pickle.load(f)
            with open(MODELS_DIR / "multi_clf.pkl", "rb") as f:
                omulti = pickle.load(f)
            with open(MODELS_DIR / "feature_cols.pkl", "rb") as f:
                ocols = pickle.load(f)
            with open(MODELS_DIR / "best_threshold.pkl", "rb") as f:
                othresh = pickle.load(f)
            result["boosted"] = (obin, omulti, ocols, othresh)
            result["primary"] = result["boosted"]
            result["is_fallback"] = True
        except Exception:
            pass

    return result

manifest = load_manifest()
all_models = load_all_models()


def render_annotated_frame(gray, frame_feats, label_text=None):
    """Render a thermal frame with defect overlay annotations."""
    colored = apply_thermal_colormap(gray)
    hot_mask, warm_mask, pool_contour = segment_weld_pool(gray)

    if pool_contour is not None:
        cv2.drawContours(colored, [pool_contour], -1, (0, 255, 0), 2)
        x, y, w, h = cv2.boundingRect(pool_contour)
        cv2.rectangle(colored, (x, y), (x + w, y + h), (0, 255, 0), 1)

    contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    main_area = cv2.contourArea(pool_contour) if pool_contour is not None else 0
    for c in contours:
        a = cv2.contourArea(c)
        if 5 < a < main_area * 0.1:
            M = cv2.moments(c)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(colored, (cx, cy), 8, (0, 0, 255), 2)

    if label_text:
        cv2.putText(colored, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    area_txt = f"Pool: {frame_feats.get('pool_area', 0):.0f}px"
    sym_txt = f"Sym: {frame_feats.get('pool_symmetry', 0):.2f}"
    spt_txt = f"Spatter: {frame_feats.get('spatter_count', 0)}"
    cv2.putText(colored, area_txt, (10, gray.shape[0] - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(colored, sym_txt, (10, gray.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(colored, spt_txt, (10, gray.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return colored


def describe_anomaly(reasons):
    parts = [THERMAL_OBS_LABELS.get(r, r) for r in reasons]
    return " + ".join(parts)


def primary_reason(reasons):
    for r in ["pool_area_spike", "pool_area_drop", "high_spatter", "asymmetric_pool"]:
        if r in reasons:
            return r
    return reasons[0] if reasons else "unknown"


def build_anomaly_map(anomalies):
    amap = {}
    for a in anomalies:
        amap[a["frame_idx"]] = {
            "description": describe_anomaly(a["reasons"]),
            "primary": primary_reason(a["reasons"]),
            "timestamp": a["timestamp"],
            "reasons": a["reasons"],
        }
    return amap


def _compute_derived_and_qt(X_base, feature_cols):
    from sklearn.preprocessing import QuantileTransformer
    feat_map = {n: i for i, n in enumerate(feature_cols) if not n.startswith('inter_')}
    X = X_base.copy()
    pairs = [
        ('th_hot_pixel_ratio_mean', 'a_rms_mean', 'div'),
        ('th_hot_pixel_ratio_mean', 'a_rms_std', 'mul'),
        ('th_spatter_count_mean', 'a_rms_diff_max', 'mul'),
        ('th_pool_area_cv', 'a_rms_std', 'mul'),
        ('th_pool_symmetry_std', 'th_thermal_gradient_std', 'mul'),
        ('th_hot_pixel_ratio_mean', 'th_warm_pixel_ratio_mean', 'div'),
        ('th_hot_pixel_ratio_std', 'th_hot_pixel_ratio_mean', 'div'),
    ]
    derived_vals = []
    for f1, f2, op in pairs:
        if f1 in feat_map and f2 in feat_map:
            if op == 'div':
                v = X[:, feat_map[f1]] / (X[:, feat_map[f2]] + 1e-10)
            else:
                v = X[:, feat_map[f1]] * X[:, feat_map[f2]]
            derived_vals.append(v.reshape(-1, 1))
    anom_feats = ['th_anomaly_count', 'th_area_spike_count', 'th_spatter_anomaly_count', 'th_asymmetry_count']
    anom_idx = [feat_map[f] for f in anom_feats if f in feat_map]
    if anom_idx:
        derived_vals.append(X[:, anom_idx].sum(axis=1).reshape(-1, 1))
    if derived_vals:
        X = np.hstack([X] + derived_vals)
    if X.shape[0] == 1:
        X_qt = np.hstack([X, np.full_like(X, 0.5)])
    else:
        qt = QuantileTransformer(n_quantiles=min(500, X.shape[0]), output_distribution='uniform', random_state=42)
        qt.fit(X)
        X_qt = np.hstack([X, qt.transform(X)])
    return X_qt


def run_inference_on_features(sensor_feats=None, audio_feats=None, thermal_feats=None):
    if all_models["label_maps"] is None:
        return None, None, None, None

    label_maps = all_models["label_maps"]
    has_sensor = sensor_feats and any(
        isinstance(v, (int, float)) and v != 0 for v in sensor_feats.values()
    )

    if has_sensor and all_models["boosted"]:
        binary_clf, multi_clf, feature_cols, threshold = all_models["boosted"]
        model_name = "boosted"
    elif all_models["primary"]:
        binary_clf, multi_clf, feature_cols, threshold = all_models["primary"]
        model_name = "primary"
    elif all_models["boosted"]:
        binary_clf, multi_clf, feature_cols, threshold = all_models["boosted"]
        model_name = "boosted"
    else:
        return None, None, None, None

    all_feats = {}
    if thermal_feats:
        all_feats.update(thermal_feats)
    if sensor_feats:
        all_feats.update(sensor_feats)
    if audio_feats:
        all_feats.update(audio_feats)

    has_interactions = any(c.startswith('inter_') for c in feature_cols)
    n_expected = binary_clf.n_features_in_ if hasattr(binary_clf, 'n_features_in_') else len(feature_cols)

    base_cols = [c for c in feature_cols if not c.startswith('inter_')]
    X_base = np.array([[all_feats.get(c, 0.0) for c in base_cols]])

    if has_interactions or n_expected > len(base_cols):
        X = _compute_derived_and_qt(X_base, feature_cols)
    else:
        X = X_base

    p_defect = float(binary_clf.predict_proba(X)[0, 1])
    pred_enc = int(multi_clf.predict(X)[0])
    pred_code = label_maps["int_to_label"][pred_enc]
    pred_code = str(int(pred_code)).zfill(2)
    is_defect = p_defect >= threshold

    if not is_defect:
        final_code = "00"
    elif pred_code != "00":
        final_code = pred_code
    else:
        proba = multi_clf.predict_proba(X)[0]
        class_order = np.argsort(proba)[::-1]
        fallback_code = None
        for enc_idx in class_order:
            code = label_maps["int_to_label"][int(enc_idx)]
            code = str(int(code)).zfill(2)
            if code != "00":
                fallback_code = code
                break
        final_code = fallback_code if fallback_code else "01"

    present = sum(1 for c in base_cols if c in all_feats)
    total = len(base_cols)
    if present < total:
        print(f"[WeldGuard] Feature coverage: {present}/{total} present, {total - present} defaulted to 0.0")

    return final_code, p_defect, threshold, model_name


# ══════════════════════════════════════════════════════
# IMPROVED UI COMPONENTS
# ══════════════════════════════════════════════════════

def show_prediction_banner(final_code, p_defect, threshold, active_model="unknown"):
    """Show prediction result with styled banner."""
    is_defect = final_code != "00"
    defect_name = DEFECT_LABELS.get(final_code, "unknown")
    color = DEFECT_COLORS.get(final_code, "#3b82f6")

    if is_defect:
        st.markdown(f"""
        <div class="prediction-defect">
            <div class="prediction-title" style="color: {color};">
                DEFECT DETECTED: {final_code} -- {defect_name.replace('_', ' ').title()}
            </div>
            <div class="prediction-subtitle">
                Confidence: {p_defect:.1%} | Threshold: {threshold:.2f} | Model: {active_model}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="prediction-good">
            <div class="prediction-title" style="color: #10b981;">
                GOOD WELD -- No Defects Detected
            </div>
            <div class="prediction-subtitle">
                p(defect): {p_defect:.3f} &lt; threshold {threshold:.2f} | Model: {active_model}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Gauge chart
    col_detail, col_gauge = st.columns([2, 1])
    with col_detail:
        is_fallback = all_models.get("is_fallback", False)
        model_labels = {
            "primary": "Unified Model" if is_fallback else "Primary (Thermal + Audio)",
            "boosted": "Unified Model" if is_fallback else "Boosted (All 3 Modalities)",
        }
        model_label = model_labels.get(active_model, active_model)
        n_feats = len(all_models[active_model][2]) if all_models.get(active_model) else "?"

        st.markdown(f"""
        <div class="info-card">
            <h4>Model Details</h4>
            <p><strong>Active Model:</strong> {model_label} ({n_feats} features)<br>
            <strong>Threshold:</strong> {threshold:.3f}<br>
            <strong>p(defect):</strong> {p_defect:.4f} {'&ge;' if p_defect >= threshold else '&lt;'} {threshold:.3f}<br>
            <strong>Verdict:</strong> <span style="color: {'#ef4444' if is_defect else '#10b981'}; font-weight: 700;">
            {'DEFECT' if is_defect else 'GOOD WELD'}</span></p>
        </div>
        """, unsafe_allow_html=True)

    with col_gauge:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=p_defect,
            number={"suffix": "", "font": {"size": 28, "color": "#e2e8f0"}},
            gauge={
                "axis": {"range": [0, 1], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": "#ef4444" if is_defect else "#10b981"},
                "bgcolor": "rgba(26,31,46,0.8)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, threshold], "color": "rgba(16,185,129,0.12)"},
                    {"range": [threshold, 1], "color": "rgba(239,68,68,0.12)"},
                ],
                "threshold": {
                    "line": {"color": "#3b82f6", "width": 3},
                    "thickness": 0.8,
                    "value": threshold,
                },
            },
            title={"text": "p(defect)", "font": {"size": 14, "color": "#94a3b8"}},
        ))
        fig.update_layout(
            height=200, margin=dict(l=20, r=20, t=30, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def show_timeline_with_click(frame_features, anomalies, anomaly_map, key_prefix, predicted_code=None):
    timestamps = [f["timestamp"] for f in frame_features]
    pool_areas = [f["pool_area"] for f in frame_features]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timestamps, y=pool_areas, name="Pool Area",
        line=dict(color="#3b82f6", width=2),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
    ))

    if anomalies:
        anom_t, anom_areas, anom_texts, anom_colors = [], [], [], []
        for a in anomalies:
            closest = min(frame_features, key=lambda f: abs(f["timestamp"] - a["timestamp"]))
            anom_t.append(a["timestamp"])
            anom_areas.append(closest["pool_area"])
            info = anomaly_map.get(a["frame_idx"], {})
            desc = info.get("description", "anomaly")
            pr = info.get("primary", "unknown")
            anom_texts.append(desc)
            anom_colors.append(THERMAL_OBS_COLORS.get(pr, "#64748b"))

        fig.add_trace(go.Scatter(
            x=anom_t, y=anom_areas, mode="markers",
            marker=dict(size=14, color=anom_colors, symbol="x", line=dict(width=2, color="white")),
            text=anom_texts, name="Thermal Anomalies",
            hovertemplate="<b>%{text}</b><br>t=%{x:.1f}s<br>Area=%{y:.0f}px<extra></extra>",
        ))

    title = "Pool Area Timeline"
    if predicted_code:
        title += f" | Prediction: {predicted_code} - {DEFECT_LABELS.get(predicted_code, '?')}"

    fig.update_layout(
        height=300, title=dict(text=title, font=dict(size=14)),
        xaxis_title="Time (s)", yaxis_title="Pool Area (px)", showlegend=True,
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_timeline")

    selected_anom_idx = None
    if anomalies:
        options = []
        for i, a in enumerate(anomalies):
            info = anomaly_map.get(a["frame_idx"], {})
            desc = info.get("description", "anomaly")
            options.append(f"[{i+1}] t={a['timestamp']:.1f}s -- {desc}")
        pick = st.selectbox(
            "Select an anomaly to inspect",
            ["(none -- use slider below)"] + options,
            key=f"{key_prefix}_anom_select",
        )
        if pick != "(none -- use slider below)":
            selected_anom_idx = options.index(pick)

    return selected_anom_idx


def show_selected_anomaly_frame(avi_path, anomalies, anomaly_map, selected_idx):
    a = anomalies[selected_idx]
    cap = cv2.VideoCapture(avi_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a["frame_idx"])
    ret, frame = cap.read()
    cap.release()
    if ret:
        gray = extract_thermal_channel(frame)
        feats = compute_frame_features(gray)
        info = anomaly_map.get(a["frame_idx"], {})
        desc = info.get("description", "anomaly")
        annotated = render_annotated_frame(gray, feats, desc)

        col_raw, col_ann = st.columns(2)
        with col_raw:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                     caption=f"Raw frame {a['frame_idx']} (t={a['timestamp']:.1f}s)", use_container_width=True)
        with col_ann:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                     caption=f"Annotated -- {desc}", use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pool Area", f"{feats['pool_area']:.0f} px")
        c2.metric("Hot Pixels", f"{feats['hot_pixel_ratio']*100:.1f}%")
        c3.metric("Symmetry", f"{feats['pool_symmetry']:.2f}")
        c4.metric("Spatter", f"{feats['spatter_count']}")


def show_filmstrip(avi_path, anomalies, anomaly_map, max_frames=8):
    if not anomalies:
        return
    st.markdown("#### Anomaly Filmstrip")
    n = min(len(anomalies), max_frames)
    cols = st.columns(n)
    cap = cv2.VideoCapture(avi_path)
    for idx in range(n):
        a = anomalies[idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES, a["frame_idx"])
        ret, fr = cap.read()
        if ret:
            g = extract_thermal_channel(fr)
            f = compute_frame_features(g)
            info = anomaly_map.get(a["frame_idx"], {})
            desc = info.get("description", "?")
            ann = render_annotated_frame(g, f, desc)
            with cols[idx]:
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                         caption=f"t={a['timestamp']:.1f}s\n{desc}", use_container_width=True)
    cap.release()


def generate_and_cache_video(avi_path, anomaly_set, prediction_label, flac_path, cache_key):
    out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    result = generate_annotated_video(
        avi_path, out_path,
        anomaly_set=anomaly_set,
        prediction_label=prediction_label,
        flac_path=flac_path,
    )
    if result and os.path.exists(result):
        with open(result, "rb") as vf:
            st.session_state[cache_key] = vf.read()
        os.unlink(result)
        return True
    return False


def show_annotated_player(cache_key):
    st.markdown("#### Annotated Video Player")
    if cache_key in st.session_state:
        st.video(st.session_state[cache_key], format="video/mp4")
        st.caption("Thermal colormap with pool contour (green), spatter (red circles), "
                   "anomaly frames (red border flash).")
    else:
        st.info("Video player will appear after analysis.")


def show_feature_agenda(sensor_feats, audio_feats, thermal_feats, key_prefix):
    with st.expander("Full Feature Agenda", expanded=False):
        all_feats = {}
        if thermal_feats:
            for k, v in thermal_feats.items():
                if k != "run_id":
                    all_feats[k] = v
        if sensor_feats:
            for k, v in sensor_feats.items():
                if k != "run_id":
                    all_feats[k] = v
        if audio_feats:
            for k, v in audio_feats.items():
                if k != "run_id":
                    all_feats[k] = v

        if not all_feats:
            st.info("No features extracted yet.")
            return

        rows = []
        for k, v in all_feats.items():
            if k.startswith("th_"):
                modality = "Thermal"
            elif k.startswith("s_"):
                modality = "Sensor"
            elif k.startswith("a_"):
                modality = "Audio"
            else:
                modality = "Other"
            rows.append({"Modality": modality, "Feature": k, "Value": round(float(v), 4) if v else 0.0})

        df = pd.DataFrame(rows)
        th_count = len([r for r in rows if r["Modality"] == "Thermal"])
        se_count = len([r for r in rows if r["Modality"] == "Sensor"])
        au_count = len([r for r in rows if r["Modality"] == "Audio"])
        st.markdown(f"**{len(rows)} features total** -- Thermal: {th_count} | Sensor: {se_count} | Audio: {au_count}")

        mod_filter = st.radio("Filter by modality", ["All", "Thermal", "Sensor", "Audio"],
                              horizontal=True, key=f"{key_prefix}_feat_filter")
        if mod_filter != "All":
            df = df[df["Modality"] == mod_filter]

        st.dataframe(df, use_container_width=True, hide_index=True, height=400)


def show_how_it_works():
    with st.expander("How does detection work?", expanded=False):
        st.markdown("""
**Multi-stage detection pipeline** with 90 engineered features doubled to 180 via QuantileTransform:

| Component | Role |
|-----------|------|
| **Calibrated XGB Binary** | Primary defect detection (isotonic-calibrated) |
| **GB Rescue Binary** | Catches missed defects |
| **M4 Deep Multi-class** | Defect type classification (7 classes) |
| **CC/EC Corrector** | Fix crater_crack vs excessive_convexity confusion |
| **EP Verifier** | Filter false excessive_penetration predictions |

**Two-level detection:**
1. **Frame-level thermal anomalies** (X markers on timeline) -- statistical observations
2. **ML defect classification** (prediction banner) -- multi-stage pipeline with coherence

| Thermal Observation | Typically Associated With |
|---|---|
| Pool area spike | Burn through, Excessive penetration |
| Pool area drop | Lack of fusion |
| High spatter | Burn through, Crater cracks |
| Asymmetric pool | Overlap |
""")


def show_model_badge(has_sensor):
    if has_sensor and all_models["boosted"]:
        st.markdown('<span class="model-badge online">Boosted Model (Thermal + Sensor + Audio)</span>',
                    unsafe_allow_html=True)
    elif all_models["primary"]:
        n_feat = len(all_models["primary"][2]) if all_models["primary"] else 90
        st.markdown(f'<span class="model-badge online">Primary Pipeline ({n_feat} features)</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="model-badge offline">Legacy Model</span>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <h2>WeldGuard</h2>
        <p>Weld Quality AI Platform</p>
    </div>
    """, unsafe_allow_html=True)

    # Model status
    if all_models["primary"] or all_models["boosted"]:
        n_p = len(all_models["primary"][2]) if all_models["primary"] else 0
        st.markdown(f'<span class="model-badge online">Models Loaded ({n_p} features)</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="model-badge offline">No Models Loaded</span>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="nav-section">Overview</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["Dashboard", "Dataset Overview", "Sample Explorer", "Compare Runs",
         "Thermal Analysis", "Trail Analysis",
         "Model Performance", "Failure Analysis",
         "Run Inference", "Real-Time Detection"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; padding:8px 0;">
        <span style="color: var(--text-muted); font-size:0.7rem;">
        WeldGuard v4.0 -- Therness Hackathon 2026<br>
        Politecnico di Torino
        </span>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# PAGE: DASHBOARD (NEW)
# ══════════════════════════════════════════════════════
if page == "Dashboard":
    page_header("Dashboard", "System overview and quick access to all features")

    # KPI row
    n_runs = len(manifest) if not manifest.empty else 0
    n_good = int((manifest.is_defect == 0).sum()) if not manifest.empty and "is_defect" in manifest.columns else 0
    n_defect = int((manifest.is_defect == 1).sum()) if not manifest.empty and "is_defect" in manifest.columns else 0
    n_configs = manifest.config.nunique() if not manifest.empty and "config" in manifest.columns else 0
    model_status = "Online" if (all_models["primary"] or all_models["boosted"]) else "Offline"
    n_features = len(all_models["primary"][2]) if all_models["primary"] else 0

    render_stat_cards([
        (str(n_runs), "Total Weld Runs"),
        (str(n_good), "Good Welds", "green"),
        (str(n_defect), "Defects Found", "red"),
        (str(n_configs), "Config Groups"),
        (str(n_features), "Model Features"),
    ])

    st.write("")
    st.write("")

    # Quick action cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>Run Inference</h4>
            <p>Upload thermal video, audio, or sensor data to classify a weld.
            The system automatically selects the best model for your data.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>Real-Time Detection</h4>
            <p>Stream from your camera or phone for live weld analysis.
            Supports virtual camera, phone WiFi, and OpenCV modes.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>Compare Runs</h4>
            <p>Pick two weld runs and compare their thermal signatures,
            predictions, and metrics side by side.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Class distribution mini chart
    if not manifest.empty and "raw_code" in manifest.columns:
        st.markdown("#### Defect Distribution")
        class_counts = manifest.raw_code.value_counts().reset_index()
        class_counts.columns = ["code", "count"]
        class_counts["label"] = class_counts["code"].map(DEFECT_LABELS)
        fig = px.bar(class_counts, x="label", y="count", color="label",
                     color_discrete_map={v: DEFECT_COLORS[k] for k, v in DEFECT_LABELS.items()})
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Count", height=300)
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    # Model architecture summary
    st.markdown("#### System Architecture")
    st.markdown("""
    <div class="info-card">
        <p>
        <strong>Thermal Video</strong> (.avi, 960x600, 31fps) &#8594; Weld pool segmentation, symmetry, spatter, gradient &#8594; 75 features<br>
        <strong>Audio</strong> (.flac, 16kHz) &#8594; MFCC, spectral centroid/rolloff, RMS energy, mel bands &#8594; 43 features<br>
        <strong>Sensor CSV</strong> (6 channels) &#8594; Statistical aggregates + derivatives + cross-power &#8594; 72 features<br><br>
        <strong>Pipeline:</strong> XGBoost Binary (calibrated) + GB Rescue + M4 Multi-class + Post-processing corrections
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Footer
    st.markdown('<div class="app-footer">WeldGuard v4.0 -- Multimodal Weld Quality Assessment Platform</div>',
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# PAGE: DATASET OVERVIEW
# ══════════════════════════════════════════════════════
elif page == "Dataset Overview":
    page_header("Dataset Overview", "Explore the training dataset distribution and file completeness")

    if manifest.empty:
        st.error("No manifest found. Run `python -m weldguard.data.manifest` first.")
        st.stop()

    render_stat_cards([
        (str(len(manifest)), "Total Runs"),
        (str(int((manifest.is_defect == 0).sum())), "Good Welds", "green"),
        (str(int((manifest.is_defect == 1).sum())), "Defect Welds", "red"),
        (str(manifest.config.nunique()), "Config Groups"),
    ])

    st.write("")
    st.write("")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Class Distribution")
        class_counts = manifest.raw_code.value_counts().reset_index()
        class_counts.columns = ["code", "count"]
        class_counts["label"] = class_counts["code"].map(DEFECT_LABELS)
        fig = px.bar(class_counts, x="label", y="count", color="label",
                     color_discrete_map={v: DEFECT_COLORS[k] for k, v in DEFECT_LABELS.items()},
                     title="Samples per Defect Type")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Count")
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("#### Binary Split")
        binary_counts = manifest.is_defect.value_counts().reset_index()
        binary_counts.columns = ["is_defect", "count"]
        binary_counts["label"] = binary_counts["is_defect"].map({0: "Good", 1: "Defect"})
        fig = px.pie(binary_counts, values="count", names="label",
                     color="label", color_discrete_map={"Good": "#10b981", "Defect": "#ef4444"},
                     title="Binary Distribution", hole=0.4)
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### File Completeness")
    completeness = pd.DataFrame({
        "File Type": ["Sensor CSV", "Audio FLAC", "Thermal AVI", "Post-Weld Images"],
        "Present": [manifest.csv_exists.sum(), manifest.flac_exists.sum(), manifest.avi_exists.sum(), manifest.images_exist.sum()],
        "Total": [len(manifest)] * 4,
    })
    completeness["Percentage"] = (completeness["Present"] / completeness["Total"] * 100).round(1)

    # Visual completeness bars
    for _, row in completeness.iterrows():
        pct = row["Percentage"]
        color = "#10b981" if pct > 90 else "#f59e0b" if pct > 50 else "#ef4444"
        st.markdown(f"""
        <div style="margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="color:var(--text-primary); font-weight:600;">{row['File Type']}</span>
                <span style="color:var(--text-muted);">{int(row['Present'])}/{int(row['Total'])} ({pct}%)</span>
            </div>
            <div style="background:var(--bg-card); border-radius:6px; height:8px; overflow:hidden;">
                <div style="background:{color}; width:{pct}%; height:100%; border-radius:6px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("#### Model Architecture")
    st.markdown("""
    | Model | Modalities | Features | Score |
    |-------|-----------|----------|-------|
    | **Primary** | Thermal Video + Audio | 118 | **0.9817** |
    | **Boosted** | Thermal + Sensor + Audio | 190 | 0.9531 |
    """)


# ══════════════════════════════════════════════════════
# PAGE: SAMPLE EXPLORER
# ══════════════════════════════════════════════════════
elif page == "Sample Explorer":
    page_header("Sample Explorer", "Browse and analyze individual weld runs from the dataset")

    if manifest.empty:
        st.error("No manifest found.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        filter_type = st.selectbox("Filter by defect type",
                                   ["All"] + [f"{k} - {v}" for k, v in DEFECT_LABELS.items()])
    with col2:
        filter_config = st.selectbox("Filter by config",
                                     ["All"] + sorted(manifest.config.unique().tolist()))

    filtered = manifest.copy()
    if filter_type != "All":
        code = filter_type.split(" - ")[0]
        filtered = filtered[filtered.raw_code == code]
    if filter_config != "All":
        filtered = filtered[filtered.config == filter_config]

    st.caption(f"Showing {len(filtered)} runs")
    selected_run = st.selectbox("Select a weld run", filtered.run_id.tolist(),
                                index=0 if len(filtered) > 0 else None)

    if selected_run:
        row = manifest[manifest.run_id == selected_run].iloc[0]
        label_name = DEFECT_LABELS.get(row.raw_code, "unknown")
        is_good = row.raw_code == "00"
        color = DEFECT_COLORS.get(row.raw_code, "#3b82f6")

        st.markdown(f"""
        <div style="background: {'rgba(16,185,129,0.08)' if is_good else 'rgba(239,68,68,0.08)'};
             border: 1px solid {'rgba(16,185,129,0.3)' if is_good else 'rgba(239,68,68,0.3)'};
             border-radius: 12px; padding: 16px 20px; margin-bottom:16px;">
            <span style="font-size:1.3rem; font-weight:700; color:{color};">
                {selected_run}
            </span>
            <span style="color:var(--text-secondary); margin-left:12px;">
                {label_name.replace('_', ' ').title()} (code: {row.raw_code}) | Config: {row.config}
            </span>
        </div>
        """, unsafe_allow_html=True)

        show_how_it_works()

        # ── THERMAL VIDEO ──
        st.markdown("#### Thermal Video Analysis")
        avi_path = row.avi_path

        if os.path.exists(avi_path):
            vid_cache_key = f"explorer_vid_{selected_run}"
            with st.spinner("Analyzing thermal video..."):
                frame_features = process_video(avi_path, sample_every=3)
                anomalies = detect_anomaly_frames(frame_features)
                anomaly_map = build_anomaly_map(anomalies)
                if vid_cache_key not in st.session_state:
                    anomaly_set_exp = {a["frame_idx"] for a in anomalies}
                    pred_label_exp = f"{row.raw_code} - {DEFECT_LABELS.get(row.raw_code, '?')}"
                    flac_exp = row.flac_path if os.path.exists(row.flac_path) else None
                    generate_and_cache_video(avi_path, anomaly_set_exp, pred_label_exp, flac_exp, vid_cache_key)

            if frame_features:
                selected_anom = show_timeline_with_click(
                    frame_features, anomalies, anomaly_map, "explorer",
                    predicted_code=row.raw_code,
                )

                with st.expander("Detailed Thermal Metrics", expanded=False):
                    timestamps = [f["timestamp"] for f in frame_features]
                    fig2 = make_subplots(rows=3, cols=1, shared_xaxes=True,
                                         subplot_titles=("Hot Pixel Ratio", "Spatter Count", "Pool Symmetry"),
                                         vertical_spacing=0.08)
                    fig2.add_trace(go.Scatter(x=timestamps, y=[f["hot_pixel_ratio"] for f in frame_features], line=dict(color="#f59e0b", width=1.5)), row=1, col=1)
                    fig2.add_trace(go.Scatter(x=timestamps, y=[f["spatter_count"] for f in frame_features], line=dict(color="#f97316", width=1.5)), row=2, col=1)
                    fig2.add_trace(go.Scatter(x=timestamps, y=[f["pool_symmetry"] for f in frame_features], line=dict(color="#3b82f6", width=1.5)), row=3, col=1)
                    for a in anomalies:
                        for r in range(1, 4):
                            fig2.add_vline(x=a["timestamp"], line_dash="dash", line_color="#ef4444", opacity=0.3, row=r, col=1)
                    fig2.update_layout(height=450, showlegend=False)
                    fig2.update_xaxes(title_text="Time (s)", row=3, col=1)
                    apply_plotly_theme(fig2)
                    st.plotly_chart(fig2, use_container_width=True)

                if anomalies:
                    st.warning(f"{len(anomalies)} thermal anomaly frames detected")
                else:
                    st.success("No thermal anomalies detected")

                if selected_anom is not None:
                    st.markdown("#### Selected Anomaly Frame")
                    show_selected_anomaly_frame(avi_path, anomalies, anomaly_map, selected_anom)

                st.markdown("#### Manual Frame Viewer")
                cap = cv2.VideoCapture(avi_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 31
                frame_num = st.slider("Frame", 0, total_frames - 1, total_frames // 2, key="explorer_slider")
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                cap.release()

                if ret:
                    gray = extract_thermal_channel(frame)
                    feats = compute_frame_features(gray)
                    frame_anomaly = anomaly_map.get(frame_num)
                    overlay_label = frame_anomaly["description"] if frame_anomaly else None
                    annotated = render_annotated_frame(gray, feats, overlay_label)

                    col_raw, col_annotated = st.columns(2)
                    with col_raw:
                        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                 caption=f"Raw (frame {frame_num}, t={frame_num/fps:.1f}s)", use_container_width=True)
                    with col_annotated:
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                 caption="Annotated (green=pool, red=spatter)", use_container_width=True)

                    cs1, cs2, cs3, cs4 = st.columns(4)
                    cs1.metric("Pool Area", f"{feats['pool_area']:.0f} px")
                    cs2.metric("Hot Pixels", f"{feats['hot_pixel_ratio']*100:.1f}%")
                    cs3.metric("Symmetry", f"{feats['pool_symmetry']:.2f}")
                    cs4.metric("Spatter", f"{feats['spatter_count']}")

                show_filmstrip(avi_path, anomalies, anomaly_map)
                show_annotated_player(vid_cache_key)

                with st.spinner("Extracting features..."):
                    exp_thermal = summarize_thermal_features(frame_features)
                    exp_sensor = extract_sensor_features(row.csv_path) if os.path.exists(row.csv_path) else {}
                    exp_audio = extract_audio_features(row.flac_path) if os.path.exists(row.flac_path) else {}
                show_feature_agenda(exp_sensor, exp_audio, exp_thermal, "explorer_feat")

                # ── ML PREDICTION ──
                st.markdown("---")
                st.markdown("#### Model Prediction vs Ground Truth")
                final_code, p_defect, threshold, active_model = run_inference_on_features(
                    sensor_feats=exp_sensor if exp_sensor else None,
                    audio_feats=exp_audio if exp_audio else None,
                    thermal_feats=exp_thermal if exp_thermal else None,
                )
                if final_code is not None:
                    gt_code = str(row.raw_code).zfill(2) if isinstance(row.raw_code, int) else str(row.raw_code)
                    gt_label = DEFECT_LABELS.get(gt_code, "?")
                    pred_label = DEFECT_LABELS.get(final_code, "?")
                    match = (final_code == gt_code)

                    pc1, pc2, pc3 = st.columns(3)
                    with pc1:
                        st.metric("Ground Truth", f"{gt_code} -- {gt_label}")
                    with pc2:
                        st.metric("Prediction", f"{final_code} -- {pred_label}")
                    with pc3:
                        if match:
                            st.success("MATCH")
                        else:
                            st.error("MISMATCH")
                    show_prediction_banner(final_code, p_defect, threshold, active_model)

        st.markdown("---")

        # ── SENSOR ──
        st.markdown("#### Sensor Data")
        if os.path.exists(row.csv_path):
            sensor_df = load_sensor_csv(row.csv_path)
            sensor_df["time_s"] = np.arange(len(sensor_df)) * 0.11

            fig = make_subplots(rows=3, cols=2, shared_xaxes=True,
                                subplot_titles=SENSOR_NUMERIC_COLS[:6], vertical_spacing=0.08)
            colors = ["#ef4444", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#f97316"]
            for idx, col_name in enumerate(SENSOR_NUMERIC_COLS[:6]):
                if col_name in sensor_df.columns:
                    fig.add_trace(go.Scatter(x=sensor_df["time_s"], y=sensor_df[col_name],
                                             line=dict(color=colors[idx], width=1.5)), row=idx//2+1, col=idx%2+1)
            fig.update_layout(height=500, showlegend=False, title_text="Sensor Readings")
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # ── AUDIO ──
        st.markdown("#### Audio")
        if os.path.exists(row.flac_path):
            st.audio(row.flac_path, format="audio/flac")
            try:
                import librosa
                y, sr = librosa.load(row.flac_path, sr=16000, mono=True)
                step = max(1, len(y) // 5000)
                times = np.arange(len(y)) / sr
                fig = go.Figure(go.Scatter(x=times[::step], y=y[::step], line=dict(color="#3b82f6", width=0.5)))
                fig.update_layout(height=200, title="Audio Waveform", xaxis_title="Time (s)", showlegend=False)
                apply_plotly_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

                mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                fig = px.imshow(mel_db, aspect="auto", origin="lower", title="Mel Spectrogram",
                                color_continuous_scale="inferno")
                fig.update_layout(height=300)
                apply_plotly_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

        st.markdown("---")

        # ── POST-WELD IMAGES ──
        st.markdown("#### Post-Weld Inspection Photos")
        if os.path.exists(row.image_dir):
            img_files = sorted(Path(row.image_dir).glob("*.jpg"))
            if img_files:
                cols = st.columns(min(len(img_files), 5))
                for idx, img_path in enumerate(img_files[:5]):
                    with cols[idx]:
                        st.image(str(img_path), caption=img_path.name, use_container_width=True)


# ══════════════════════════════════════════════════════
# PAGE: COMPARE RUNS (NEW FEATURE)
# ══════════════════════════════════════════════════════
elif page == "Compare Runs":
    page_header("Compare Runs", "Side-by-side comparison of two weld runs")

    if manifest.empty:
        st.error("No manifest found.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Run A")
        run_a = st.selectbox("Select first run", manifest.run_id.tolist(), key="compare_a")
    with col2:
        st.markdown("##### Run B")
        run_b = st.selectbox("Select second run", manifest.run_id.tolist(),
                              index=min(1, len(manifest) - 1), key="compare_b")

    if run_a and run_b and st.button("Compare", type="primary"):
        row_a = manifest[manifest.run_id == run_a].iloc[0]
        row_b = manifest[manifest.run_id == run_b].iloc[0]

        label_a = DEFECT_LABELS.get(row_a.raw_code, "?")
        label_b = DEFECT_LABELS.get(row_b.raw_code, "?")
        color_a = DEFECT_COLORS.get(row_a.raw_code, "#3b82f6")
        color_b = DEFECT_COLORS.get(row_b.raw_code, "#3b82f6")

        # Header comparison
        ca, cb = st.columns(2)
        with ca:
            st.markdown(f"""
            <div class="info-card" style="border-left: 3px solid {color_a};">
                <h4 style="color:{color_a};">{run_a}</h4>
                <p>Label: <strong>{row_a.raw_code} -- {label_a}</strong><br>Config: {row_a.config}</p>
            </div>
            """, unsafe_allow_html=True)
        with cb:
            st.markdown(f"""
            <div class="info-card" style="border-left: 3px solid {color_b};">
                <h4 style="color:{color_b};">{run_b}</h4>
                <p>Label: <strong>{row_b.raw_code} -- {label_b}</strong><br>Config: {row_b.config}</p>
            </div>
            """, unsafe_allow_html=True)

        # Process both videos
        with st.spinner("Analyzing both runs..."):
            feats_a, feats_b = [], []
            thermal_summ_a, thermal_summ_b = {}, {}
            audio_a, audio_b = {}, {}
            sensor_a, sensor_b = {}, {}

            if os.path.exists(row_a.avi_path):
                feats_a = process_video(row_a.avi_path, sample_every=3)
                thermal_summ_a = summarize_thermal_features(feats_a)
            if os.path.exists(row_b.avi_path):
                feats_b = process_video(row_b.avi_path, sample_every=3)
                thermal_summ_b = summarize_thermal_features(feats_b)

            if os.path.exists(row_a.flac_path):
                audio_a = extract_audio_features(row_a.flac_path)
            if os.path.exists(row_b.flac_path):
                audio_b = extract_audio_features(row_b.flac_path)

            if os.path.exists(row_a.csv_path):
                sensor_a = extract_sensor_features(row_a.csv_path)
            if os.path.exists(row_b.csv_path):
                sensor_b = extract_sensor_features(row_b.csv_path)

        # Run inference on both
        code_a, p_a, thresh_a, model_a = run_inference_on_features(
            sensor_a or None, audio_a or None, thermal_summ_a or None)
        code_b, p_b, thresh_b, model_b = run_inference_on_features(
            sensor_b or None, audio_b or None, thermal_summ_b or None)

        # Prediction comparison
        st.markdown("#### Predictions")
        ca2, cb2 = st.columns(2)
        with ca2:
            if code_a:
                show_prediction_banner(code_a, p_a, thresh_a, model_a)
        with cb2:
            if code_b:
                show_prediction_banner(code_b, p_b, thresh_b, model_b)

        # Thermal timeline comparison
        if feats_a and feats_b:
            st.markdown("#### Pool Area Comparison")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[f["timestamp"] for f in feats_a],
                y=[f["pool_area"] for f in feats_a],
                name=f"Run A: {run_a}", line=dict(color="#3b82f6", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=[f["timestamp"] for f in feats_b],
                y=[f["pool_area"] for f in feats_b],
                name=f"Run B: {run_b}", line=dict(color="#f59e0b", width=2),
            ))
            fig.update_layout(height=350, xaxis_title="Time (s)", yaxis_title="Pool Area (px)")
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        # Key metrics comparison table
        if feats_a and feats_b:
            st.markdown("#### Key Metrics Comparison")
            areas_a = [f["pool_area"] for f in feats_a]
            areas_b = [f["pool_area"] for f in feats_b]
            syms_a = [f["pool_symmetry"] for f in feats_a]
            syms_b = [f["pool_symmetry"] for f in feats_b]
            spts_a = [f["spatter_count"] for f in feats_a]
            spts_b = [f["spatter_count"] for f in feats_b]
            hots_a = [f["hot_pixel_ratio"] for f in feats_a]
            hots_b = [f["hot_pixel_ratio"] for f in feats_b]
            anoms_a = detect_anomaly_frames(feats_a)
            anoms_b = detect_anomaly_frames(feats_b)

            comp_df = pd.DataFrame({
                "Metric": ["Avg Pool Area", "Pool Area Std", "Avg Symmetry", "Avg Spatter",
                           "Avg Hot Pixel %", "Anomalies", "p(defect)"],
                f"Run A ({run_a[:20]})": [
                    f"{np.mean(areas_a):.0f}", f"{np.std(areas_a):.0f}",
                    f"{np.mean(syms_a):.3f}", f"{np.mean(spts_a):.1f}",
                    f"{np.mean(hots_a)*100:.2f}%", str(len(anoms_a)),
                    f"{p_a:.4f}" if p_a else "N/A",
                ],
                f"Run B ({run_b[:20]})": [
                    f"{np.mean(areas_b):.0f}", f"{np.std(areas_b):.0f}",
                    f"{np.mean(syms_b):.3f}", f"{np.mean(spts_b):.1f}",
                    f"{np.mean(hots_b)*100:.2f}%", str(len(anoms_b)),
                    f"{p_b:.4f}" if p_b else "N/A",
                ],
            })
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Mid-frame visual comparison
        st.markdown("#### Visual Comparison (Mid-weld Frame)")
        ca3, cb3 = st.columns(2)
        for col, avi, run_label in [(ca3, row_a.avi_path, run_a), (cb3, row_b.avi_path, run_b)]:
            with col:
                if os.path.exists(avi):
                    cap = cv2.VideoCapture(avi)
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        gray = extract_thermal_channel(frame)
                        feats = compute_frame_features(gray)
                        ann = render_annotated_frame(gray, feats, run_label[:30])
                        st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)


# ══════════════════════════════════════════════════════
# PAGE: THERMAL ANALYSIS
# ══════════════════════════════════════════════════════
elif page == "Thermal Analysis":
    page_header("Thermal Analysis", "Explore thermal signatures across different defect types")

    show_how_it_works()

    st.markdown("#### Representative Thermal Frames by Defect Type")
    defect_samples = {}
    for code in sorted(DEFECT_LABELS.keys()):
        samples = manifest[manifest.raw_code == code]
        if len(samples) > 0:
            defect_samples[code] = samples.iloc[len(samples)//2]

    codes = list(defect_samples.keys())
    for row_start in range(0, len(codes), 4):
        row_codes = codes[row_start:row_start+4]
        cols = st.columns(len(row_codes))
        for i, code in enumerate(row_codes):
            sample_row = defect_samples[code]
            avi_path = sample_row.avi_path
            if os.path.exists(avi_path):
                cap = cv2.VideoCapture(avi_path)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
                ret, frame = cap.read()
                cap.release()
                if ret:
                    gray = extract_thermal_channel(frame)
                    feats = compute_frame_features(gray)
                    ann = render_annotated_frame(gray, feats, f"{code}: {DEFECT_LABELS[code]}")
                    with cols[i]:
                        st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
                        st.caption(f"Pool: {feats['pool_area']:.0f}px | Hot: {feats['hot_pixel_ratio']*100:.1f}%")

    st.markdown("---")
    st.markdown("#### Thermal Signature Explorer")
    compare_code = st.selectbox("Defect type", [f"{k} - {v}" for k, v in DEFECT_LABELS.items()], key="thermal_compare")
    ccode = compare_code.split(" - ")[0]
    csamples = manifest[manifest.raw_code == ccode]
    if len(csamples) > 0:
        csample = csamples.iloc[len(csamples)//2]
        if os.path.exists(csample.avi_path):
            with st.spinner("Processing..."):
                cfeats = process_video(csample.avi_path, sample_every=3)
                canoms = detect_anomaly_frames(cfeats)
                camap = build_anomaly_map(canoms)
            if cfeats:
                sel = show_timeline_with_click(cfeats, canoms, camap, "thermal_tab", predicted_code=ccode)
                if sel is not None:
                    show_selected_anomaly_frame(csample.avi_path, canoms, camap, sel)
                show_filmstrip(csample.avi_path, canoms, camap)


# ══════════════════════════════════════════════════════
# PAGE: TRAIL ANALYSIS
# ══════════════════════════════════════════════════════
elif page == "Trail Analysis":
    page_header("Trail Analysis", "Analyze the cooling trail behind the weld arc")

    with st.expander("How Trail Analysis Works", expanded=False):
        st.markdown("""
**What is the trail?**

The torch/arc creates the brightest region (>200 intensity). Behind it is the molten pool.
Further behind is the **trail** -- the recently solidified weld bead that's still warm but cooling.

**Trail Quality Indicators:**

| Metric | Good Sign | Bad Sign |
|--------|-----------|----------|
| Width uniformity | Consistent width | Varying width (irregular bead) |
| Temperature uniformity | Even cooling | Hot spots or cold spots |
| Cooling rate | Gradual, steady | Abrupt drops (cracking risk) |
| Trail continuity | Continuous region | Gaps or breaks |
""")

    # Parameters
    st.markdown("#### Detection Parameters")
    tpcol1, tpcol2, tpcol3, tpcol4 = st.columns(4)
    with tpcol1:
        trail_arc_thresh = st.slider("Arc threshold", 150, 240, 200, key="trail_arc_thresh")
    with tpcol2:
        trail_temp_low = st.slider("Trail temp low", 40, 150, 80, key="trail_temp_low")
    with tpcol3:
        trail_temp_high = st.slider("Trail temp high", 100, 220, 180, key="trail_temp_high")
    with tpcol4:
        trail_dilate = st.slider("Arc exclusion buffer (px)", 5, 60, 25, key="trail_dilate")

    st.markdown("---")

    trail_mode = st.radio("Input mode", ["Pick from dataset", "Upload video"],
                          horizontal=True, key="trail_input_mode")

    if trail_mode == "Pick from dataset":
        if manifest.empty:
            st.error("No manifest found.")
            st.stop()

        tcol1, tcol2 = st.columns(2)
        with tcol1:
            trail_filter = st.selectbox("Filter by defect type",
                                        ["All"] + [f"{k} - {v}" for k, v in DEFECT_LABELS.items()],
                                        key="trail_filter_type")
        with tcol2:
            trail_filter_cfg = st.selectbox("Filter by config",
                                            ["All"] + sorted(manifest.config.unique().tolist()),
                                            key="trail_filter_cfg")

        trail_filtered = manifest.copy()
        if trail_filter != "All":
            tcode = trail_filter.split(" - ")[0]
            trail_filtered = trail_filtered[trail_filtered.raw_code == tcode]
        if trail_filter_cfg != "All":
            trail_filtered = trail_filtered[trail_filtered.config == trail_filter_cfg]

        trail_selected = st.selectbox("Select a weld run", trail_filtered.run_id.tolist(),
                                      key="trail_run_select")

        if trail_selected and st.button("Analyze Trail", type="primary", key="trail_analyze_btn"):
            row = manifest[manifest.run_id == trail_selected].iloc[0]
            avi_path = row.avi_path
            if not os.path.exists(avi_path):
                st.error(f"Video not found: {avi_path}")
                st.stop()

            label_name = DEFECT_LABELS.get(row.raw_code, "unknown")
            progress = st.progress(0, text="Processing trail analysis...")

            progress.progress(10, text="Extracting trail features...")
            trail_features = process_video_trail(
                avi_path, sample_every=3,
                arc_thresh=trail_arc_thresh, trail_low=trail_temp_low,
                trail_high=trail_temp_high, dilate_px=trail_dilate,
            )

            progress.progress(50, text="Running classification...")
            classification_feats = process_video(avi_path, sample_every=THERMAL_SAMPLE_EVERY)
            thermal_feats = summarize_thermal_features(classification_feats)
            audio_feats = extract_audio_features(row.flac_path) if os.path.exists(row.flac_path) else {}
            sensor_feats = extract_sensor_features(row.csv_path) if os.path.exists(row.csv_path) else {}

            progress.progress(80, text="Classifying...")
            final_code, p_defect, threshold, active_model = run_inference_on_features(
                sensor_feats if sensor_feats else None,
                audio_feats if audio_feats else None,
                thermal_feats,
            )
            progress.progress(100, text="Done!")

            # Classification result
            if final_code is not None:
                st.markdown("---")
                st.markdown("#### ML Classification Result")
                has_sensor_data = bool(sensor_feats and any(v != 0 for v in sensor_feats.values()))
                show_model_badge(has_sensor_data)
                show_prediction_banner(final_code, p_defect, threshold, active_model)

                col_p, col_a2 = st.columns(2)
                with col_p:
                    st.info(f"**Predicted:** {final_code} ({DEFECT_LABELS.get(final_code, '?')})")
                with col_a2:
                    match = row.raw_code == final_code
                    if match:
                        st.success(f"**Actual:** {row.raw_code} ({label_name}) -- CORRECT")
                    else:
                        st.error(f"**Actual:** {row.raw_code} ({label_name}) -- WRONG")

            # Trail Timeline
            if trail_features:
                st.markdown("---")
                st.markdown("#### Trail Metrics Over Time")

                active_trail = [f for f in trail_features if f["trail_area"] > 0]
                st.caption(f"Analyzed **{len(trail_features)}** frames -- trail detected in **{len(active_trail)}** frames")

                timestamps = [f["timestamp"] for f in trail_features]
                fig_trail = make_subplots(
                    rows=4, cols=1, shared_xaxes=True,
                    subplot_titles=("Trail Width (px)", "Temperature Uniformity",
                                    "Cooling Rate (intensity/px)", "Trail Area (px)"),
                    vertical_spacing=0.06,
                )
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_width_mean"] for f in trail_features],
                    name="Width", line=dict(color="#06b6d4", width=1.5)), row=1, col=1)
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_uniformity"] for f in trail_features],
                    name="Uniformity", line=dict(color="#10b981", width=1.5)), row=2, col=1)
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_cooling_rate"] for f in trail_features],
                    name="Cooling", line=dict(color="#f59e0b", width=1.5)), row=3, col=1)
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_area"] for f in trail_features],
                    name="Area", line=dict(color="#8b5cf6", width=1.5),
                    fill="tozeroy", fillcolor="rgba(139,92,246,0.08)"), row=4, col=1)
                fig_trail.update_layout(height=650, showlegend=False)
                fig_trail.update_xaxes(title_text="Time (s)", row=4, col=1)
                apply_plotly_theme(fig_trail)
                st.plotly_chart(fig_trail, use_container_width=True, key="trail_timeline_ds")

                if active_trail:
                    st.markdown("#### Trail Quality Summary")
                    ts1, ts2, ts3, ts4, ts5 = st.columns(5)
                    avg_width = np.mean([f["trail_width_mean"] for f in active_trail])
                    avg_uniform = np.mean([f["trail_uniformity"] for f in active_trail])
                    avg_cooling = np.mean([f["trail_cooling_rate"] for f in active_trail])
                    avg_temp = np.mean([f["trail_temp_mean"] for f in active_trail])
                    avg_area = np.mean([f["trail_area"] for f in active_trail])
                    ts1.metric("Avg Width", f"{avg_width:.1f} px")
                    ts2.metric("Avg Uniformity", f"{avg_uniform:.2f}")
                    ts3.metric("Avg Cooling Rate", f"{avg_cooling:.3f}/px")
                    ts4.metric("Avg Trail Temp", f"{avg_temp:.0f}")
                    ts5.metric("Avg Trail Area", f"{avg_area:.0f} px")

                    width_cv = np.std([f["trail_width_mean"] for f in active_trail]) / max(avg_width, 1)
                    if width_cv < 0.15:
                        st.success(f"Trail width is **consistent** (CV={width_cv:.2f})")
                    elif width_cv < 0.3:
                        st.warning(f"Trail width has **moderate variation** (CV={width_cv:.2f})")
                    else:
                        st.error(f"Trail width is **inconsistent** (CV={width_cv:.2f})")

                # Frame viewer
                st.markdown("---")
                st.markdown("#### Frame-by-Frame Trail Viewer")

                cap = cv2.VideoCapture(avi_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 31
                frame_num = st.slider("Frame", 0, total_frames - 1, total_frames // 2,
                                      key="trail_frame_slider")
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                cap.release()

                if ret:
                    gray = extract_thermal_channel(frame)
                    arc_excl, arc_cont, arc_cent, arc_bb = segment_arc_region(
                        gray, arc_thresh=trail_arc_thresh, dilate_px=trail_dilate)
                    tr_mask, tr_cont, tr_all = segment_trail(
                        gray, arc_excl, trail_low=trail_temp_low,
                        trail_high=trail_temp_high, arc_centroid=arc_cent)
                    tr_feats = compute_trail_features(gray, tr_mask, tr_cont, arc_cent)

                    std_feats = compute_frame_features(gray)
                    std_annotated = render_annotated_frame(gray, std_feats, f"Standard -- t={frame_num/fps:.1f}s")
                    trail_annotated = render_trail_frame(
                        gray, arc_excl, tr_mask, tr_cont, tr_feats, f"Trail -- t={frame_num/fps:.1f}s")

                    col_std, col_trail = st.columns(2)
                    with col_std:
                        st.image(cv2.cvtColor(std_annotated, cv2.COLOR_BGR2RGB),
                                 caption="Standard view", use_container_width=True)
                    with col_trail:
                        st.image(cv2.cvtColor(trail_annotated, cv2.COLOR_BGR2RGB),
                                 caption="Trail view (red=excluded arc, cyan=trail)", use_container_width=True)

                    tc1, tc2, tc3, tc4, tc5 = st.columns(5)
                    tc1.metric("Trail Width", f"{tr_feats['trail_width_mean']:.1f} px")
                    tc2.metric("Uniformity", f"{tr_feats['trail_uniformity']:.2f}")
                    tc3.metric("Trail Temp", f"{tr_feats['trail_temp_mean']:.0f}")
                    tc4.metric("Cooling Rate", f"{tr_feats['trail_cooling_rate']:.3f}/px")
                    tc5.metric("Trail Area", f"{tr_feats['trail_area']:.0f} px")

    else:
        # Upload mode
        st.markdown("Upload a thermal video to analyze the weld trail.")
        trail_upload_video = st.file_uploader("Thermal Video (.avi / .mp4)", type=["avi", "mp4", "mov"],
                                              key="trail_upload_vid")
        trail_col_u1, trail_col_u2 = st.columns(2)
        with trail_col_u1:
            trail_upload_audio = st.file_uploader("Audio (.flac / .wav) -- optional",
                                                  type=["flac", "wav", "mp3"], key="trail_upload_audio")
        with trail_col_u2:
            trail_upload_csv = st.file_uploader("Sensor CSV -- optional", type=["csv"], key="trail_upload_csv")

        if trail_upload_video and st.button("Analyze Trail", type="primary", key="trail_upload_btn"):
            with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tmp:
                tmp.write(trail_upload_video.read())
                trail_tmp_vid = tmp.name

            progress = st.progress(0, text="Processing...")
            progress.progress(10, text="Extracting trail features...")
            trail_features = process_video_trail(
                trail_tmp_vid, sample_every=3,
                arc_thresh=trail_arc_thresh, trail_low=trail_temp_low,
                trail_high=trail_temp_high, dilate_px=trail_dilate,
            )
            progress.progress(40, text="Extracting classification features...")
            classification_feats = process_video(trail_tmp_vid, sample_every=THERMAL_SAMPLE_EVERY)
            thermal_feats = summarize_thermal_features(classification_feats)

            audio_feats = {}
            if trail_upload_audio:
                ext = Path(trail_upload_audio.name).suffix
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    tmp.write(trail_upload_audio.read())
                    trail_tmp_audio = tmp.name
                audio_feats = extract_audio_features(trail_tmp_audio)
                os.unlink(trail_tmp_audio)

            sensor_feats = {}
            if trail_upload_csv:
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                    tmp.write(trail_upload_csv.read())
                    trail_tmp_csv = tmp.name
                sensor_feats = extract_sensor_features(trail_tmp_csv)
                os.unlink(trail_tmp_csv)

            progress.progress(80, text="Classifying...")
            final_code, p_defect, threshold, active_model = run_inference_on_features(
                sensor_feats if sensor_feats else None,
                audio_feats if audio_feats else None,
                thermal_feats,
            )
            progress.progress(100, text="Done!")

            if final_code is not None:
                st.markdown("---")
                st.markdown("#### Classification Result")
                show_prediction_banner(final_code, p_defect, threshold, active_model)

            if trail_features:
                st.markdown("---")
                st.markdown("#### Trail Metrics")
                active_trail = [f for f in trail_features if f["trail_area"] > 0]
                timestamps = [f["timestamp"] for f in trail_features]
                fig_trail = make_subplots(rows=4, cols=1, shared_xaxes=True,
                    subplot_titles=("Trail Width", "Uniformity", "Cooling Rate", "Trail Area"),
                    vertical_spacing=0.06)
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_width_mean"] for f in trail_features],
                    line=dict(color="#06b6d4", width=1.5)), row=1, col=1)
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_uniformity"] for f in trail_features],
                    line=dict(color="#10b981", width=1.5)), row=2, col=1)
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_cooling_rate"] for f in trail_features],
                    line=dict(color="#f59e0b", width=1.5)), row=3, col=1)
                fig_trail.add_trace(go.Scatter(x=timestamps, y=[f["trail_area"] for f in trail_features],
                    line=dict(color="#8b5cf6", width=1.5), fill="tozeroy", fillcolor="rgba(139,92,246,0.08)"), row=4, col=1)
                fig_trail.update_layout(height=650, showlegend=False)
                apply_plotly_theme(fig_trail)
                st.plotly_chart(fig_trail, use_container_width=True, key="trail_timeline_up")

                if active_trail:
                    ts1, ts2, ts3, ts4, ts5 = st.columns(5)
                    ts1.metric("Avg Width", f"{np.mean([f['trail_width_mean'] for f in active_trail]):.1f} px")
                    ts2.metric("Avg Uniformity", f"{np.mean([f['trail_uniformity'] for f in active_trail]):.2f}")
                    ts3.metric("Avg Cooling Rate", f"{np.mean([f['trail_cooling_rate'] for f in active_trail]):.3f}/px")
                    ts4.metric("Avg Trail Temp", f"{np.mean([f['trail_temp_mean'] for f in active_trail]):.0f}")
                    ts5.metric("Avg Trail Area", f"{np.mean([f['trail_area'] for f in active_trail]):.0f} px")

            if os.path.exists(trail_tmp_vid):
                os.unlink(trail_tmp_vid)
            show_feature_agenda(sensor_feats, audio_feats, thermal_feats, "trail_up_feat")


# ══════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════
elif page == "Model Performance":
    page_header("Model Performance", "Validation metrics, calibration analysis, and modality ablation")

    val_pred_path = MODELS_DIR / "val_predictions.pkl"
    if not val_pred_path.exists():
        st.warning("No validation predictions found. Run `python -m weldguard.train` first.")
    else:
        vp = pickle.load(open(val_pred_path, "rb"))
        y_true_bin = np.array(vp["y_true_binary"])
        y_true_multi = np.array(vp["y_true_multi"])
        p_defect_arr = np.array(vp["p_defect"])
        y_pred_bin = np.array(vp["y_pred_binary"])
        y_pred_multi_coh = np.array(vp["y_pred_multi_coherent"])
        y_pred_multi_raw = np.array(vp["y_pred_multi_raw"])
        multi_proba = np.array(vp["multi_proba"])
        threshold = vp["best_threshold"]
        ulabels = vp["unique_labels"]
        run_ids = vp["run_ids"]

        from sklearn.metrics import (
            f1_score as sk_f1, precision_score as sk_prec, recall_score as sk_rec,
            roc_auc_score as sk_auc, confusion_matrix as sk_cm,
            classification_report, precision_recall_curve, roc_curve,
        )

        bin_f1 = sk_f1(y_true_bin, y_pred_bin)
        bin_prec = sk_prec(y_true_bin, y_pred_bin)
        bin_rec = sk_rec(y_true_bin, y_pred_bin)
        try:
            bin_auc = sk_auc(y_true_bin, p_defect_arr)
        except ValueError:
            bin_auc = None
        macro_f1 = sk_f1(y_true_multi, y_pred_multi_coh, average="macro", zero_division=0)
        final_score = 0.6 * bin_f1 + 0.4 * macro_f1
        n_features = len(vp["feature_cols"])

        # Headline metrics
        render_stat_cards([
            (f"{final_score:.4f}", "Final Score"),
            (f"{bin_f1:.4f}", "Binary F1"),
            (f"{macro_f1:.4f}", "Macro F1"),
            (f"{threshold:.2f}", "Threshold"),
            (str(n_features), "Features"),
        ])

        st.caption(f"FinalScore = 0.6 x {bin_f1:.4f} + 0.4 x {macro_f1:.4f} = {final_score:.4f} | "
                   f"Validation: {len(y_true_bin)} samples (held-out config groups)")

        st.markdown("---")

        # Binary Classification
        st.markdown("#### Binary Classification: Defect vs Good Weld")
        bc1, bc2, bc3, bc4 = st.columns(4)
        bc1.metric("Precision", f"{bin_prec:.4f}")
        bc2.metric("Recall", f"{bin_rec:.4f}")
        bc3.metric("ROC-AUC", f"{bin_auc:.4f}" if bin_auc else "N/A")
        bc4.metric("F1 (defect+)", f"{bin_f1:.4f}")

        cm_col, roc_col = st.columns(2)

        with cm_col:
            st.markdown("##### Confusion Matrix")
            cm = sk_cm(y_true_bin, y_pred_bin)
            fig_cm = go.Figure(go.Heatmap(
                z=cm[::-1], x=["Pred: Good", "Pred: Defect"], y=["True: Defect", "True: Good"],
                text=cm[::-1], texttemplate="%{text}", textfont={"size": 18, "color": "#e2e8f0"},
                colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]], showscale=False,
            ))
            fig_cm.update_layout(height=300)
            apply_plotly_theme(fig_cm)
            st.plotly_chart(fig_cm, use_container_width=True)
            tn, fp, fn, tp = cm.ravel()
            st.caption(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}")

        with roc_col:
            st.markdown("##### ROC Curve")
            if bin_auc:
                fpr, tpr, _ = roc_curve(y_true_bin, p_defect_arr)
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"AUC={bin_auc:.4f}", line=dict(color="#3b82f6", width=2)))
                fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], line=dict(dash="dash", color="#64748b"), showlegend=False))
                fig_roc.update_layout(height=300, xaxis_title="FPR", yaxis_title="TPR")
                apply_plotly_theme(fig_roc)
                st.plotly_chart(fig_roc, use_container_width=True)

        # PR Curve
        st.markdown("##### Precision-Recall Curve")
        prec_arr, rec_arr, _ = precision_recall_curve(y_true_bin, p_defect_arr)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=rec_arr, y=prec_arr, line=dict(color="#06b6d4", width=2)))
        fig_pr.add_vline(x=bin_rec, line_dash="dash", line_color="#ef4444",
                         annotation_text=f"Operating point (recall={bin_rec:.3f})")
        fig_pr.update_layout(height=300, xaxis_title="Recall", yaxis_title="Precision")
        apply_plotly_theme(fig_pr)
        st.plotly_chart(fig_pr, use_container_width=True)

        st.markdown("---")

        # Calibration
        st.markdown("#### Confidence Calibration")

        cal_col1, cal_col2 = st.columns(2)
        with cal_col1:
            st.markdown("##### Reliability Diagram")
            n_bins = 10
            bin_edges = np.linspace(0, 1, n_bins + 1)
            bin_true_fracs, bin_pred_means, bin_counts = [], [], []
            for i in range(n_bins):
                mask = (p_defect_arr >= bin_edges[i]) & (p_defect_arr < bin_edges[i+1])
                if mask.sum() > 0:
                    bin_true_fracs.append(y_true_bin[mask].mean())
                    bin_pred_means.append(p_defect_arr[mask].mean())
                    bin_counts.append(int(mask.sum()))
                else:
                    bin_true_fracs.append(None)
                    bin_pred_means.append(None)
                    bin_counts.append(0)

            valid = [(m, t, c) for m, t, c in zip(bin_pred_means, bin_true_fracs, bin_counts) if m is not None]
            if valid:
                v_means, v_true, v_counts = zip(*valid)
                fig_rel = go.Figure()
                fig_rel.add_trace(go.Scatter(x=[0,1], y=[0,1], line=dict(dash="dash", color="#64748b"), name="Perfect"))
                fig_rel.add_trace(go.Bar(x=list(v_means), y=list(v_true), width=0.06,
                    marker_color=["#10b981" if abs(m-t) < 0.1 else "#ef4444" for m, t in zip(v_means, v_true)],
                    name="Actual", text=[f"n={c}" for c in v_counts], textposition="outside",
                    textfont=dict(color="#94a3b8")))
                fig_rel.update_layout(height=350, xaxis_title="Mean Predicted Probability",
                    yaxis_title="Fraction of Positives",
                    xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1.15]))
                apply_plotly_theme(fig_rel)
                st.plotly_chart(fig_rel, use_container_width=True)

        with cal_col2:
            st.markdown("##### Expected Calibration Error")
            ece = 0.0
            total_samples = len(p_defect_arr)
            for i in range(n_bins):
                mask = (p_defect_arr >= bin_edges[i]) & (p_defect_arr < bin_edges[i+1])
                n_in_bin = mask.sum()
                if n_in_bin > 0:
                    ece += (n_in_bin / total_samples) * abs(p_defect_arr[mask].mean() - y_true_bin[mask].mean())

            st.metric("ECE", f"{ece:.4f}")
            if ece < 0.05:
                st.success("Excellent calibration (ECE < 0.05)")
            elif ece < 0.10:
                st.warning("Good calibration (ECE < 0.10)")
            else:
                st.error("Poor calibration (ECE >= 0.10)")

        # Confidence distribution
        st.markdown("##### Confidence Distribution by True Class")
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(x=p_defect_arr[y_true_bin == 0], nbinsx=30, name="Good Welds",
            marker_color="rgba(16,185,129,0.5)", opacity=0.7))
        fig_dist.add_trace(go.Histogram(x=p_defect_arr[y_true_bin == 1], nbinsx=30, name="Defective Welds",
            marker_color="rgba(239,68,68,0.5)", opacity=0.7))
        fig_dist.add_vline(x=threshold, line_dash="dash", line_color="#3b82f6",
            annotation_text=f"Threshold={threshold:.2f}", annotation_font=dict(color="#e2e8f0"))
        fig_dist.update_layout(height=300, xaxis_title="p(defect)", yaxis_title="Count", barmode="overlay")
        apply_plotly_theme(fig_dist)
        st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown("---")

        # Multi-class
        st.markdown("#### Multi-Class Defect Classification")
        report_dict = classification_report(y_true_multi, y_pred_multi_coh, output_dict=True, zero_division=0)
        perf_rows = []
        for label_int in ulabels:
            code_str = str(label_int).zfill(2)
            key = str(label_int)
            if key in report_dict:
                r = report_dict[key]
                perf_rows.append({
                    "Code": code_str,
                    "Defect": DEFECT_LABELS.get(code_str, "?"),
                    "Precision": f"{r['precision']:.3f}",
                    "Recall": f"{r['recall']:.3f}",
                    "F1": f"{r['f1-score']:.3f}",
                    "Support": int(r["support"]),
                })
        if perf_rows:
            st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)

        st.markdown("##### Multi-Class Confusion Matrix")
        label_names = [f"{str(l).zfill(2)}" for l in ulabels]
        mc_cm = sk_cm(y_true_multi, y_pred_multi_coh, labels=ulabels)
        fig_mc = go.Figure(go.Heatmap(
            z=mc_cm[::-1], x=label_names, y=label_names[::-1],
            text=mc_cm[::-1], texttemplate="%{text}", textfont={"size": 12, "color": "#e2e8f0"},
            colorscale="Blues", showscale=False,
        ))
        fig_mc.update_layout(height=400, xaxis_title="Predicted", yaxis_title="True")
        apply_plotly_theme(fig_mc)
        st.plotly_chart(fig_mc, use_container_width=True)


# ══════════════════════════════════════════════════════
# PAGE: FAILURE ANALYSIS
# ══════════════════════════════════════════════════════
elif page == "Failure Analysis":
    page_header("Failure Analysis", "Deep dive into classification errors and confusion patterns")

    val_pred_path = MODELS_DIR / "val_predictions.pkl"
    if not val_pred_path.exists():
        st.warning("No validation predictions found.")
    else:
        vp = pickle.load(open(val_pred_path, "rb"))
        y_true_bin = np.array(vp["y_true_binary"])
        y_true_multi = np.array(vp["y_true_multi"])
        p_defect_arr = np.array(vp["p_defect"])
        y_pred_bin = np.array(vp["y_pred_binary"])
        y_pred_multi_coh = np.array(vp["y_pred_multi_coherent"])
        threshold = vp["best_threshold"]
        ulabels = vp["unique_labels"]
        run_ids = vp["run_ids"]

        from sklearn.metrics import f1_score as sk_f1

        fp_mask = (y_true_bin == 0) & (y_pred_bin == 1)
        fn_mask = (y_true_bin == 1) & (y_pred_bin == 0)
        tp_mask = (y_true_bin == 1) & (y_pred_bin == 1)
        tn_mask = (y_true_bin == 0) & (y_pred_bin == 0)
        n_fp = fp_mask.sum()
        n_fn = fn_mask.sum()

        st.markdown("#### Binary Classification Errors")
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("True Positives", int(tp_mask.sum()))
        ec2.metric("True Negatives", int(tn_mask.sum()))
        ec3.metric("False Positives", int(n_fp))
        ec4.metric("False Negatives", int(n_fn))

        if n_fn > 0:
            st.error(f"**{n_fn} missed defects** -- highest priority errors for safety-critical inspection")
        else:
            st.success("**Zero false negatives** -- every defect was caught")

        if n_fp > 0:
            st.warning(f"**{n_fp} false alarms** -- good welds flagged as defective")

        st.markdown("---")

        # False positives
        if n_fp > 0:
            st.markdown("#### False Positives -- Good Welds Flagged as Defect")
            fp_indices = np.where(fp_mask)[0]
            fp_confidences = p_defect_arr[fp_indices]
            fp_sorted = fp_indices[np.argsort(-fp_confidences)]

            for rank, idx in enumerate(fp_sorted[:5]):
                rid = run_ids[idx]
                p_def = p_defect_arr[idx]
                pred_code = str(y_pred_multi_coh[idx]).zfill(2)
                true_code = str(y_true_multi[idx]).zfill(2)

                with st.expander(f"FP #{rank+1}: {rid} -- p={p_def:.4f}, pred {pred_code}, actual {true_code}",
                                 expanded=(rank == 0)):
                    fpc1, fpc2 = st.columns(2)
                    with fpc1:
                        st.markdown(f"""
                        - **Run ID**: {rid}
                        - **True**: {true_code} ({DEFECT_LABELS.get(true_code, '?')})
                        - **Predicted**: {pred_code} ({DEFECT_LABELS.get(pred_code, '?')})
                        - **p(defect)**: {p_def:.4f} (threshold: {threshold:.2f})
                        """)
                    with fpc2:
                        row_match = manifest[manifest.run_id == rid]
                        if not row_match.empty and os.path.exists(row_match.iloc[0].avi_path):
                            cap = cv2.VideoCapture(row_match.iloc[0].avi_path)
                            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            cap.set(cv2.CAP_PROP_POS_FRAMES, total_f // 2)
                            ret, frame = cap.read()
                            cap.release()
                            if ret:
                                gray = extract_thermal_channel(frame)
                                colored = apply_thermal_colormap(gray)
                                st.image(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB),
                                         caption="Mid-weld thermal frame", use_container_width=True)

        # False negatives
        if n_fn > 0:
            st.markdown("---")
            st.markdown("#### False Negatives -- Missed Defects (CRITICAL)")
            fn_indices = np.where(fn_mask)[0]
            fn_confidences = p_defect_arr[fn_indices]
            fn_sorted = fn_indices[np.argsort(fn_confidences)]

            for rank, idx in enumerate(fn_sorted[:5]):
                rid = run_ids[idx]
                p_def = p_defect_arr[idx]
                true_code = str(y_true_multi[idx]).zfill(2)

                with st.expander(f"FN #{rank+1}: {rid} -- p={p_def:.4f}, MISSED {true_code}",
                                 expanded=(rank == 0)):
                    fnc1, fnc2 = st.columns(2)
                    with fnc1:
                        st.markdown(f"""
                        - **Run ID**: {rid}
                        - **True**: {true_code} ({DEFECT_LABELS.get(true_code, '?')})
                        - **Predicted**: 00 (good_weld)
                        - **p(defect)**: {p_def:.4f} (threshold: {threshold:.2f})
                        """)
                    with fnc2:
                        row_match = manifest[manifest.run_id == rid]
                        if not row_match.empty and os.path.exists(row_match.iloc[0].avi_path):
                            cap = cv2.VideoCapture(row_match.iloc[0].avi_path)
                            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            cap.set(cv2.CAP_PROP_POS_FRAMES, total_f // 2)
                            ret, frame = cap.read()
                            cap.release()
                            if ret:
                                gray = extract_thermal_channel(frame)
                                colored = apply_thermal_colormap(gray)
                                st.image(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB),
                                         caption="Mid-weld thermal frame", use_container_width=True)

        st.markdown("---")

        # Multi-class errors
        st.markdown("#### Multi-Class Confusion Pairs")
        misclass_mask = y_true_multi != y_pred_multi_coh
        n_misclass = misclass_mask.sum()
        st.metric("Multi-class misclassifications", int(n_misclass))

        if n_misclass > 0:
            mis_rows = []
            for idx in np.where(misclass_mask)[0]:
                true_c = str(y_true_multi[idx]).zfill(2)
                pred_c = str(y_pred_multi_coh[idx]).zfill(2)
                mis_rows.append({
                    "Run ID": run_ids[idx],
                    "True Code": true_c,
                    "True Defect": DEFECT_LABELS.get(true_c, "?"),
                    "Predicted Code": pred_c,
                    "Predicted Defect": DEFECT_LABELS.get(pred_c, "?"),
                    "p(defect)": f"{p_defect_arr[idx]:.4f}",
                })
            st.dataframe(pd.DataFrame(mis_rows), use_container_width=True, hide_index=True)

        # Per-class difficulty
        st.markdown("---")
        st.markdown("#### Per-Class Difficulty")
        class_difficulties = []
        for label_int in ulabels:
            code_str = str(label_int).zfill(2)
            mask_true = (y_true_multi == label_int)
            mask_pred = (y_pred_multi_coh == label_int)
            support = int(mask_true.sum())
            if support > 0:
                y_bin_true = mask_true.astype(int)
                y_bin_pred = mask_pred.astype(int)
                cf1 = sk_f1(y_bin_true, y_bin_pred, zero_division=0)
                fn_cls = int((mask_true & ~mask_pred).sum())
                fp_cls = int((~mask_true & mask_pred).sum())
                class_difficulties.append({
                    "Code": code_str,
                    "Defect": DEFECT_LABELS.get(code_str, "?"),
                    "F1": f"{cf1:.3f}",
                    "Support": support,
                    "FN": fn_cls,
                    "FP": fp_cls,
                    "Difficulty": "Easy" if cf1 >= 0.95 else "Medium" if cf1 >= 0.80 else "Hard",
                })
        if class_difficulties:
            st.dataframe(pd.DataFrame(class_difficulties), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════
# PAGE: RUN INFERENCE
# ══════════════════════════════════════════════════════
elif page == "Run Inference":
    page_header("Run Inference", "Upload files or pick from dataset to classify a weld")

    show_how_it_works()

    mode = st.radio("Input mode", ["Upload files", "Pick from dataset"], horizontal=True)

    st.markdown("#### Modalities")
    mcol1, mcol2, mcol3 = st.columns(3)
    with mcol1:
        use_thermal = st.checkbox("Thermal Video", value=True, key="mod_thermal")
    with mcol2:
        use_sensor = st.checkbox("Sensor CSV (optional)", value=False, key="mod_sensor")
    with mcol3:
        use_audio = st.checkbox("Audio", value=True, key="mod_audio")

    st.markdown("---")

    if mode == "Upload files":
        col_v, col_a, col_c = st.columns(3)
        with col_v:
            uploaded_video = st.file_uploader("Thermal Video", type=["avi", "mp4", "mov"], disabled=not use_thermal)
        with col_a:
            uploaded_audio = st.file_uploader("Audio", type=["flac", "wav", "mp3"], disabled=not use_audio)
        with col_c:
            uploaded_csv = st.file_uploader("Sensor CSV", type=["csv"], disabled=not use_sensor)

        if st.button("Analyze", type="primary"):
            if not uploaded_video and not uploaded_audio and not uploaded_csv:
                st.error("Upload at least one file.")
                st.stop()

            progress = st.progress(0, text="Starting...")
            sensor_feats, audio_feats, thermal_feats = {}, {}, {}
            frame_features, anomalies, anomaly_map = [], [], {}
            tmp_video_path = None

            if use_thermal and uploaded_video:
                progress.progress(5, text="Saving video...")
                with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tmp:
                    tmp.write(uploaded_video.read())
                    tmp_video_path = tmp.name

                progress.progress(10, text="Extracting thermal features...")
                feats_for_model = process_video(tmp_video_path, sample_every=THERMAL_SAMPLE_EVERY)
                thermal_feats = summarize_thermal_features(feats_for_model)

                progress.progress(25, text="Processing visualization...")
                frame_features = process_video(tmp_video_path, sample_every=3)
                anomalies = detect_anomaly_frames(frame_features)
                anomaly_map = build_anomaly_map(anomalies)

            if use_audio and uploaded_audio:
                progress.progress(50, text="Extracting audio features...")
                with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tmp:
                    tmp.write(uploaded_audio.read())
                    tmp_audio_path = tmp.name
                audio_feats = extract_audio_features(tmp_audio_path)
                os.unlink(tmp_audio_path)

            if use_sensor and uploaded_csv:
                progress.progress(65, text="Extracting sensor features...")
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                    tmp.write(uploaded_csv.read())
                    tmp_csv_path = tmp.name
                sensor_feats = extract_sensor_features(tmp_csv_path)
                os.unlink(tmp_csv_path)

            progress.progress(85, text="Classifying...")
            final_code, p_defect, threshold, active_model = run_inference_on_features(
                sensor_feats if use_sensor else None,
                audio_feats if use_audio else None,
                thermal_feats if use_thermal else None,
            )
            progress.progress(100, text="Done!")

            if frame_features and tmp_video_path and os.path.exists(tmp_video_path):
                pred_label_up = f"{final_code} - {DEFECT_LABELS.get(final_code, '?')}" if final_code else None
                tmp_audio_for_player = None
                if use_audio and uploaded_audio:
                    uploaded_audio.seek(0)
                    with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as af:
                        af.write(uploaded_audio.read())
                        tmp_audio_for_player = af.name
                generate_and_cache_video(
                    tmp_video_path, {a["frame_idx"] for a in anomalies},
                    pred_label_up, tmp_audio_for_player, "upload_player_vid")
                if tmp_audio_for_player and os.path.exists(tmp_audio_for_player):
                    os.unlink(tmp_audio_for_player)

            if tmp_video_path and os.path.exists(tmp_video_path):
                os.unlink(tmp_video_path)

            active_mods = []
            if use_thermal and uploaded_video: active_mods.append("Thermal")
            if use_sensor and uploaded_csv: active_mods.append("Sensor")
            if use_audio and uploaded_audio: active_mods.append("Audio")

            st.session_state["inf_upload_done"] = True
            st.session_state["inf_upload_final_code"] = final_code
            st.session_state["inf_upload_p_defect"] = p_defect
            st.session_state["inf_upload_threshold"] = threshold
            st.session_state["inf_upload_active_model"] = active_model
            st.session_state["inf_upload_frame_features"] = frame_features
            st.session_state["inf_upload_anomalies"] = anomalies
            st.session_state["inf_upload_anomaly_map"] = anomaly_map
            st.session_state["inf_upload_sensor_feats"] = sensor_feats
            st.session_state["inf_upload_audio_feats"] = audio_feats
            st.session_state["inf_upload_thermal_feats"] = thermal_feats
            st.session_state["inf_upload_active_mods"] = active_mods

        # Display results
        if st.session_state.get("inf_upload_done"):
            final_code = st.session_state["inf_upload_final_code"]
            p_defect = st.session_state["inf_upload_p_defect"]
            threshold = st.session_state["inf_upload_threshold"]
            active_model = st.session_state.get("inf_upload_active_model", "unknown")
            frame_features = st.session_state["inf_upload_frame_features"]
            anomalies = st.session_state["inf_upload_anomalies"]
            anomaly_map = st.session_state["inf_upload_anomaly_map"]
            sensor_feats = st.session_state["inf_upload_sensor_feats"]
            audio_feats = st.session_state["inf_upload_audio_feats"]
            thermal_feats = st.session_state["inf_upload_thermal_feats"]
            active_mods = st.session_state["inf_upload_active_mods"]

            st.markdown("---")
            st.markdown("#### Classification Result")
            has_sensor_data = bool(sensor_feats and any(v != 0 for v in sensor_feats.values()))
            show_model_badge(has_sensor_data)
            st.caption(f"Modalities: **{' + '.join(active_mods) if active_mods else 'None'}**")

            if final_code is not None:
                show_prediction_banner(final_code, p_defect, threshold, active_model)

            if frame_features:
                st.markdown("---")
                st.markdown("#### Thermal Evidence")
                st.caption(f"{len(frame_features)} frames, **{len(anomalies)} anomalies**")
                show_timeline_with_click(frame_features, anomalies, anomaly_map, "upload_inf",
                                         predicted_code=final_code)
                show_annotated_player("upload_player_vid")

            show_feature_agenda(sensor_feats, audio_feats, thermal_feats, "upload_feat")

    else:
        # Dataset mode
        if manifest.empty:
            st.error("No manifest found.")
            st.stop()

        selected = st.selectbox("Select a weld run", manifest.run_id.tolist())
        row = manifest[manifest.run_id == selected].iloc[0]
        actual_code = row.raw_code
        actual_label = DEFECT_LABELS.get(actual_code, "unknown")

        if st.button("Run Full Analysis", type="primary"):
            progress = st.progress(0, text="Starting...")
            sensor_feats, audio_feats, thermal_feats = {}, {}, {}
            frame_features, anomalies, anomaly_map = [], [], {}

            if use_sensor:
                progress.progress(10, text="Sensor features...")
                sensor_feats = extract_sensor_features(row.csv_path)
            if use_audio:
                progress.progress(30, text="Audio features...")
                audio_feats = extract_audio_features(row.flac_path)
            if use_thermal:
                progress.progress(45, text="Thermal features...")
                feats_for_model = process_video(row.avi_path, sample_every=THERMAL_SAMPLE_EVERY)
                thermal_feats = summarize_thermal_features(feats_for_model)
                progress.progress(60, text="Visualization features...")
                frame_features = process_video(row.avi_path, sample_every=3)
                anomalies = detect_anomaly_frames(frame_features)
                anomaly_map = build_anomaly_map(anomalies)

            progress.progress(85, text="Classifying...")
            final_code, p_defect, threshold, active_model = run_inference_on_features(
                sensor_feats if use_sensor else None,
                audio_feats if use_audio else None,
                thermal_feats if use_thermal else None,
            )
            progress.progress(100, text="Done!")

            if frame_features:
                ds_vid_key = f"ds_player_vid_{selected}"
                if ds_vid_key not in st.session_state:
                    anomaly_set_ds = {a["frame_idx"] for a in anomalies}
                    pred_label_ds = f"{final_code} - {DEFECT_LABELS.get(final_code, '?')}" if final_code else None
                    flac_ds = row.flac_path if os.path.exists(row.flac_path) else None
                    generate_and_cache_video(row.avi_path, anomaly_set_ds, pred_label_ds, flac_ds, ds_vid_key)

            active_mods = []
            if use_thermal: active_mods.append("Thermal")
            if use_sensor: active_mods.append("Sensor")
            if use_audio: active_mods.append("Audio")

            st.session_state["inf_ds_done"] = True
            st.session_state["inf_ds_run"] = selected
            st.session_state["inf_ds_final_code"] = final_code
            st.session_state["inf_ds_p_defect"] = p_defect
            st.session_state["inf_ds_threshold"] = threshold
            st.session_state["inf_ds_active_model"] = active_model
            st.session_state["inf_ds_frame_features"] = frame_features
            st.session_state["inf_ds_anomalies"] = anomalies
            st.session_state["inf_ds_anomaly_map"] = anomaly_map
            st.session_state["inf_ds_sensor_feats"] = sensor_feats
            st.session_state["inf_ds_audio_feats"] = audio_feats
            st.session_state["inf_ds_thermal_feats"] = thermal_feats
            st.session_state["inf_ds_active_mods"] = active_mods
            st.session_state["inf_ds_actual_code"] = actual_code
            st.session_state["inf_ds_actual_label"] = actual_label

        if st.session_state.get("inf_ds_done") and st.session_state.get("inf_ds_run") == selected:
            final_code = st.session_state["inf_ds_final_code"]
            p_defect = st.session_state["inf_ds_p_defect"]
            threshold = st.session_state["inf_ds_threshold"]
            active_model = st.session_state.get("inf_ds_active_model", "unknown")
            frame_features = st.session_state["inf_ds_frame_features"]
            anomalies = st.session_state["inf_ds_anomalies"]
            anomaly_map = st.session_state["inf_ds_anomaly_map"]
            actual_code = st.session_state["inf_ds_actual_code"]
            actual_label = st.session_state["inf_ds_actual_label"]
            active_mods = st.session_state["inf_ds_active_mods"]

            st.markdown("---")
            st.markdown("#### Classification Result")
            show_model_badge(bool(st.session_state.get("inf_ds_sensor_feats")))
            st.caption(f"Modalities: **{' + '.join(active_mods)}**")

            if final_code is not None:
                show_prediction_banner(final_code, p_defect, threshold, active_model)
                col_p, col_a2 = st.columns(2)
                with col_p:
                    st.info(f"**Predicted:** {final_code} ({DEFECT_LABELS.get(final_code, '?')})")
                with col_a2:
                    if actual_code == final_code:
                        st.success(f"**Actual:** {actual_code} ({actual_label}) -- CORRECT")
                    else:
                        st.error(f"**Actual:** {actual_code} ({actual_label}) -- WRONG")

            if frame_features:
                st.markdown("---")
                st.markdown("#### Thermal Evidence")
                show_timeline_with_click(frame_features, anomalies, anomaly_map, "ds_inf",
                                         predicted_code=final_code)
                ds_vid_key = f"ds_player_vid_{selected}"
                show_annotated_player(ds_vid_key)
                show_feature_agenda(
                    st.session_state.get("inf_ds_sensor_feats"),
                    st.session_state.get("inf_ds_audio_feats"),
                    st.session_state.get("inf_ds_thermal_feats"),
                    "ds_feat")


# ══════════════════════════════════════════════════════
# PAGE: REAL-TIME DETECTION
# ══════════════════════════════════════════════════════
elif page == "Real-Time Detection":
    page_header("Real-Time Detection", "Live weld analysis from camera, phone, or video file")

    show_how_it_works()

    approach = st.radio(
        "Input Source",
        ["Virtual Camera (upload video)", "Phone Camera (WiFi)", "Camera Snapshot (built-in)", "Live Camera (OpenCV)"],
        horizontal=True,
    )

    st.markdown("---")

    # ── VIRTUAL CAMERA ──
    if approach == "Virtual Camera (upload video)":
        st.markdown("#### Virtual Camera Mode")
        st.caption("Upload a thermal video to stream frame-by-frame with real-time analysis.")

        vc_col1, vc_col2 = st.columns(2)
        with vc_col1:
            vc_video = st.file_uploader("Thermal Video", type=["avi", "mp4", "mov"], key="vc_video")
        with vc_col2:
            vc_audio = st.file_uploader("Audio (optional)", type=["flac", "wav", "mp3"], key="vc_audio")

        vc_col3, vc_col4 = st.columns(2)
        with vc_col3:
            vc_speed = st.select_slider("Playback speed", options=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0], value=1.0, key="vc_speed")
        with vc_col4:
            vc_sensor_csv = st.file_uploader("Sensor CSV (optional)", type=["csv"], key="vc_sensor")

        if "vc_done" not in st.session_state:
            st.session_state.vc_done = False
        if "vc_frame_feats" not in st.session_state:
            st.session_state.vc_frame_feats = []

        if vc_video is not None and st.button("Stream Virtual Camera", type="primary", key="vc_start"):
            st.session_state.vc_done = False
            st.session_state.vc_frame_feats = []

            with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tmp:
                tmp.write(vc_video.read())
                vc_tmp_video_path = tmp.name
            st.session_state.vc_tmp_video = vc_tmp_video_path

            vc_tmp_audio_path = None
            if vc_audio is not None:
                ext = Path(vc_audio.name).suffix
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    tmp.write(vc_audio.read())
                    vc_tmp_audio_path = tmp.name
            st.session_state.vc_tmp_audio = vc_tmp_audio_path

            vc_tmp_sensor_path = None
            if vc_sensor_csv is not None:
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                    tmp.write(vc_sensor_csv.read())
                    vc_tmp_sensor_path = tmp.name

            cap = cv2.VideoCapture(vc_tmp_video_path)
            if not cap.isOpened():
                st.error("Cannot open video file.")
                st.stop()

            vid_fps = cap.get(cv2.CAP_PROP_FPS) or 31
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / vid_fps

            st.info(f"Streaming {total_frames} frames ({duration:.1f}s) at {vc_speed}x")

            frame_placeholder = st.empty()
            metrics_placeholder = st.empty()
            progress_bar = st.progress(0, text="Streaming...")
            anomaly_counter = st.empty()

            frame_feats_live = []
            frame_idx = 0
            frame_delay = 1.0 / (vid_fps * vc_speed) if vc_speed > 0 else 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                elapsed = frame_idx / vid_fps
                gray = extract_thermal_channel(frame)
                feats = compute_frame_features(gray)
                feats["frame_idx"] = frame_idx
                feats["timestamp"] = elapsed
                frame_feats_live.append(feats)

                if frame_idx % 2 == 0:
                    annotated = render_annotated_frame(gray, feats, f"VIRTUAL t={elapsed:.1f}s")
                    is_anom_now = False
                    if len(frame_feats_live) > 20:
                        live_anomalies = detect_anomaly_frames(frame_feats_live[-60:])
                        if live_anomalies:
                            latest = live_anomalies[-1]
                            if abs(latest["timestamp"] - elapsed) < 0.3:
                                is_anom_now = True
                                cv2.rectangle(annotated, (0, 0),
                                              (annotated.shape[1]-1, annotated.shape[0]-1), (0, 0, 255), 4)

                    frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                            caption=f"Virtual Camera -- t={elapsed:.1f}s / {duration:.1f}s",
                                            use_container_width=True)
                    with metrics_placeholder.container():
                        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                        mc1.metric("Time", f"{elapsed:.1f}s")
                        mc2.metric("Frame", f"{frame_idx}/{total_frames}")
                        mc3.metric("Pool Area", f"{feats['pool_area']:.0f}")
                        mc4.metric("Spatter", str(feats['spatter_count']))
                        mc5.metric("Symmetry", f"{feats['pool_symmetry']:.2f}")

                    total_anoms = len(detect_anomaly_frames(frame_feats_live))
                    if is_anom_now:
                        anomaly_counter.error(f"Anomalies detected: **{total_anoms}**")
                    elif total_anoms > 0:
                        anomaly_counter.warning(f"Anomalies detected: **{total_anoms}**")
                    else:
                        anomaly_counter.success("No anomalies detected")

                progress_bar.progress(min((frame_idx + 1) / max(total_frames, 1), 1.0),
                                      text=f"Streaming: {elapsed:.1f}s / {duration:.1f}s ({vc_speed}x)")
                if frame_delay > 0 and frame_idx % 2 == 0:
                    time.sleep(frame_delay * 2)
                frame_idx += 1

            cap.release()
            progress_bar.progress(1.0, text="Stream complete!")
            st.session_state.vc_frame_feats = frame_feats_live
            st.session_state.vc_done = True

            # Post-stream classification
            st.markdown("---")
            st.markdown("#### Post-Stream Classification")
            with st.spinner("Running full pipeline..."):
                classification_feats = process_video(vc_tmp_video_path, sample_every=THERMAL_SAMPLE_EVERY)
                thermal_feats = summarize_thermal_features(classification_feats)
                audio_feats = extract_audio_features(vc_tmp_audio_path) if vc_tmp_audio_path else {}
                sensor_feats = {}
                if vc_tmp_sensor_path:
                    sensor_feats = extract_sensor_features(vc_tmp_sensor_path)
                    os.unlink(vc_tmp_sensor_path)
                anomalies = detect_anomaly_frames(frame_feats_live)
                anomaly_map = build_anomaly_map(anomalies)
                final_code, p_defect, threshold, active_model = run_inference_on_features(
                    sensor_feats if sensor_feats else None,
                    audio_feats if audio_feats else None, thermal_feats)

            show_model_badge(bool(sensor_feats))
            if final_code is not None:
                show_prediction_banner(final_code, p_defect, threshold, active_model)

            if frame_feats_live:
                st.markdown("---")
                st.markdown("#### Thermal Evidence")
                show_timeline_with_click(frame_feats_live, anomalies, anomaly_map, "vc_analysis",
                                         predicted_code=final_code)
                show_filmstrip(vc_tmp_video_path, anomalies, anomaly_map)

            with st.spinner("Generating annotated video..."):
                generate_and_cache_video(vc_tmp_video_path, {a["frame_idx"] for a in anomalies},
                    f"{final_code} - {DEFECT_LABELS.get(final_code, '?')}" if final_code else None,
                    vc_tmp_audio_path, "vc_player_vid")
            show_annotated_player("vc_player_vid")
            show_feature_agenda(sensor_feats, audio_feats, thermal_feats, "vc_feat")

            if vc_tmp_video_path and os.path.exists(vc_tmp_video_path):
                os.unlink(vc_tmp_video_path)
            if vc_tmp_audio_path and os.path.exists(vc_tmp_audio_path):
                os.unlink(vc_tmp_audio_path)

    # ── PHONE CAMERA ──
    elif approach == "Phone Camera (WiFi)":
        st.markdown("#### Phone Camera Mode")
        st.markdown("""
        <div class="info-card">
            <h4>Connect Your Phone</h4>
            <p>Both devices must be on the same WiFi network. Start the server below, then open the URL on your phone.</p>
        </div>
        """, unsafe_allow_html=True)

        from weldguard.dashboard.phone_camera import (
            start_server, get_frame, get_frame_age, is_connected,
            get_uploaded_video, clear_uploaded_video,
        )

        pc_col1, pc_col2 = st.columns(2)
        with pc_col1:
            pc_port = st.number_input("Server port", min_value=1024, max_value=65535, value=5555, key="pc_port")
        with pc_col2:
            pc_max_dur = st.slider("Max stream duration (s)", 5, 180, 60, key="pc_max_dur")

        pc_audio_file = st.file_uploader("Audio file (optional)", type=["flac", "wav", "mp3"], key="pc_audio")

        if "pc_server_urls" not in st.session_state:
            st.session_state.pc_server_urls = None
        if "pc_done" not in st.session_state:
            st.session_state.pc_done = False

        if st.button("Start Phone Camera Server", type="primary", key="pc_start_server"):
            urls = start_server(port=int(pc_port))
            st.session_state.pc_server_urls = urls
            st.session_state.pc_done = False
            st.rerun()

        if st.session_state.pc_server_urls:
            urls = st.session_state.pc_server_urls
            col_ios, col_android = st.columns(2)
            with col_ios:
                st.markdown("##### iPhone / iOS")
                st.code(urls["http_url"], language=None)
                st.caption("Open in Safari. Use native camera to record/upload.")
            with col_android:
                st.markdown("##### Android / Desktop")
                st.code(urls["https_url"], language=None)
                st.caption("Open in browser. Accept cert warning for live streaming.")

            st.info(f"Your IP: `{urls['ip']}`")

            if st.button("Check for uploaded video & analyze", type="primary", key="pc_check"):
                vid_bytes = get_uploaded_video()
                if vid_bytes is None or len(vid_bytes) < 1000:
                    st.error("No video received yet.")
                    st.stop()

                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                    tmp.write(vid_bytes)
                    tmp_vid_path = tmp.name

                with st.spinner("Analyzing phone video..."):
                    progress = st.progress(0)
                    classification_feats = process_video(tmp_vid_path, sample_every=THERMAL_SAMPLE_EVERY)
                    thermal_feats = summarize_thermal_features(classification_feats)
                    progress.progress(40)
                    frame_features = process_video(tmp_vid_path, sample_every=3)
                    anomalies = detect_anomaly_frames(frame_features)
                    anomaly_map = build_anomaly_map(anomalies)
                    progress.progress(70)
                    final_code, p_defect, threshold, active_model = run_inference_on_features(
                        None, None, thermal_feats)
                    progress.progress(100)

                st.markdown("---")
                if final_code is not None:
                    show_prediction_banner(final_code, p_defect, threshold, active_model)
                if frame_features:
                    show_timeline_with_click(frame_features, anomalies, anomaly_map, "pc_upload",
                                             predicted_code=final_code)

                if os.path.exists(tmp_vid_path):
                    os.unlink(tmp_vid_path)
                clear_uploaded_video()

    # ── CAMERA SNAPSHOT ──
    elif approach == "Camera Snapshot (built-in)":
        st.markdown("#### Camera Snapshot")
        st.caption("Capture a single frame for quick analysis.")

        camera_img = st.camera_input("Capture a frame", key="rt_camera")

        if camera_img is not None:
            file_bytes = np.frombuffer(camera_img.read(), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame is not None:
                with st.spinner("Analyzing..."):
                    gray = extract_thermal_channel(frame)
                    feats = compute_frame_features(gray)
                    annotated = render_annotated_frame(gray, feats, "Capture")
                    feats["frame_idx"] = 0
                    feats["timestamp"] = 0.0
                    thermal_feats = summarize_thermal_features([feats])
                    final_code, p_defect, threshold, active_model = run_inference_on_features(
                        None, None, thermal_feats)

                col_raw, col_ann = st.columns(2)
                with col_raw:
                    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Raw", use_container_width=True)
                with col_ann:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Analyzed", use_container_width=True)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Pool Area", f"{feats['pool_area']:.0f} px")
                c2.metric("Hot Pixels", f"{feats['hot_pixel_ratio']*100:.1f}%")
                c3.metric("Symmetry", f"{feats['pool_symmetry']:.2f}")
                c4.metric("Spatter", f"{feats['spatter_count']}")

                if final_code is not None:
                    st.markdown("---")
                    show_prediction_banner(final_code, p_defect, threshold, active_model)
                    st.caption("Single-frame analysis is less reliable than full video.")

    # ── LIVE CAMERA ──
    else:
        st.markdown("#### Live Camera Recording")
        st.caption("Records from your system camera using OpenCV.")

        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            max_duration = st.slider("Max duration (s)", 5, 120, 30, key="rt_duration")
        with col_s2:
            use_rt_audio = st.checkbox("Record audio", value=True, key="rt_use_audio")
        with col_s3:
            camera_index = st.number_input("Camera index", min_value=0, max_value=4, value=0, key="rt_cam_idx")

        if "rt_recording" not in st.session_state:
            st.session_state.rt_recording = False
        if "rt_frames" not in st.session_state:
            st.session_state.rt_frames = []
        if "rt_audio_data" not in st.session_state:
            st.session_state.rt_audio_data = None
        if "rt_done" not in st.session_state:
            st.session_state.rt_done = False

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("Start Recording", type="primary",
                         disabled=st.session_state.rt_recording, key="rt_start"):
                st.session_state.rt_recording = True
                st.session_state.rt_frames = []
                st.session_state.rt_audio_data = None
                st.session_state.rt_done = False
                st.rerun()
        with col_btn2:
            if st.button("Stop Recording", disabled=not st.session_state.rt_recording, key="rt_stop"):
                st.session_state.rt_recording = False
                st.rerun()

        if st.session_state.rt_recording:
            st.warning(f"Recording... (max {max_duration}s)")
            frame_placeholder = st.empty()
            metrics_placeholder = st.empty()
            progress_bar = st.progress(0)

            cap = cv2.VideoCapture(int(camera_index))
            if not cap.isOpened():
                st.error(f"Cannot open camera {camera_index}.")
                st.session_state.rt_recording = False
                st.stop()

            frames_collected = []
            frame_feats_live = []
            audio_frames = []
            audio_recording = True

            if use_rt_audio:
                try:
                    import pyaudio
                    pa = pyaudio.PyAudio()
                    def record_audio():
                        try:
                            stream = pa.open(format=pyaudio.paInt16, channels=1, rate=16000,
                                             input=True, frames_per_buffer=1024)
                            while audio_recording:
                                data = stream.read(1024, exception_on_overflow=False)
                                audio_frames.append(data)
                            stream.stop_stream()
                            stream.close()
                        except Exception:
                            pass
                    audio_thread = threading.Thread(target=record_audio, daemon=True)
                    audio_thread.start()
                except ImportError:
                    st.caption("PyAudio not installed -- video only")

            start_time = time.time()
            frame_idx = 0
            while st.session_state.rt_recording:
                elapsed = time.time() - start_time
                if elapsed >= max_duration:
                    st.session_state.rt_recording = False
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                frames_collected.append(frame.copy())
                gray = extract_thermal_channel(frame)
                feats = compute_frame_features(gray)
                feats["frame_idx"] = frame_idx
                feats["timestamp"] = elapsed
                frame_feats_live.append(feats)

                if frame_idx % 3 == 0:
                    annotated = render_annotated_frame(gray, feats, f"LIVE t={elapsed:.1f}s")
                    frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                            use_container_width=True)
                    with metrics_placeholder.container():
                        mc1, mc2, mc3 = st.columns(3)
                        mc1.metric("Time", f"{elapsed:.1f}s")
                        mc2.metric("Pool Area", f"{feats['pool_area']:.0f}")
                        mc3.metric("Spatter", str(feats['spatter_count']))

                progress_bar.progress(min(elapsed / max_duration, 1.0))
                frame_idx += 1

            audio_recording = False
            cap.release()
            st.session_state.rt_frames = frames_collected
            st.session_state.rt_frame_feats = frame_feats_live
            if audio_frames:
                st.session_state.rt_audio_data = b"".join(audio_frames)
            st.session_state.rt_done = True
            st.session_state.rt_recording = False
            st.rerun()

        if st.session_state.rt_done and st.session_state.rt_frames:
            st.success(f"Recording: {len(st.session_state.rt_frames)} frames")

            with st.spinner("Analyzing..."):
                frames = st.session_state.rt_frames
                frame_feats_live = getattr(st.session_state, 'rt_frame_feats', [])
                classification_feats = []
                sample_step = max(1, THERMAL_SAMPLE_EVERY)
                for i in range(0, len(frames), sample_step):
                    gray = extract_thermal_channel(frames[i])
                    f = compute_frame_features(gray)
                    f["frame_idx"] = i
                    f["timestamp"] = i / 30.0
                    classification_feats.append(f)

                thermal_feats = summarize_thermal_features(classification_feats)
                audio_feats = {}
                if st.session_state.rt_audio_data and use_rt_audio:
                    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
                    try:
                        with wave.open(tmp_wav, 'wb') as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(16000)
                            wf.writeframes(st.session_state.rt_audio_data)
                        audio_feats = extract_audio_features(tmp_wav)
                    except Exception:
                        pass
                    finally:
                        if os.path.exists(tmp_wav):
                            os.unlink(tmp_wav)

                anomalies = detect_anomaly_frames(frame_feats_live)
                anomaly_map = build_anomaly_map(anomalies)
                final_code, p_defect, threshold, active_model = run_inference_on_features(
                    None, audio_feats if audio_feats else None, thermal_feats)

            st.markdown("---")
            if final_code is not None:
                show_prediction_banner(final_code, p_defect, threshold, active_model)

            if frame_feats_live:
                st.markdown("---")
                st.markdown("#### Thermal Evidence")
                show_timeline_with_click(frame_feats_live, anomalies, anomaly_map, "rt_analysis",
                                         predicted_code=final_code)

            show_feature_agenda(None, audio_feats, thermal_feats, "rt_feat")

            if st.button("Clear and start new", key="rt_reset"):
                st.session_state.rt_frames = []
                st.session_state.rt_audio_data = None
                st.session_state.rt_done = False
                st.rerun()


# ── Footer ──
st.markdown('<div class="app-footer">WeldGuard v4.0 -- Multimodal Weld Quality Assessment -- Therness Hackathon 2026</div>',
            unsafe_allow_html=True)
