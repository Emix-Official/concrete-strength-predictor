import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

# ── Page Config ──
st.set_page_config(
    page_title="Concrete Strength Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.joblib")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "results_table.csv")

BASE_FEATURES = [
    "Cement", "Slag", "FlyAsh", "Water", "Superplasticizer",
    "CoarseAggregate", "FineAggregate", "Age",
]
ALL_FEATURES = BASE_FEATURES + ["WaterCementRatio", "TotalBinder"]

PRESETS = {
    "Standard Structural (C25/30)": {
        "cement": 280.0, "slag": 70.0, "fly_ash": 50.0, "water": 180.0,
        "sp": 6.0, "coarse": 970.0, "fine": 770.0, "age": 28,
    },
    "High-Strength Bridge (C50+)": {
        "cement": 450.0, "slag": 100.0, "fly_ash": 0.0, "water": 155.0,
        "sp": 14.0, "coarse": 1020.0, "fine": 720.0, "age": 28,
    },
    "Eco Low-Carbon Fly Ash": {
        "cement": 210.0, "slag": 60.0, "fly_ash": 140.0, "water": 168.0,
        "sp": 8.5, "coarse": 980.0, "fine": 790.0, "age": 56,
    },
    "Early-Age 7-Day Slab": {
        "cement": 360.0, "slag": 0.0, "fly_ash": 0.0, "water": 175.0,
        "sp": 7.5, "coarse": 1040.0, "fine": 760.0, "age": 7,
    },
}

# ── Initialize Session State ──
if "mix" not in st.session_state:
    st.session_state.mix = PRESETS["Standard Structural (C25/30)"].copy()


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


@st.cache_data
def load_results():
    if os.path.exists(RESULTS_PATH):
        return pd.read_csv(RESULTS_PATH)
    return None


model = load_model()
results_df = load_results()

# ── Custom SVGs ──
LOGO_SVG = """
<svg width="42" height="42" viewBox="0 0 42 42" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="2" y="2" width="38" height="38" rx="10" fill="#181C24" stroke="#F59E0B" stroke-width="1.5"/>
  <path d="M11 29L21 12L31 29H11Z" stroke="#F59E0B" stroke-width="2" stroke-linejoin="round"/>
  <path d="M16 29L21 20L26 29" stroke="#38BDF8" stroke-width="1.8" stroke-linejoin="round"/>
  <circle cx="21" cy="12" r="2.2" fill="#F59E0B"/>
</svg>
"""

ICON_BINDER = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 2L2 7l10 5 10-5-10-5z"/>
  <path d="M2 17l10 5 10-5"/>
  <path d="M2 12l10 5 10-5"/>
</svg>
"""

ICON_WATER = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/>
</svg>
"""

ICON_AGGREGATE = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <polygon points="12 2 19 8 21 16 14 22 6 20 3 11 12 2"/>
</svg>
"""

ICON_CURVE = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#22C55E" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
</svg>
"""

# ── Custom Architectural Concrete Theme + Anti-Copy CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg-primary: #0D1017;
    --bg-card: #151922;
    --bg-elevated: #1C212D;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --accent-amber: #F59E0B;
    --accent-cyan: #38BDF8;
    --accent-green: #22C55E;
    --text-main: #F1F5F9;
    --text-muted: #94A3B8;
}

html, body, [class*="css"], .stApp {
    font-family: 'Outfit', sans-serif !important;
    background-color: var(--bg-primary);
    color: var(--text-main);
    -webkit-user-select: none;
    -moz-user-select: none;
    -ms-user-select: none;
    user-select: none;
}

input, textarea {
    -webkit-user-select: text !important;
    user-select: text !important;
    font-family: 'Outfit', sans-serif !important;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
}

.hero-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(135deg, #141821 0%, #191F2C 100%);
    border: 1px solid rgba(245, 158, 11, 0.22);
    border-radius: 14px;
    padding: 1.15rem 1.5rem;
    margin-bottom: 1.4rem;
}

.hero-left {
    display: flex;
    align-items: center;
    gap: 1rem;
}

.hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.2;
}

.hero-sub {
    font-size: 0.88rem;
    color: #94A3B8;
    margin: 0.2rem 0 0 0;
}

.model-badge {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #FBBF24;
    padding: 0.4rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    white-space: nowrap;
}

.section-hdr {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #CBD5E1;
    margin: 0.9rem 0 0.5rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--border-subtle);
}

.result-hero {
    background: radial-gradient(circle at top right, rgba(245, 158, 11, 0.14), transparent 60%),
                linear-gradient(145deg, #161B26 0%, #10141D 100%);
    border: 1px solid rgba(245, 158, 11, 0.3);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    margin-bottom: 1rem;
}

.result-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #94A3B8;
    margin-bottom: 0.35rem;
}

.result-value {
    font-size: 3.1rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    line-height: 1.05;
}

.result-unit {
    font-size: 1.15rem;
    font-weight: 500;
    color: #F59E0B;
    margin-left: 0.25rem;
}

.grade-pill {
    display: inline-block;
    margin-top: 0.7rem;
    padding: 0.3rem 0.9rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}

.grade-high { background: rgba(34, 197, 94, 0.14); color: #4ADE80; border: 1px solid rgba(34, 197, 94, 0.35); }
.grade-mid  { background: rgba(56, 189, 248, 0.14); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35); }
.grade-low  { background: rgba(239, 68, 68, 0.14); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.35); }

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.7rem;
    margin-bottom: 1rem;
}

.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}

.kpi-card h5 {
    margin: 0 0 0.25rem 0;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B;
}

.kpi-card p {
    margin: 0;
    font-size: 1.12rem;
    font-weight: 600;
    color: #F1F5F9;
}

.stButton > button {
    border-radius: 10px !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
}

div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #F59E0B, #D97706) !important;
    color: #0D1017 !important;
    border: none !important;
    padding: 0.65rem 1.5rem !important;
    font-size: 0.95rem !important;
    width: 100%;
}

div[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(135deg, #FBBF24, #F59E0B) !important;
    box-shadow: 0 6px 20px rgba(245, 158, 11, 0.28) !important;
}
</style>
""", unsafe_allow_html=True)

# ── Client-side Copy / Inspect Deterrence ──
components.html(
    """
    <script>
    (function() {
        const doc = window.parent.document;
        if (doc.__cspGuardAttached) return;
        doc.__cspGuardAttached = true;

        doc.addEventListener('contextmenu', function(e) {
            e.preventDefault();
        }, false);

        doc.addEventListener('keydown', function(e) {
            const key = (e.key || '').toUpperCase();
            if (
                key === 'F12' ||
                ((e.ctrlKey || e.metaKey) && e.shiftKey && ['I', 'J', 'C'].includes(key)) ||
                ((e.ctrlKey || e.metaKey) && ['U', 'S'].includes(key))
            ) {
                e.preventDefault();
                e.stopPropagation();
            }
        }, true);
    })();
    </script>
    """,
    height=0,
)

# ── Header ──
st.markdown(
    f"""
    <div class="hero-bar">
        <div class="hero-left">
            {LOGO_SVG}
            <div>
                <div class="hero-title">Concrete Compressive Strength Predictor</div>
                <div class="hero-sub">Mix-design strength estimation powered by tuned Gradient Boosting (R² = 0.9450)</div>
            </div>
        </div>
        <div class="model-badge">GBR Pipeline &bull; 10 Features</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    st.error("Trained model not found at `models/best_model.joblib`. Run the training pipeline first.")
    st.stop()

# ── Preset Selector ──
st.markdown("**Quick Mix Presets**")
p_cols = st.columns(len(PRESETS))
for idx, (preset_name, preset_vals) in enumerate(PRESETS.items()):
    with p_cols[idx]:
        if st.button(preset_name, key=f"preset_{idx}", use_container_width=True):
            st.session_state.mix = preset_vals.copy()

# ── Main Workspace: Left Inputs, Right Analytics ──
left_col, right_col = st.columns([1.05, 1.15], gap="large")

with left_col:
    with st.form("mix_design_form"):
        st.markdown(f'<div class="section-hdr">{ICON_BINDER}<span>Cementitious Binders (kg/m&sup3;)</span></div>', unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        with b1:
            cement = st.number_input("Cement", 0.0, 600.0, float(st.session_state.mix["cement"]), 1.0)
        with b2:
            slag = st.number_input("Blast Furnace Slag", 0.0, 400.0, float(st.session_state.mix["slag"]), 1.0)
        with b3:
            fly_ash = st.number_input("Fly Ash", 0.0, 250.0, float(st.session_state.mix["fly_ash"]), 1.0)

        st.markdown(f'<div class="section-hdr">{ICON_WATER}<span>Water &amp; Admixture (kg/m&sup3;)</span></div>', unsafe_allow_html=True)
        w1, w2 = st.columns(2)
        with w1:
            water = st.number_input("Water", 100.0, 260.0, float(st.session_state.mix["water"]), 1.0)
        with w2:
            sp = st.number_input("Superplasticizer", 0.0, 35.0, float(st.session_state.mix["sp"]), 0.1)

        st.markdown(f'<div class="section-hdr">{ICON_AGGREGATE}<span>Aggregates &amp; Curing Age</span></div>', unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        with a1:
            coarse = st.number_input("Coarse Agg. (kg/m³)", 700.0, 1200.0, float(st.session_state.mix["coarse"]), 1.0)
        with a2:
            fine = st.number_input("Fine Agg. (kg/m³)", 550.0, 1000.0, float(st.session_state.mix["fine"]), 1.0)
        with a3:
            age = st.number_input("Age (days)", 1, 365, int(st.session_state.mix["age"]), 1)

        submitted = st.form_submit_button("Predict Compressive Strength")

        if submitted:
            st.session_state.mix = {
                "cement": cement, "slag": slag, "fly_ash": fly_ash, "water": water,
                "sp": sp, "coarse": coarse, "fine": fine, "age": age,
            }

# Compute prediction on current values
cur = st.session_state.mix
if cur["cement"] <= 0:
    with right_col:
        st.error("Cement content must be greater than 0 kg/m³ to compute Water/Cement ratio.")
else:
    wc_ratio = cur["water"] / cur["cement"]
    total_binder = cur["cement"] + cur["slag"] + cur["fly_ash"]
    total_mass = total_binder + cur["water"] + cur["sp"] + cur["coarse"] + cur["fine"]

    row = {
        "Cement": cur["cement"],
        "Slag": cur["slag"],
        "FlyAsh": cur["fly_ash"],
        "Water": cur["water"],
        "Superplasticizer": cur["sp"],
        "CoarseAggregate": cur["coarse"],
        "FineAggregate": cur["fine"],
        "Age": cur["age"],
        "WaterCementRatio": wc_ratio,
        "TotalBinder": total_binder,
    }

    X_input = pd.DataFrame([row])[ALL_FEATURES]
    pred = max(float(model.predict(X_input)[0]), 0.0)

    if pred >= 40.0:
        grade_label = "High-Strength Concrete"
        grade_cls = "grade-high"
    elif pred >= 20.0:
        grade_label = "Normal Structural Concrete"
        grade_cls = "grade-mid"
    else:
        grade_label = "Low-Strength / Early Cure"
        grade_cls = "grade-low"

    with right_col:
        st.markdown(
            f"""
            <div class="result-hero">
                <div class="result-label">Predicted Compressive Strength ({cur['age']}-Day)</div>
                <div class="result-value">{pred:.2f}<span class="result-unit">MPa</span></div>
                <div class="grade-pill {grade_cls}">{grade_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <h5>W/C Ratio</h5>
                    <p>{wc_ratio:.3f}</p>
                </div>
                <div class="kpi-card">
                    <h5>Total Binder</h5>
                    <p>{total_binder:.0f} kg/m&sup3;</p>
                </div>
                <div class="kpi-card">
                    <h5>Mix Density</h5>
                    <p>{total_mass:.0f} kg/m&sup3;</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if wc_ratio > 0.65:
            st.warning("Water/Cement ratio exceeds 0.65 — expect reduced durability and lower strength.")

        # Curing Strength Curve (1 to 180 days) for this exact mix
        st.markdown(f'<div class="section-hdr">{ICON_CURVE}<span>Strength Gain Curve (1 to 180 Days)</span></div>', unsafe_allow_html=True)
        ages = [1, 3, 7, 14, 28, 56, 90, 120, 180]
        curve_rows = []
        for d in ages:
            r = row.copy()
            r["Age"] = d
            curve_rows.append(r)
        curve_df = pd.DataFrame(curve_rows)[ALL_FEATURES]
        curve_preds = np.maximum(model.predict(curve_df), 0.0)
        chart_df = pd.DataFrame({"Age (days)": ages, "Predicted Strength (MPa)": curve_preds}).set_index("Age (days)")
        st.line_chart(chart_df, height=220, use_container_width=True)

# ── Model Benchmark Expander ──
with st.expander("Model Benchmark & Pipeline Details"):
    if results_df is not None:
        st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.caption(
        "Trained on 804 concrete mixes and evaluated on 201 held-out test mixes (UCI Concrete Compressive Strength dataset). "
        "Pipeline applies StandardScaler followed by tuned GradientBoostingRegressor."
    )
