import os
import joblib
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Concrete Strength Predictor", layout="wide", initial_sidebar_state="collapsed")

ROOT = os.path.join(os.path.dirname(__file__), "..")
GOLD, INK, MUTED, LINE = "#B08D3C", "#1C1B18", "#6E6A60", "#E9E4D8"
BASE = ["Cement", "Slag", "FlyAsh", "Water", "Superplasticizer", "CoarseAggregate", "FineAggregate", "Age"]
ALL = BASE + ["WaterCementRatio", "TotalBinder"]

# key, label, unit, plain-English help, min, max, step, dataset column
VARS = {
    "c": ("Cement", "kg/m³", "The main binder, the glue. More cement usually means stronger concrete.", 1.0, 600.0, 1.0, "Cement"),
    "s": ("Slag", "kg/m³", "A by-product of steel making. Replaces some cement and keeps adding strength over time.", 0.0, 400.0, 1.0, "Slag"),
    "f": ("Fly ash", "kg/m³", "Fine ash from coal power plants. Replaces some cement, cheaper and lower in carbon.", 0.0, 250.0, 1.0, "FlyAsh"),
    "w": ("Water", "kg/m³", "Needed to react with the cement. Too much water weakens the concrete.", 100.0, 260.0, 1.0, "Water"),
    "sp": ("Water-reducing additive", "kg/m³", "Also called superplasticizer. Lets the mix flow with less water, so it ends up stronger.", 0.0, 35.0, 0.1, "Superplasticizer"),
    "g": ("Gravel", "kg/m³", "Coarse aggregate: the crushed stone that makes up most of the volume.", 700.0, 1200.0, 1.0, "CoarseAggregate"),
    "sa": ("Sand", "kg/m³", "Fine aggregate: fills the gaps between the gravel.", 550.0, 1000.0, 1.0, "FineAggregate"),
    "age": ("Curing time", "days", "How long the concrete has been hardening. Strength rises fast at first, then levels off.", 1, 365, 1, "Age"),
}
GROUPS = [("The binder", ["c", "s", "f"]), ("Water and additive", ["w", "sp"]), ("Stone and sand", ["g", "sa"]), ("Curing", ["age"])]
PRESETS = {
    "Standard structural": dict(c=280, s=70, f=50, w=180, sp=6, g=970, sa=770, age=28),
    "High-strength bridge": dict(c=450, s=100, f=0, w=155, sp=14, g=1020, sa=720, age=28),
    "Low-carbon fly ash": dict(c=210, s=60, f=140, w=168, sp=8.5, g=980, sa=790, age=56),
    "Early 7-day slab": dict(c=360, s=0, f=0, w=175, sp=7.5, g=1040, sa=760, age=7),
}
SENS = [("Add 20 kg of cement", "c", 20), ("Add 20 kg of slag", "s", 20), ("Add 20 kg of fly ash", "f", 20),
        ("Add 10 kg of water", "w", 10), ("Add 2 kg of additive", "sp", 2), ("Cure 7 days longer", "age", 7)]
NICE = {"FlyAsh": "Fly ash", "Superplasticizer": "Additive", "CoarseAggregate": "Gravel", "FineAggregate": "Sand",
        "Age": "Curing time", "WaterCementRatio": "Water-to-cement ratio", "TotalBinder": "Total binder"}


@st.cache_resource
def load_model():
    p = os.path.join(ROOT, "models", "best_model.joblib")
    return joblib.load(p) if os.path.exists(p) else None


@st.cache_data
def load_data():
    d = lambda n: pd.read_csv(os.path.join(ROOT, "data", n))
    return d("concrete_clean.csv"), d("test.csv"), d("results_table.csv")


model = load_model()
clean, test, results = load_data()


def predict(df):
    X = pd.DataFrame({"Cement": df.c, "Slag": df.s, "FlyAsh": df.f, "Water": df.w, "Superplasticizer": df.sp,
                      "CoarseAggregate": df.g, "FineAggregate": df.sa, "Age": df.age,
                      "WaterCementRatio": df.w / df.c, "TotalBinder": df.c + df.s + df.f})[ALL]
    return np.clip(model.predict(X), 0, None)


def one(m):
    return float(predict(pd.DataFrame([m]))[0])


@st.cache_data
def typical_error(_m):
    return float(np.quantile(np.abs(test.Strength - _m.predict(test[ALL])), 0.8))


def set_mix(m):
    for k, v in m.items():
        st.session_state[k] = int(round(v)) if k == "age" else float(v)


def html(s):
    st.markdown("\n".join(l.strip() for l in s.splitlines() if l.strip()), unsafe_allow_html=True)


html(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&display=swap');
html, body, .stApp, .stApp [data-testid="stMarkdownContainer"], .stApp [data-baseweb="tab"], .stApp [data-baseweb="slider"], .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp input, .stApp textarea, .stApp select, .stApp button, .stApp li, .stApp td, .stApp th, .stApp span:not([data-testid="stIconMaterial"]):not([class*="material"]) {{font-family:'Outfit',sans-serif;}}
#MainMenu, footer, header[data-testid="stHeader"] {{visibility:hidden;}}
.block-container {{max-width:1120px;padding-top:2rem;padding-bottom:4rem;}}
.top {{display:flex;align-items:center;justify-content:space-between;gap:1rem;border-bottom:1px solid {LINE};padding-bottom:1.1rem;margin-bottom:.6rem;}}
.brand {{display:flex;align-items:center;gap:.9rem;}}
.tt {{font-family:'Outfit',sans-serif;font-size:2.1rem;font-weight:600;line-height:1.1;}}
.ts {{color:{MUTED};font-size:.95rem;margin-top:.15rem;}}
.badge {{border:1px solid {GOLD};color:#8A6B24;padding:.3rem .85rem;border-radius:999px;font-size:.82rem;white-space:nowrap;}}
.h {{font-family:'Outfit',sans-serif;font-size:1.4rem;font-weight:600;margin:1.3rem 0 .5rem;padding-bottom:.3rem;border-bottom:1px solid {LINE};}}
.result {{border:1px solid {LINE};border-top:3px solid {GOLD};border-radius:4px;padding:1.6rem 1.8rem;background:#FFFEFB;}}
.rl {{color:{MUTED};font-size:.92rem;}}
.rv {{font-family:'Outfit',sans-serif;font-size:4.4rem;font-weight:600;line-height:1.05;}}
.rv span {{font-size:1.4rem;color:{GOLD};font-weight:500;margin-left:.3rem;}}
.rr {{font-size:.95rem;margin-top:.1rem;}}
.rg {{margin-top:.9rem;font-size:.9rem;color:{MUTED};}} .rg b {{color:{INK};}}
.stats {{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin:1rem 0;}}
.stat {{border:1px solid {LINE};border-radius:8px;padding:.8rem 1rem;}}
.sl {{color:{MUTED};font-size:.78rem;}} .sv {{font-size:1.25rem;font-weight:600;}} .sn {{color:{MUTED};font-size:.78rem;margin-top:.1rem;}}
.sr {{display:grid;grid-template-columns:10.5rem 1fr 5.5rem;gap:.8rem;align-items:center;margin:.45rem 0;font-size:.88rem;}}
.sb {{height:8px;background:#F3EFE6;border-radius:4px;}} .sb i {{display:block;height:100%;border-radius:4px;}}
.mix {{border:1px solid {LINE};border-radius:8px;padding:1rem 1.1rem;font-size:.9rem;line-height:1.7;}}
.mix b {{font-family:'Outfit',sans-serif;font-size:1.8rem;font-weight:600;color:{INK};}}
.stButton > button {{width:100%;border-radius:8px;font-weight:500;}}
.stButton > button[kind="secondary"] {{border:1px solid {LINE};background:#fff;}}
.stButton > button[kind="secondary"]:hover {{border-color:{GOLD};color:#8A6B24;}}
</style>""")

if model is None:
    st.error("Trained model not found at models/best_model.joblib. Run notebook 07 first.")
    st.stop()

best = results.loc[results.R2.idxmax()]
err = typical_error(model)
logo = (f'<svg width="40" height="40" viewBox="0 0 40 40" fill="none"><rect x="1.5" y="1.5" width="37" height="37" rx="6" '
        f'stroke="{GOLD}" stroke-width="1.5"/><path d="M10 28L20 11L30 28Z" stroke="{GOLD}" stroke-width="2" stroke-linejoin="round"/></svg>')
html(f"""<div class="top"><div class="brand">{logo}<div><div class="tt">Concrete Strength Predictor</div>
<div class="ts">Estimate how strong a concrete mix will be before you pour it.</div></div></div>
<div class="badge">Accuracy: R² {best.R2:.3f}</div></div>""")

for k, v in PRESETS["Standard structural"].items():
    st.session_state.setdefault(k, int(v) if k == "age" else float(v))

t_pred, t_design, t_how, t_team = st.tabs(["Predict", "Design a mix", "How it works", "Contributors"])

# ───────────── Predict ─────────────
with t_pred:
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        html('<div class="h">Start from a typical mix</div>')
        pc = st.columns(2)
        for i, (n, v) in enumerate(PRESETS.items()):
            pc[i % 2].button(n, key=f"pre{i}", on_click=set_mix, args=(v,))
        for title, keys in GROUPS:
            html(f'<div class="h">{title}</div>')
            for col, k in zip(st.columns(len(keys)), keys):
                lab, unit, hlp, lo, hi, step, _ = VARS[k]
                col.number_input(f"{lab} ({unit})", lo, hi, step=step, key=k, help=hlp)

    m = {k: st.session_state[k] for k in VARS}
    pred = one(m)
    lo_p, hi_p = max(pred - err, 0), pred + err
    wc, binder = m["w"] / m["c"], m["c"] + m["s"] + m["f"]
    weight = binder + m["w"] + m["sp"] + m["g"] + m["sa"]
    if pred >= 40:
        grade, use = "High-strength", "Bridges, tall buildings, heavy loads."
    elif pred >= 20:
        grade, use = "Standard structural", "Slabs, beams, columns, foundations."
    else:
        grade, use = "Light-duty", "Paths, blinding, non-structural work."
    wc_note = ("Very low: strong but stiff" if wc < 0.4 else "Low: strong and durable" if wc <= 0.5
               else "Typical" if wc <= 0.65 else "High: weaker, less durable")

    with right:
        html(f"""<div class="result"><div class="rl">Estimated strength after {m['age']} days</div>
        <div class="rv">{pred:.1f}<span>MPa</span></div>
        <div class="rr">Likely between {lo_p:.1f} and {hi_p:.1f} MPa</div>
        <div class="rg"><b>{grade}.</b> {use}</div></div>""")
        html(f"""<div class="stats">
        <div class="stat"><div class="sl">Water-to-cement ratio</div><div class="sv">{wc:.2f}</div><div class="sn">{wc_note}</div></div>
        <div class="stat"><div class="sl">Total binder</div><div class="sv">{binder:.0f} kg/m³</div><div class="sn">Cement + slag + fly ash</div></div>
        <div class="stat"><div class="sl">Total weight</div><div class="sv">{weight:.0f} kg/m³</div><div class="sn">Typical: 2,200 to 2,500</div></div></div>""")

        out = [VARS[k][0].lower() for k in VARS if not clean[VARS[k][6]].min() <= m[k] <= clean[VARS[k][6]].max()]
        if out:
            st.warning(f"Outside the range the model learned from: {', '.join(out)}. Treat this estimate with caution.")
        if wc > 0.65:
            st.warning("Water-to-cement ratio is above 0.65. Expect lower strength and durability.")

        html('<div class="h">How strength grows</div>')
        ages = [1, 3, 7, 14, 28, 56, 90, 180]
        curve = predict(pd.DataFrame([{**m, "age": a} for a in ages]))
        cdf = pd.DataFrame({"Days": ages, "MPa": curve, "lo": np.maximum(curve - err, 0), "hi": curve + err})
        x = alt.X("Days:Q", scale=alt.Scale(type="log"), axis=alt.Axis(values=ages, title="Days of curing"))
        base = alt.Chart(cdf).encode(x=x)
        chart = (base.mark_area(color=GOLD, opacity=0.14).encode(y=alt.Y("lo:Q", title="Strength (MPa)"), y2="hi:Q")
                 + base.mark_line(color=GOLD, strokeWidth=2.5).encode(y="MPa:Q")
                 + base.mark_point(color=GOLD, filled=True, size=45).encode(y="MPa:Q", tooltip=["Days", alt.Tooltip("MPa:Q", format=".1f")])
                 + alt.Chart(pd.DataFrame({"Days": [m["age"]]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="Days:Q"))
        st.altair_chart(chart.properties(width="container", height=230)
                        .configure(font="Outfit")
                        .configure_axis(grid=True, gridColor="#F0ECE2", domain=False, labelColor=MUTED, titleColor=MUTED)
                        .configure_view(strokeWidth=0))

        html('<div class="h">What would change this result</div>')
        deltas = [(lab, one({**m, k: m[k] + d}) - pred) for lab, k, d in SENS]
        top = max(abs(d) for _, d in deltas) or 1
        rows = "".join(
            f'<div class="sr"><span>{lab}</span><div class="sb"><i style="width:{abs(d) / top * 100:.0f}%;'
            f'background:{GOLD if d >= 0 else "#B9B3A5"}"></i></div><span>{d:+.1f} MPa</span></div>' for lab, d in deltas)
        html(rows)

# ───────────── Design a mix ─────────────
with t_design:
    st.write("Tell us the strength you need. We try thousands of realistic mixes and show the ones that use the least cement.")
    a, b, c = st.columns(3)
    target = a.slider("Strength needed (MPa)", 10, 70, 30)
    dage = b.select_slider("Curing time (days)", [7, 14, 28, 56, 90], 28)
    margin = c.slider("Safety margin (MPa)", 0, 10, 4, help=f"Extra strength on top of your target. The model's typical error is about ±{err:.0f} MPa.")
    if st.button("Find mixes", type="primary", key="find"):
        rng, n = np.random.default_rng(42), 12000
        cols = {"c": "Cement", "s": "Slag", "f": "FlyAsh", "w": "Water", "sp": "Superplasticizer", "g": "CoarseAggregate", "sa": "FineAggregate"}
        zero = {"s": 0.35, "f": 0.45, "sp": 0.1}
        cand = pd.DataFrame({k: np.where(rng.random(n) < zero.get(k, 0), 0, rng.uniform(*clean[col].quantile([.05, .95]), n))
                             for k, col in cols.items()})
        cand[["c", "s", "f", "w", "g", "sa"]] = cand[["c", "s", "f", "w", "g", "sa"]].round(0)
        cand["sp"], cand["age"] = cand.sp.round(1), dage
        tot = clean[BASE[:7]].sum(axis=1).quantile([.025, .975])
        cand["total"] = cand[["c", "s", "f", "w", "sp", "g", "sa"]].sum(axis=1)
        cand = cand[cand.total.between(*tot) & (cand.w / cand.c).between(0.28, 0.7)].copy()
        cand["pred"] = predict(cand)
        cand = cand[cand.pred >= target + margin].sort_values("c")
        picks = []
        for _, r in cand.iterrows():
            if all(abs(r.c - p.c) >= 12 or abs(r.w - p.w) >= 8 for p in picks):
                picks.append(r)
            if len(picks) == 3:
                break
        st.session_state["found"] = (picks, target, dage)
    if "found" in st.session_state:
        picks, tg, dg = st.session_state["found"]
        if not picks:
            st.info("No realistic mix reached that strength. Lower the target or the safety margin, or allow a longer curing time.")
        for col, (i, r) in zip(st.columns(3), enumerate(picks, 1)):
            with col:
                html(f"""<div class="mix"><b>{r.pred:.1f} MPa</b> at {dg} days<br>Cement {r.c:.0f} kg<br>Slag {r.s:.0f} kg<br>
                Fly ash {r.f:.0f} kg<br>Water {r.w:.0f} kg<br>Additive {r.sp:.1f} kg<br>Gravel {r.g:.0f} kg<br>Sand {r.sa:.0f} kg</div>""")
                st.button("Use this mix", key=f"use{i}", on_click=set_mix, args=({k: r[k] for k in VARS if k != "age"} | {"age": dg},))
        if picks:
            st.caption("Loaded mixes appear in the Predict tab. These are model estimates, so confirm with a trial mix in the lab.")

# ───────────── How it works ─────────────
with t_how:
    st.write("The app uses a machine learning model. It studied 1,005 real lab test results (mix recipe in, measured strength out) "
             "and learned the patterns, such as less water and more curing time giving stronger concrete. "
             "When you enter a mix, it predicts the strength it learned that kind of mix reaches.")
    s1, s2, s3 = st.columns(3)
    for col, (lab, val, note) in zip((s1, s2, s3), [
        ("Accuracy (R²)", f"{best.R2:.3f}", "1.0 would be perfect"),
        ("Typical error", f"±{err:.1f} MPa", "Holds for 80% of test mixes"),
        ("Tested on", f"{len(test)} mixes", "Never seen during training")]):
        col.markdown(f'<div class="stat"><div class="sl">{lab}</div><div class="sv">{val}</div><div class="sn">{note}</div></div>', unsafe_allow_html=True)

    html('<div class="h">Models compared</div>')
    rdf = results.sort_values("R2")
    st.altair_chart(alt.Chart(rdf).mark_bar(size=18).encode(
        y=alt.Y("Model:N", sort=None, title=None), x=alt.X("R2:Q", title="R² (higher is better)", scale=alt.Scale(domain=[0, 1])),
        color=alt.condition(alt.datum.R2 == float(best.R2), alt.value(GOLD), alt.value("#DDD7C7")),
        tooltip=["Model", "R2", "RMSE", "MAE"]).properties(width="container", height=240)
        .configure(font="Outfit")
        .configure_axis(grid=False, domain=False, labelColor=MUTED, titleColor=MUTED).configure_view(strokeWidth=0))
    st.dataframe(results, hide_index=True)

    html('<div class="h">What matters most to the model</div>')
    imp = pd.DataFrame({"Factor": [NICE.get(f, f) for f in ALL], "Importance": model.named_steps["model"].feature_importances_}).sort_values("Importance")
    st.altair_chart(alt.Chart(imp).mark_bar(size=14, color=GOLD).encode(
        y=alt.Y("Factor:N", sort=None, title=None), x=alt.X("Importance:Q", axis=alt.Axis(format="%"), title=None))
        .properties(width="container", height=260).configure(font="Outfit").configure_axis(grid=False, domain=False, labelColor=MUTED).configure_view(strokeWidth=0))

    html('<div class="h">What each input means</div>')
    st.dataframe(pd.DataFrame([{"Input": f"{v[0]} ({v[1]})", "What it is": v[2],
                                "Range in the data": f"{clean[v[6]].min():g} to {clean[v[6]].max():g}"} for v in VARS.values()]), hide_index=True)

    html('<div class="h">Limits to keep in mind</div>')
    st.markdown(
        "- The 1,005 records come from about 430 different mixes, each tested at several ages, so the model is most reliable on mixes similar to those.\n"
        "- On completely new mixes, accuracy is lower than the headline score. It is a fast estimate, not a replacement for lab testing.\n"
        "- It does not know cement type, temperature, or how the concrete was placed and cured.\n"
        "- Values outside the ranges above are guesses, and the app warns you when that happens.")

# ───────────── Contributors ─────────────
TEAM = [('Abiodun Olaoluwa Anuoluwapo', '24/0094', 'Project Lead & Deployment'), ('Adebayo Kehinde Abraham', '24/1866', 'Data Acquisition & Sourcing'), ('Ajani Samuel Eyitemi', '24/0910', 'Data Cleaning & Preprocessing'), ('Akintoye Abdul-Jabar Oluwatobiloba', '24/1420', 'Exploratory Data Analysis'), ('Babalola Oluwayoyinsola Nathan', '24/0485', 'Feature Engineering & Scaling'), ('Igbafe Alicia-Rhema Ayomikun', '24/0960', 'Baseline Modeling'), ('Omorogieva Idahosa Anthony', '24/0976', 'QA Testing')]
with t_team:
    html('<div class="h">The team behind this project</div>')
    st.write("Built for our Machine Learning course. Thank you to everyone who put in the work.")
    html("""<style>.tm {grid-template-columns:1.6fr .6fr 1.4fr;padding:.7rem 0;border-bottom:1px solid #E9E4D8;font-size:.95rem;}
    .tm.hd {color:#6E6A60;font-size:.8rem;} .tm span:first-child {font-weight:500;}</style>""")
    html('<div class="sr tm hd"><span>Name</span><span>Matric no.</span><span>Role</span></div>' +
         "".join(f'<div class="sr tm"><span>{n}</span><span>{m}</span><span>{r}</span></div>' for n, m, r in TEAM))
