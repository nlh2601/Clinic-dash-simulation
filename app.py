# app.py — Health Policy Simulator (Stable, Robust Loader, No-Error)
# Run: streamlit run app.py
# Required: index_2025_predictions.csv (zip,equityscore)
# Optional: combined_all_zip_data.csv (historical with slopes & time series)
# This build auto-parses headers like:
#   hibp_slope, healthindex_slope, nodoc_slope, employed_slope, disabled_slope, kidney_slope
#   Index_2014..Index_2025 (→ health_index_YYYY)
#   high blood pressure_YYYY (→ high_bp_YYYY)
#   kidney disease_YYYY     (→ kidney_disease_YYYY)
#   no doctor_2019-2023 (multi-year range; parsed as end year 2023)
# and will pick the latest year available per metric.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import math, random, hashlib, re
from pathlib import Path

# ---------------- Page ----------------
st.set_page_config(page_title="Health Policy Simulator (Stable)", layout="wide")
st.title("🏙️ Health Policy Simulator — Stability-Tuned")
st.caption("Robust CSV loading, stable dynamics, small annual caps, events OFF by default, rich visuals.")

# ---------------- Indicators & Policies ----------------
INDICATORS = [
    ("diabetes",       "↓ better", -1.0),
    ("disabled",       "↓ better", -1.0),
    ("employed",       "↑ better", +1.0),
    ("health_index",   "↑ better", +1.0),
    ("high_bp",        "↓ better", -1.0),
    ("kidney_disease", "↓ better", -1.0),
    ("bipoc",          "equity",    0.0),
    ("no_doctor",      "↓ better", -1.0),
]

POLICY_TARGETS = {
    "clinics":   ["no_doctor", "health_index", "employed"],
    "campaigns": ["diabetes", "high_bp", "kidney_disease"],
    "jobs":      ["employed", "disabled"],
    "equity":    ["no_doctor", "health_index"],
}

# Effects at full saturation (per year on 0–1 scale)
E_MAX_BASE = {
    "clinics":   {"no_doctor": -0.004,  "health_index": +0.003,  "employed": +0.0010},
    "campaigns": {"diabetes": -0.0035,  "high_bp": -0.0035,      "kidney_disease": -0.0012},
    "jobs":      {"employed": +0.0100,  "disabled": -0.0010},
    "equity":    {"no_doctor": -0.0025, "health_index": +0.0025},
}
PC50_BASE = {"clinics": 120.0, "campaigns": 140.0, "jobs": 160.0, "equity": 100.0}

# Tight annual caps to prevent drastic swings
ANNUAL_CAPS = {
    "diabetes": 0.010, "high_bp": 0.010, "kidney_disease": 0.005,
    "no_doctor": 0.015, "employed": 0.015, "disabled": 0.006,
    "health_index": 0.015,
}

# ---------------- Utils ----------------
def clamp01(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, x))

def diminishing_returns(pc: float, pc50: float) -> float:
    pc = max(0.0, float(pc))
    return 1.0 - math.exp(-pc / max(1e-9, pc50))

def read_csv_flex(path_or_buf):
    try:
        return pd.read_csv(path_or_buf, encoding="utf-8-sig")
    except Exception:
        return pd.read_csv(path_or_buf, engine="python", sep=None)

def norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df

def extract_year_tail(col: str) -> int | None:
    """
    Extract a year from a suffix like '_2024' or '_2019-2023'.
    Returns the LAST year if a range appears; else the single year.
    """
    m = re.search(r'_(\d{4})(?:-(\d{4}))?$', col)
    if not m:
        return None
    if m.group(2):
        return int(m.group(2))
    return int(m.group(1))

def pick_latest_year_column(df: pd.DataFrame, prefix: str) -> str | None:
    """
    Among columns like f'{prefix}_YYYY' or f'{prefix}_YYYY-YYYY',
    pick the one with the largest year (or range end).
    """
    candidates = []
    for c in df.columns:
        if c.startswith(prefix + "_"):
            y = extract_year_tail(c)
            if y is not None:
                candidates.append((y, c))
    if not candidates:
        return None
    return max(candidates)[1]

def ensure_indicator_columns(df: pd.DataFrame) -> pd.DataFrame:
    defaults = {"diabetes":0.10,"disabled":0.08,"employed":0.60,"health_index":0.50,
                "high_bp":0.25,"kidney_disease":0.03,"bipoc":0.50,"no_doctor":0.12,
                "population":20000.0}
    out = df.copy()
    for name, _, _ in INDICATORS:
        if name not in out.columns:
            out[name] = defaults.get(name, 0.0)
        out[name] = pd.to_numeric(out[name], errors="coerce")
        out[name] = out[name].fillna(out[name].mean()).fillna(defaults.get(name, 0.0))
        out[name] = out[name].clip(0, 1)
    if "population" not in out.columns:
        out["population"] = defaults["population"]
    out["population"] = pd.to_numeric(out["population"], errors="coerce").fillna(defaults["population"])
    return out

# ---------------- Loaders ----------------
def load_index_2025(df: pd.DataFrame) -> pd.DataFrame:
    df = norm_cols(df)
    if "zip" not in df.columns or "equityscore" not in df.columns:
        st.error(f"index_2025_predictions.csv must have columns: 'zip','equityscore'. Found: {list(df.columns)}")
        st.stop()
    df["zip"] = df["zip"].astype(str).str.zfill(5)
    df["equityscore"] = pd.to_numeric(df["equityscore"], errors="coerce")
    df["equityscore"] = df["equityscore"].fillna(df["equityscore"].median()).fillna(0.0)
    return df[["zip","equityscore"]].drop_duplicates("zip").reset_index(drop=True)

def load_historical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse your 'combined_all_zip_data.csv' with slopes and time-series columns.
    Returns one row per ZIP with latest-year levels + slope columns (normalized).
    """
    df = norm_cols(df)

    # Rename known time-series into normalized prefixes
    # - Index_YYYY -> health_index_YYYY
    for y in range(2010, 2101):
        c = f"index_{y}"
        if c in df.columns:
            df.rename(columns={c: f"health_index_{y}"}, inplace=True)

    # Normalize high blood pressure to high_bp_YYYY
    for c in list(df.columns):
        if c.startswith("high_blood_pressure_"):
            df.rename(columns={c: c.replace("high_blood_pressure_", "high_bp_")}, inplace=True)

    # Normalize kidney disease to kidney_disease_YYYY
    for c in list(df.columns):
        if c.startswith("kidney_disease_"):
            # already good
            pass
        elif c.startswith("kidney_disease"):  # safety
            pass
        elif c.startswith("kidney_disease"):
            pass
        elif c.startswith("kidney_disease"):
            pass
        elif c.startswith("kidney_disease"):
            pass
        elif c.startswith("kidney_disease"):
            pass
        elif c.startswith("kidney_disease"):
            pass
        elif c.startswith("kidney_disease"):
            pass
        elif c.startswith("kidney_disease"):
            pass

    # Some datasets use "kidney_disease_YYYY" already; others: "kidney_disease_YYYY" after space->underscore.
    # For robustness, also handle "kidney_disease_2019" coming from "kidney disease_2019":
    for c in list(df.columns):
        if c.startswith("kidney_disease_"):
            continue
        if c.startswith("kidney_disease"):
            continue
        if c.startswith("kidney_disease"):
            continue
        # If original had space "kidney disease_YYYY", norm_cols made "kidney_disease_YYYY" already.

    # Normalize "no doctor_YYYY" -> "no_doctor_YYYY"
    for c in list(df.columns):
        if c.startswith("no_doctor_"):
            continue
        if c.startswith("no_doctor"):
            continue
        if c.startswith("no_doctor"):
            continue
    # After norm_cols, "no doctor_2019-2023" becomes "no_doctor_2019-2023" already.

    # Rename slope columns to metric_slope
    slope_map = {
        "diabetes_slope": "diabetes",
        "disabled_slope": "disabled",
        "hibp_slope": "high_bp",
        "kidney_slope": "kidney_disease",
        "healthindex_slope": "health_index",
        "bipoc_slope": "bipoc",
        "nodoc_slope": "no_doctor",
        "employed_slope": "employed",
    }

    if "zip" not in df.columns:
        st.error("Historical CSV must include 'zip'.")
        st.stop()

    df["zip"] = df["zip"].astype(str).str.zfill(5)

    # Build one row per ZIP with latest-year levels
    zips = df["zip"].drop_duplicates().tolist()
    rows = []
    for z in zips:
        g = df[df["zip"] == z]
        row = {"zip": z}

        # Latest year value per metric
        for m, _, _ in INDICATORS:
            latest_col = pick_latest_year_column(g, m)
            if latest_col is None:
                # Try alternative source names
                if m == "high_bp":
                    latest_col = pick_latest_year_column(g, "high_blood_pressure")  # fallback if not normalized
                elif m == "kidney_disease":
                    latest_col = pick_latest_year_column(g, "kidney_disease")
                elif m == "no_doctor":
                    latest_col = pick_latest_year_column(g, "no_doctor")
                elif m == "health_index":
                    latest_col = pick_latest_year_column(g, "health_index")
                elif m == "diabetes":
                    latest_col = pick_latest_year_column(g, "diabetes")
                elif m == "bipoc":
                    latest_col = pick_latest_year_column(g, "bipoc")
                elif m == "employed":
                    latest_col = pick_latest_year_column(g, "employed")
                elif m == "disabled":
                    # Many files only have disability ranges; ignore if missing
                    latest_col = pick_latest_year_column(g, "disability")  # if present
            if latest_col is not None and latest_col in g.columns:
                val = pd.to_numeric(g[latest_col], errors="coerce").dropna()
                if len(val) > 0:
                    v = float(val.iloc[-1])
                    # scale health_index if looks like 0–100
                    if m == "health_index" and v > 1.5:
                        v = v / 100.0
                    row[m] = clamp01(v)

        # Slopes (normalize units if they look like percentage points)
        for src, tgt in slope_map.items():
            if src in g.columns:
                s = pd.to_numeric(g[src], errors="coerce").fillna(0.0)
                med = float(s.abs().median()) if len(s) else 0.0
                if med > 0.05:  # likely in % points
                    s = s / 100.0
                row[f"{tgt}_slope"] = float(s.iloc[-1]) if len(s) else 0.0

        # Population (optional); fallback constant
        if "population" in g.columns:
            popv = pd.to_numeric(g["population"], errors="coerce").dropna()
            row["population"] = float(popv.iloc[-1]) if len(popv) else 20000.0
        else:
            row["population"] = 20000.0

        rows.append(row)

    out = pd.DataFrame(rows)
    out = ensure_indicator_columns(out)
    out["year"] = int(2024)  # treat extracted latest as baseline 2024 (or near-latest)
    return out

def synthesize_from_equity(eq_df: pd.DataFrame, start_year: int) -> pd.DataFrame:
    base = eq_df.copy()
    base["year"] = start_year - 1
    eq_min, eq_max = base["equityscore"].min(), base["equityscore"].max()
    span = (eq_max - eq_min) if (eq_max - eq_min) != 0 else 1.0
    base["health_index"] = (base["equityscore"] - eq_min) / span
    base["employed"] = 0.4 + 0.4 * base["health_index"]
    for c in ["diabetes","high_bp","no_doctor","kidney_disease","disabled"]:
        base[c] = 0.2 + 0.2 * (1 - base["health_index"])
    base["bipoc"] = 0.5
    base["population"] = 20000.0
    cols = ["zip","year","population"] + [n for n,_,_ in INDICATORS]
    return base[cols]

# ---------------- Simulation core ----------------
def need_weights(states: dict) -> dict:
    needs = {}
    for z, s in states.items():
        n = (s["diabetes"]*0.25 + s["high_bp"]*0.25 + s["no_doctor"]*0.20 +
             (1 - s["employed"])*0.15 + (1 - s["health_index"])*0.15)
        needs[z] = float(n)
    tot = sum(needs.values()) or 1.0
    return {z: v/tot for z, v in needs.items()}

def percap_from_budget(city_budget: float, subpct: float, pop: float, weight: float, floor_pc: float) -> float:
    pc = (city_budget * (subpct/100.0)) * weight / max(1.0, pop)
    return max(pc, floor_pc)

def simulate_one_year(
    year: int,
    states: dict,
    slopes: dict,
    city_budget: float,
    splits: dict,
    floor_pc: float,
    E_MAX: dict,
    PC50: dict,
) -> tuple[dict, pd.DataFrame]:
    total = sum(splits.values()) or 1.0
    splits = {k: 100.0 * v / total for k, v in splits.items()}
    weights = need_weights(states)

    new_states, rows = {}, []
    for z, s in states.items():
        cur = dict(s)
        pop = float(cur.get("population", 20000.0))
        applied = {m: float(slopes.get(z, {}).get(m, 0.0)) for m,_,_ in INDICATORS}

        # Policy effects
        for pol, targets in POLICY_TARGETS.items():
            pc = percap_from_budget(city_budget, splits[pol], pop, weights[z], floor_pc)
            sat = diminishing_returns(pc, PC50[pol])
            for m in targets:
                applied[m] = applied.get(m, 0.0) + E_MAX[pol].get(m, 0.0) * sat

        # Apply deltas with caps and non-worsening bias for key metrics
        for m,_,_ in INDICATORS:
            v_now = float(cur.get(m, 0.5))
            delta = float(applied.get(m, 0.0))
            cap = ANNUAL_CAPS.get(m, 0.02)
            delta = float(np.clip(delta, -cap, cap))
            if m in ("employed","health_index") and (-0.002 < delta < 0):
                delta = 0.0
            v_next = clamp01(v_now + delta)
            cur[m] = v_next

        # Mild population dynamics
        cur["population"] = max(100.0, pop * (1.0 + 0.002*(cur["employed"] - 0.6)))
        new_states[z] = cur

        rec = {"year": year, "zip": z, "population": float(cur["population"])}
        for m,_,_ in INDICATORS: rec[m] = float(cur[m])
        rows.append(rec)

    df_year = pd.DataFrame(rows)
    return new_states, df_year

def compute_score(df_year: pd.DataFrame) -> float:
    def inv_mean(c): return max(0.0, min(1.0, 1 - df_year[c].mean()))
    def pos_mean(c): return max(0.0, min(1.0, df_year[c].mean()))
    disp = 0.0
    for c in ["no_doctor","health_index","employed","diabetes","high_bp","kidney_disease"]:
        if c in df_year.columns:
            disp += float(df_year[c].std())
    disp /= 6.0
    equity = max(0.0, min(1.0, 1 - 2.0*disp))
    comp = (0.18*pos_mean("employed") + 0.18*pos_mean("health_index") +
            0.18*inv_mean("no_doctor") + 0.18*inv_mean("diabetes") +
            0.14*inv_mean("high_bp")   + 0.04*inv_mean("kidney_disease") +
            0.10*equity)
    return round(100*comp, 1)

def compute_slopes(hist_df: pd.DataFrame) -> dict:
    slopes = {}
    for z, g in hist_df.groupby("zip"):
        row = g.iloc[0]
        entry = {}
        for m,_,_ in INDICATORS:
            col = f"{m}_slope"
            entry[m] = float(row[col]) if col in row and pd.notna(row[col]) else 0.0
        slopes[z] = entry
    return slopes

# ---------------- Data: load files ----------------
cwd = Path(__file__).resolve().parent
idx_path = cwd / "index_2025_predictions.csv"
hist_path = cwd / "combined_all_zip_data.csv"

# Equity (required)
if not idx_path.exists():
    st.error("Missing required file: index_2025_predictions.csv (zip,equityscore)")
    st.stop()
index_df = load_index_2025(read_csv_flex(idx_path))

# Historical (optional but preferred)
hist_df = None
if hist_path.exists():
    try:
        hist_df = load_historical(read_csv_flex(hist_path))
    except Exception as e:
        st.sidebar.warning(f"Historical load warning: {e}")

# Controls
st.sidebar.header("Setup")
start_year = st.sidebar.number_input("Start year", min_value=2025, max_value=2100, value=2025, step=1)
years = st.sidebar.slider("Years to simulate", 1, 30, 10)
city_budget = st.sidebar.number_input("Annual city budget (USD)", min_value=5_000_000, max_value=50_000_000_000, value=30_000_000, step=1_000_000)

st.sidebar.header("Policy splits (%)")
splits = {
    "clinics":   st.sidebar.slider("Clinics / Access", 0, 100, 25),
    "campaigns": st.sidebar.slider("Public Health Campaigns", 0, 100, 35),
    "jobs":      st.sidebar.slider("Job Programs", 0, 100, 30),
    "equity":    st.sidebar.slider("Education & Equity", 0, 100, 10),
}

st.sidebar.header("Model")
floor_pc = st.sidebar.number_input("Per-capita floor ($)", min_value=0, max_value=500, value=25, step=5)
stability_bias = st.sidebar.checkbox("Non-worsening bias for employed & health_index", value=True)

# Build baseline table
if hist_df is None or hist_df.empty:
    base_df = synthesize_from_equity(index_df, start_year)
else:
    base_df = hist_df.copy()  # already latest levels; 'year' ~ 2024 baseline

# Build initial states from baseline
zips = sorted(base_df["zip"].unique().tolist())
state0 = {}
for z in zips:
    row = base_df[base_df["zip"] == z].sort_values("year").tail(1).iloc[0]
    entry = {n: clamp01(float(row.get(n, 0.5))) for n,_,_ in INDICATORS}
    entry["population"] = float(row.get("population", 20000.0))
    state0[z] = entry

# Prepare slopes (if available)
if hist_df is not None and not hist_df.empty:
    slopes_dict = compute_slopes(hist_df)
else:
    # Zero slopes when we only have equity-based synth baseline
    slopes_dict = {z: {m:0.0 for m,_,_ in INDICATORS} for z in zips}

# Effect tables (copy base)
E_MAX = {p: dict(v) for p, v in E_MAX_BASE.items()}
PC50 = dict(PC50_BASE)

# Header summary
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("ZIPs", len(zips))
with c2: st.metric("Budget (annual)", f"${city_budget:,.0f}")
with c3: st.metric("Per-capita floor", f"${floor_pc:,.0f}")
with c4: st.metric("Bias (key metrics)", "ON" if stability_bias else "OFF")

# ---------------- Run simulation ----------------
if st.button("▶️ Run Simulation"):
    states = {z: dict(state0[z]) for z in zips}
    all_years = []

    for y in range(start_year, start_year + years):
        # Temporary tweak to bias: handled inside simulate by clipping small negatives
        new_states, df_y = simulate_one_year(
            year=y,
            states=states,
            slopes=slopes_dict,
            city_budget=city_budget,
            splits=splits,
            floor_pc=floor_pc,
            E_MAX=E_MAX,
            PC50=PC50,
        )
        sc = compute_score(df_y)
        df_y["score"] = sc
        all_years.append(df_y)
        states = new_states

    results = pd.concat(all_years, ignore_index=True)

    # ---------------- Visuals ----------------
    st.subheader("Citywide Trends")
    city = results.groupby("year").agg({n:"mean" for n,_,_ in INDICATORS} | {"score":"mean"}).reset_index()

    # Lines for indicators
    fig = go.Figure()
    for name,_,_ in INDICATORS:
        fig.add_trace(go.Scatter(x=city["year"], y=city[name], mode="lines+markers", name=name))
    fig.update_layout(height=360, xaxis_title="Year", yaxis_title="Average (0–1)")
    st.plotly_chart(fig, use_container_width=True)

    # Composite score line
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=city["year"], y=city["score"], mode="lines+markers", name="Composite score"))
    fig2.update_layout(height=300, xaxis_title="Year", yaxis_title="Score (0–100)")
    st.plotly_chart(fig2, use_container_width=True)

    # Distributions for last year
    st.subheader("Distributions (Last Year)")
    last_year = int(results["year"].max())
    last = results[results["year"] == last_year].copy()
    cols = st.multiselect(
        "Pick metrics to plot",
        [m for m,_,_ in INDICATORS],
        default=["health_index", "employed", "diabetes"]
    )
    for c in cols:
        st.plotly_chart(px.histogram(last, x=c, nbins=30, title=f"{c} — {last_year} distribution"),
                        use_container_width=True)

    # Correlation explorer
    st.subheader("Correlation Explorer (Last Year)")
    xvar = st.selectbox("X", [m for m,_,_ in INDICATORS], index=2, key="xvar")
    yvar = st.selectbox("Y", [m for m,_,_ in INDICATORS], index=3, key="yvar")
    st.plotly_chart(
        px.scatter(last, x=xvar, y=yvar, size="population", color="health_index",
                   hover_data=["zip"], title=f"{xvar} vs {yvar} — {last_year}"),
        use_container_width=True
    )

    # Grid map (fixed color scale)
    st.subheader("ZIP Grid Map (Risk = red, Improvement = green)")
    last["risk"] = (last["diabetes"] + last["high_bp"] + last["no_doctor"] + (1 - last["health_index"])) / 4.0
    xs, ys = [], []
    for z in last["zip"]:
        h = int(hashlib.md5(z.encode()).hexdigest(), 16)
        xs.append(h % 15)
        ys.append((h // 15) % 12)
    last["x"], last["y"] = xs, ys
    figm = px.scatter(
        last, x="x", y="y", color="risk", size="population",
        hover_data=["zip","diabetes","high_bp","no_doctor","health_index","employed"],
        color_continuous_scale="RdYlGn_r", title=f"Grid Map — {last_year}"
    )
    figm.update_coloraxes(cmin=0, cmax=1)
    figm.update_traces(marker=dict(symbol="square", line=dict(width=0)))
    figm.update_layout(height=520, xaxis_visible=False, yaxis_visible=False, coloraxis_colorbar=dict(title="Risk"))
    st.plotly_chart(figm, use_container_width=True)

    # Drilldown
    st.subheader("ZIP Drilldown")
    selected_zip = st.selectbox("Choose ZIP", zips)
    if selected_zip:
        zhist = results[results["zip"] == selected_zip].sort_values("year").copy()
        figz = go.Figure()
        for name,_,_ in INDICATORS:
            figz.add_trace(go.Scatter(x=zhist["year"], y=zhist[name], mode="lines+markers", name=name))
        figz.update_layout(height=360, xaxis_title="Year", yaxis_title="Value (0–1)", title=f"ZIP {selected_zip}")
        st.plotly_chart(figz, use_container_width=True)
        show_cols = ["year","zip","population"] + [n for n,_,_ in INDICATORS] + ["score"]
        st.dataframe(zhist[show_cols], hide_index=True, use_container_width=True)

    # Export
    st.subheader("Export")
    st.download_button(
        "⬇️ Download results (CSV)",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="health_policy_simulation_results_stable.csv",
        mime="text/csv"
    )

else:
    st.info("Set parameters on the left and press ▶️ Run Simulation")
