# app.py — Health Policy Simulator (Stable, Visual)
# Run with: streamlit run app.py
# Needs: index_2025_predictions.csv (zip,equityscore)
# Optional: combined_all_zip_data.csv

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import math, random, hashlib
from pathlib import Path

# ---------------- Page setup ----------------
st.set_page_config(page_title="Health Policy Simulator (Stable)", layout="wide")
st.title("🏙️ Health Policy Simulator — Stability-Tuned")
st.caption("Stable dynamics, safe slopes, small caps, events OFF by default, richer graphs.")

# ---------------- Constants ----------------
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

E_MAX_BASE = {
    "clinics":   {"no_doctor": -0.004, "health_index": +0.003, "employed": +0.001},
    "campaigns": {"diabetes": -0.0035, "high_bp": -0.0035, "kidney_disease": -0.0012},
    "jobs":      {"employed": +0.01, "disabled": -0.001},
    "equity":    {"no_doctor": -0.0025, "health_index": +0.0025},
}
PC50_BASE = {"clinics":120,"campaigns":140,"jobs":160,"equity":100}
ANNUAL_CAPS = {"diabetes":0.01,"high_bp":0.01,"kidney_disease":0.005,
               "no_doctor":0.015,"employed":0.015,"disabled":0.006,"health_index":0.015}

# ---------------- Utils ----------------
def clamp01(x): 
    try: return max(0,min(1,float(x)))
    except: return 0.0

def diminishing(pc,pc50): 
    return 1.0 - math.exp(-pc/max(1e-9,pc50))

def load_index(path):
    df=pd.read_csv(path)
    df.columns=[c.strip().lower() for c in df.columns]
    if not {"zip","equityscore"} <= set(df.columns):
        st.error("index_2025_predictions.csv must have 'zip','equityscore'")
        st.stop()
    df["zip"]=df["zip"].astype(str).str.zfill(5)
    df["equityscore"]=pd.to_numeric(df["equityscore"],errors="coerce").fillna(0)
    return df[["zip","equityscore"]].drop_duplicates()

def synthesize(eq,start_year):
    df=eq.copy()
    df["year"]=start_year-1
    span=max(1e-9,df["equityscore"].max()-df["equityscore"].min())
    df["health_index"]=(df["equityscore"]-df["equityscore"].min())/span
    df["employed"]=0.4+0.4*df["health_index"]
    for c in ["diabetes","high_bp","no_doctor","kidney_disease","disabled"]:
        df[c]=0.2+0.2*(1-df["health_index"])
    df["bipoc"]=0.5; df["population"]=20000
    cols=["zip","year","population"]+[n for n,_,_ in INDICATORS]
    return df[cols]

def need_weights(states):
    needs={}
    for z,s in states.items():
        n=(s["diabetes"]*0.25+s["high_bp"]*0.25+s["no_doctor"]*0.2+(1-s["employed"])*0.15+(1-s["health_index"])*0.15)
        needs[z]=n
    tot=sum(needs.values()) or 1.0
    return {z:n/tot for z,n in needs.items()}

def percap(budget,pct,pop,w,floor): 
    return max((budget*(pct/100))*w/max(1,pop),floor)

# ---------------- Simulation ----------------
def simulate_one_year(year,states,budget,splits,floor,E_MAX,PC50,rng):
    weights=need_weights(states)
    new_states,rows={},[]
    for z,s in states.items():
        cur=s.copy(); applied={m:0.0 for m,_,_ in INDICATORS}
        pop=cur.get("population",20000)
        for pol,targets in POLICY_TARGETS.items():
            pc=percap(budget,splits[pol],pop,weights[z],floor)
            sat=diminishing(pc,PC50[pol])
            for m in targets:
                applied[m]+=E_MAX[pol].get(m,0)*sat
        # apply deltas
        for m,_,_ in INDICATORS:
            v=cur[m]; delta=applied.get(m,0)
            cap=ANNUAL_CAPS.get(m,0.02)
            delta=np.clip(delta,-cap,cap)
            if m in("employed","health_index") and -0.002<delta<0: delta=0
            cur[m]=clamp01(v+delta)
        cur["population"]=max(100,pop*(1+0.002*(cur["employed"]-0.6)))
        new_states[z]=cur
        rec={"year":year,"zip":z,"population":cur["population"]}
        for m,_,_ in INDICATORS: rec[m]=cur[m]
        rows.append(rec)
    return new_states,pd.DataFrame(rows)

def compute_score(df):
    pos=lambda c:max(0,min(1,df[c].mean()))
    inv=lambda c:max(0,min(1,1-df[c].mean()))
    disp=sum(df[c].std() for c in ["no_doctor","health_index","employed","diabetes","high_bp","kidney_disease"])/6
    equity=max(0,min(1,1-2*disp))
    score=(0.18*pos("employed")+0.18*pos("health_index")+0.18*inv("no_doctor")+
           0.18*inv("diabetes")+0.14*inv("high_bp")+0.04*inv("kidney_disease")+0.1*equity)
    return round(100*score,1)

# ---------------- Data ----------------
cwd=Path(__file__).resolve().parent
idx_path=cwd/"index_2025_predictions.csv"
if not idx_path.exists():
    st.error("Missing required index_2025_predictions.csv")
    st.stop()
index_df=load_index(idx_path)

start_year=st.sidebar.number_input("Start year",2025,2100,2025,1)
hist_df=synthesize(index_df,start_year)

zips=sorted(hist_df["zip"].unique())
state0={z:{n:float(hist_df.loc[hist_df["zip"]==z,n]) for n,_,_ in INDICATORS}|{"population":20000} for z in zips}

# ---------------- Sidebar controls ----------------
years=st.sidebar.slider("Years to simulate",1,30,10)
budget=st.sidebar.number_input("Annual budget",5_000_000,50_000_000_000,30_000_000,1_000_000)
splits={ "clinics":st.sidebar.slider("Clinics",0,100,25),
         "campaigns":st.sidebar.slider("Campaigns",0,100,35),
         "jobs":st.sidebar.slider("Jobs",0,100,30),
         "equity":st.sidebar.slider("Equity",0,100,10)}
floor=25.0; E_MAX=E_MAX_BASE; PC50=PC50_BASE
rng=random.Random(42)

# ---------------- Simulation run ----------------
if st.button("▶️ Run Simulation"):
    states=state0.copy()
    all_years=[]
    for y in range(start_year,start_year+years):
        states,df=simulate_one_year(y,states,budget,splits,floor,E_MAX,PC50,rng)
        df["score"]=compute_score(df)
        all_years.append(df)
    results=pd.concat(all_years)

    # ---- City averages over time ----
    st.subheader("Citywide Averages")
    city=results.groupby("year").mean(numeric_only=True).reset_index()
    fig=go.Figure()
    for m,_,_ in INDICATORS:
        fig.add_trace(go.Scatter(x=city["year"],y=city[m],mode="lines+markers",name=m))
    st.plotly_chart(fig,use_container_width=True)

    # ---- Composite score ----
    fig2=px.line(city,x="year",y="score",title="Composite Score")
    st.plotly_chart(fig2,use_container_width=True)

    # ---- Distribution histograms (last year) ----
    st.subheader("Distributions (last year)")
    last=results[results["year"]==results["year"].max()]
    cols=st.multiselect("Choose metrics", [m for m,_,_ in INDICATORS],["health_index","employed","diabetes"])
    for c in cols:
        st.plotly_chart(px.histogram(last,x=c,title=f"{c} distribution"),use_container_width=True)

    # ---- Correlation scatter ----
    st.subheader("Correlation Explorer")
    xvar=st.selectbox("X variable",[m for m,_,_ in INDICATORS],index=2)
    yvar=st.selectbox("Y variable",[m for m,_,_ in INDICATORS],index=3)
    st.plotly_chart(px.scatter(last,x=xvar,y=yvar,color="health_index",size="population",hover_data=["zip"]),
                    use_container_width=True)

    # ---- Grid map ----
    st.subheader("ZIP Grid Map")
    last["risk"]=(last["diabetes"]+last["high_bp"]+last["no_doctor"]+(1-last["health_index"]))/4
    last["x"],last["y"]=zip(*[(int(hashlib.md5(z.encode()).hexdigest(),16)%15,
                               (int(hashlib.md5(z.encode()).hexdigest(),16)//15)%12) for z in last["zip"]])
    figm=px.scatter(last,x="x",y="y",color="risk",size="population",hover_data=["zip"],color_continuous_scale="RdYlGn_r")
    figm.update_coloraxes(cmin=0,cmax=1); figm.update_traces(marker=dict(symbol="square"))
    st.plotly_chart(figm,use_container_width=True)

    # ---- Drilldown ----
    st.subheader("ZIP Drilldown")
    sel=st.selectbox("Choose ZIP",zips)
    if sel:
        zdf=results[results["zip"]==sel]
        figz=px.line(zdf,x="year",y=[m for m,_,_ in INDICATORS],title=f"ZIP {sel} trends")
        st.plotly_chart(figz,use_container_width=True)
        st.dataframe(zdf)

    # ---- Export ----
    st.subheader("Export results")
    st.download_button("Download CSV",results.to_csv(index=False).encode("utf-8"),
                       file_name="health_policy_simulation_results.csv",mime="text/csv")
else:
    st.info("Set parameters and press ▶️ Run Simulation")
