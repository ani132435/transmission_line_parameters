"""
Transmission Line Parameters & Voltage Sag Calculator
Run: python -m streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Transmission Line Calculator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Sans:ital,wght@0,300;0,400;0,500;0,600;1,300&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"], p, div, span, label {
    font-family: 'IBM Plex Sans', sans-serif !important;
}
body, .stApp { background-color: #0D1117 !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 3rem 2rem !important; max-width: 1280px !important; }

/* ── Scrollbar ───────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0D1117; }
::-webkit-scrollbar-thumb { background: #F59E0B; border-radius: 3px; }

/* ── Hero ────────────────────────────────────────────────── */
@keyframes fadeSlideDown {
    from { opacity: 0; transform: translateY(-24px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(24px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}
@keyframes pulse-amber {
    0%, 100% { box-shadow: 0 0 0 0 rgba(245,158,11,0); }
    50%       { box-shadow: 0 0 0 8px rgba(245,158,11,0.08); }
}
@keyframes gridMove {
    from { background-position: 0 0; }
    to   { background-position: 40px 40px; }
}
@keyframes lineGrow {
    from { width: 0; }
    to   { width: 100%; }
}
@keyframes countUp {
    from { opacity: 0; transform: scale(0.8); }
    to   { opacity: 1; transform: scale(1); }
}

.hero {
    position: relative;
    background: #0B1929;
    padding: 3.5rem 2.5rem 2.8rem;
    margin: 0 -2rem 0 -2rem;
    border-bottom: 2px solid rgba(245,158,11,0.4);
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(245,158,11,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(245,158,11,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
    animation: gridMove 8s linear infinite;
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 60px;
    background: linear-gradient(to top, rgba(13,17,23,0.5), transparent);
    pointer-events: none;
}
.hero-eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.25em;
    color: #F59E0B;
    text-transform: uppercase;
    margin-bottom: 1rem;
    animation: fadeSlideDown 0.6s ease both;
    display: flex;
    align-items: center;
    gap: 10px;
}
.hero-eyebrow::before {
    content: '';
    display: inline-block;
    width: 24px;
    height: 1px;
    background: #F59E0B;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
    margin-bottom: 0.8rem;
    animation: fadeSlideDown 0.6s 0.1s ease both;
}
.hero-title span { color: #F59E0B; }
.hero-sub {
    font-size: 14px;
    color: #4A6378;
    font-weight: 300;
    margin-bottom: 2rem;
    max-width: 600px;
    line-height: 1.7;
    animation: fadeSlideDown 0.6s 0.2s ease both;
}
.hero-pills {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    animation: fadeSlideUp 0.6s 0.3s ease both;
}
.hero-pill {
    background: rgba(245,158,11,0.07);
    border: 1px solid rgba(245,158,11,0.2);
    color: rgba(245,158,11,0.8);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    padding: 5px 12px;
    border-radius: 20px;
    transition: all 0.25s ease;
    cursor: default;
}
.hero-pill:hover {
    background: rgba(245,158,11,0.15);
    border-color: rgba(245,158,11,0.5);
    color: #F59E0B;
    transform: translateY(-2px);
}

/* ── Tabs ────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: #0B1929;
    border-radius: 0;
    border-bottom: 1px solid rgba(245,158,11,0.15);
    margin: 0 -2rem 1.5rem -2rem;
    padding-left: 2rem;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #4A6378 !important;
    padding: 16px 24px !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    transition: color 0.2s ease !important;
}
.stTabs [data-baseweb="tab"]:hover { color: #94A3B8 !important; }
.stTabs [aria-selected="true"] {
    color: #F59E0B !important;
    border-bottom: 2px solid #F59E0B !important;
}
.stTabs [data-baseweb="tab-panel"] { padding: 0 !important; }

/* ── Input card ──────────────────────────────────────────── */
.input-card {
    background: #111827;
    border-radius: 12px;
    padding: 1.4rem 1.4rem 1.1rem;
    border: 1px solid rgba(255,255,255,0.06);
    transition: border-color 0.3s ease, transform 0.3s ease;
    animation: fadeIn 0.5s ease both;
}
.input-card:hover {
    border-color: rgba(245,158,11,0.2);
}
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #F59E0B;
    margin-bottom: 1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid rgba(245,158,11,0.2);
    display: block;
}

/* ── Param boxes ─────────────────────────────────────────── */
.param-grid   { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 1rem; }
.param-grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 1rem; }

.param-box {
    background: #111827;
    border: 1px solid rgba(255,255,255,0.06);
    border-top: 2px solid #F59E0B;
    border-radius: 10px;
    padding: 1rem 1.1rem;
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    animation: fadeSlideUp 0.4s ease both;
}
.param-box:hover {
    transform: translateY(-3px);
    border-color: rgba(245,158,11,0.3);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}
.param-box.blue   { border-top-color: #3B82F6; }
.param-box.green  { border-top-color: #10B981; }
.param-box.red    { border-top-color: #EF4444; }
.param-box.purple { border-top-color: #8B5CF6; }
.param-box.blue:hover   { border-color: rgba(59,130,246,0.3); }
.param-box.green:hover  { border-color: rgba(16,185,129,0.3); }
.param-box.red:hover    { border-color: rgba(239,68,68,0.3); }
.param-box.purple:hover { border-color: rgba(139,92,246,0.3); }

.param-lbl {
    font-size: 9px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #4A6378;
    margin-bottom: 5px;
}
.param-val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.2rem;
    font-weight: 500;
    color: #E2E8F0;
    line-height: 1.2;
    transition: color 0.3s ease;
}
.param-unit   { font-size: 10px; color: #4A6378; display: block; margin-top: 3px; }
.param-formula { font-size: 9px; color: #2D3F52; font-family: 'IBM Plex Mono', monospace; margin-top: 4px; }

/* ── Model badge ─────────────────────────────────────────── */
.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 1rem;
    animation: pulse-amber 2s infinite;
}
.badge-short  { background: rgba(16,185,129,0.1);  color: #10B981; border: 1px solid rgba(16,185,129,0.3); }
.badge-medium { background: rgba(245,158,11,0.1);  color: #F59E0B; border: 1px solid rgba(245,158,11,0.3); }
.badge-long   { background: rgba(239,68,68,0.1);   color: #EF4444; border: 1px solid rgba(239,68,68,0.3); }

/* ── Sag result cards ────────────────────────────────────── */
.sag-result {
    background: linear-gradient(135deg, #0F1E32 0%, #0B1929 100%);
    border-radius: 14px;
    padding: 1.8rem;
    text-align: center;
    border: 1px solid rgba(245,158,11,0.15);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
    animation: fadeSlideUp 0.5s ease both;
}
.sag-result:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 32px rgba(0,0,0,0.4);
}
.sag-big {
    font-family: 'Syne', sans-serif;
    font-size: 3.2rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1;
    animation: countUp 0.6s ease both;
}
.sag-pu { font-family: 'IBM Plex Mono', monospace; font-size: 13px; color: #4A6378; margin-top: 4px; }
.sev-mild   { background: rgba(16,185,129,0.1);  color: #10B981; border: 1px solid rgba(16,185,129,0.3);  padding: 4px 14px; border-radius: 20px; font-size: 11px; font-weight: 600; display: inline-block; margin-top: 10px; }
.sev-mod    { background: rgba(245,158,11,0.1);  color: #F59E0B; border: 1px solid rgba(245,158,11,0.3);  padding: 4px 14px; border-radius: 20px; font-size: 11px; font-weight: 600; display: inline-block; margin-top: 10px; }
.sev-severe { background: rgba(239,68,68,0.1);   color: #EF4444; border: 1px solid rgba(239,68,68,0.3);   padding: 4px 14px; border-radius: 20px; font-size: 11px; font-weight: 600; display: inline-block; margin-top: 10px; }

/* ── Section heading ─────────────────────────────────────── */
.sec-head {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    color: #94A3B8;
    margin: 1.8rem 0 0.9rem;
    display: flex;
    align-items: center;
    gap: 10px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.sec-head::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(to right, rgba(255,255,255,0.06), transparent);
}

/* ── Matrix display ──────────────────────────────────────── */
.matrix-wrap {
    background: #060D18;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    border: 1px solid rgba(245,158,11,0.12);
    font-family: 'IBM Plex Mono', monospace;
    transition: border-color 0.3s ease;
}
.matrix-wrap:hover { border-color: rgba(245,158,11,0.3); }

/* ── Conductor table ─────────────────────────────────────── */
.cond-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.cond-table th { text-align: left; font-size: 9px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; color: #4A6378; padding: 10px 14px; border-bottom: 1px solid rgba(255,255,255,0.06); }
.cond-table td { padding: 12px 14px; border-bottom: 1px solid rgba(255,255,255,0.04); font-family: 'IBM Plex Mono', monospace; color: #94A3B8; transition: background 0.2s ease; }
.cond-table tr:hover td { background: rgba(245,158,11,0.04); }
.cond-table tr:last-child td { border-bottom: none; }
.cond-table .name-col { font-family: 'IBM Plex Sans', sans-serif; font-weight: 600; color: #E2E8F0; }
.cond-table .note-col { font-family: 'IBM Plex Sans', sans-serif; font-size: 12px; color: #4A6378; }

/* ── Sliders ─────────────────────────────────────────────── */
.stSlider > div > div > div > div { background: #F59E0B !important; }
.stSlider > div > div > div { background: rgba(255,255,255,0.08) !important; }
div[data-testid="stSlider"] label,
div[data-testid="stSelectbox"] label {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: #4A6378 !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: #060D18 !important;
    border-color: rgba(255,255,255,0.08) !important;
    color: #E2E8F0 !important;
}

/* ── Button ──────────────────────────────────────────────── */
.stButton > button {
    background: transparent !important;
    color: #F59E0B !important;
    border: 1px solid rgba(245,158,11,0.4) !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 10px 0 !important;
    width: 100% !important;
    transition: all 0.25s ease !important;
    letter-spacing: 0.04em !important;
}
.stButton > button:hover {
    background: rgba(245,158,11,0.08) !important;
    border-color: #F59E0B !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(245,158,11,0.15) !important;
}

/* ── Divider ─────────────────────────────────────────────── */
.stDivider { border-color: rgba(255,255,255,0.06) !important; }

/* ── Footer ──────────────────────────────────────────────── */
.footer {
    text-align: center;
    margin-top: 4rem;
    padding-top: 1.5rem;
    border-top: 1px solid rgba(255,255,255,0.04);
    font-size: 10px;
    color: #2D3F52;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.1em;
    animation: fadeIn 1s 0.5s ease both;
}
</style>
""", unsafe_allow_html=True)

# ── Physics ───────────────────────────────────────────────────
CONDUCTOR_DATA = {
    'AAC': {
        'r': 0.055, 'l': 1.35e-3, 'c': 9.20e-9,
        'full': 'All Aluminium Conductor',
        'use': 'Low voltage & distribution lines'
    },
    'AAAC': {
        'r': 0.040, 'l': 1.20e-3, 'c': 9.80e-9,
        'full': 'All Aluminium Alloy Conductor',
        'use': 'Coastal / corrosion-prone areas'
    },
    'ACAR': {
        'r': 0.045, 'l': 1.28e-3, 'c': 9.60e-9,
        'full': 'Aluminium Conductor Alloy Reinforced',
        'use': 'Medium & long span HV lines'
    },
    'ACSR': {
        'r': 0.050, 'l': 1.30e-3, 'c': 9.50e-9,
        'full': 'Aluminium Conductor Steel Reinforced',
        'use': 'General HV transmission lines'
    },
}
CONDUCTOR_MAP = {k: i for i, k in enumerate(CONDUCTOR_DATA)}
S_BASE, V_BASE = 100.0, 110.0
Z_BASE = (V_BASE ** 2) / S_BASE

PLOTLY_DARK = dict(
    font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#4A6378"),
    paper_bgcolor="#111827",
    plot_bgcolor="#0D1117",
    margin=dict(l=50, r=20, t=45, b=40),
    title_font=dict(family="Syne, sans-serif", size=14, color="#94A3B8"),
)

def calc_line_params(length_km, conductor='ACSR', freq=50):
    p = CONDUCTOR_DATA.get(conductor, CONDUCTOR_DATA['ACSR'])
    w = 2 * np.pi * freq
    R = p['r'] * length_km; L = p['l'] * length_km; C = p['c'] * length_km
    Z = complex(R, w * L); Y = complex(0, w * C)
    Zc = np.sqrt(Z / Y); gm = np.sqrt(Z * Y)
    if length_km < 80:
        A=D=complex(1,0); B=Z; Cab=complex(0,0)
        model='Short Line'; meq='A=D=1,  B=Z,  C=0'
    elif length_km < 250:
        A=D=1+Z*Y/2; B=Z; Cab=Y*(1+Z*Y/4)
        model='Medium Line (π)'; meq='A=D=1+ZY/2,  B=Z,  C=Y(1+ZY/4)'
    else:
        A=D=np.cosh(gm); B=Zc*np.sinh(gm); Cab=np.sinh(gm)/Zc
        model='Long Line'; meq='A=D=cosh(γl),  B=Zc·sinh(γl),  C=sinh(γl)/Zc'
    return dict(R=R,L=L,C=C,Z=Z,Y=Y,Zc=Zc,gm=gm,A=A,B=B,C_abcd=Cab,D=D,
                model=model,model_eq=meq,p_r=p['r'],p_l=p['l']*1e3,p_c=p['c']*1e9,w=w)

def calc_voltage_sag(Vs, Zs, Zf, Zload):
    V_pre = Vs * Zload / (Zs + Zload)
    Zpar  = (Zf * Zload) / (Zf + Zload)
    V_dur = Vs * Zpar  / (Zs + Zpar)
    return np.clip(abs(V_dur)/(abs(V_pre)+1e-9), 0.05, 1.0)

def sev(d):
    if d < 0.10: return "<span class='sev-mild'>Mild — depth &lt; 10%</span>"
    if d < 0.30: return "<span class='sev-mod'>Moderate — 10–30%</span>"
    return "<span class='sev-severe'>Severe — &gt; 30%</span>"

def fc(z):
    s = '+' if z.imag >= 0 else '−'
    return f"{z.real:.4f} {s} j{abs(z.imag):.4f}"

FEATURES = ['length_km','conductor_type','R_total_ohm','L_total_mH','C_total_nF',
            'load_mva','power_factor','fault_distance_pu','fault_impedance_pu']

@st.cache_resource
def train_gb():
    np.random.seed(42); rows = []
    for _ in range(2500):
        c=np.random.choice(list(CONDUCTOR_DATA.keys())); l=np.random.uniform(20,500)
        mva=np.random.uniform(5,90); pf=np.random.uniform(0.7,1.0)
        fd=np.random.uniform(0.05,1.0); fz=np.random.uniform(0.005,0.15)
        lp=calc_line_params(l,c)
        Zs=complex(0.005,0.05)+(lp['Z']/Z_BASE)*fd
        Zld=1.0/np.conj(complex(mva/S_BASE,(mva/S_BASE)*np.tan(np.arccos(pf))))
        rows.append({'length_km':l,'conductor_type':CONDUCTOR_MAP[c],'R_total_ohm':lp['R'],
                     'L_total_mH':lp['L']*1e3,'C_total_nF':lp['C']*1e9,'load_mva':mva,
                     'power_factor':pf,'fault_distance_pu':fd,'fault_impedance_pu':fz,
                     'voltage_sag_pu':calc_voltage_sag(1.0,Zs,complex(fz*0.1,fz),Zld)})
    df=pd.DataFrame(rows); X=df[FEATURES]; y=df['voltage_sag_pu']
    Xt,Xe,yt,ye=train_test_split(X,y,test_size=0.2,random_state=42)
    m=GradientBoostingRegressor(n_estimators=150,random_state=42); m.fit(Xt,yt)
    return m, r2_score(ye,m.predict(Xe))

# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">Electrical Engineering · Power Systems</div>
  <div class="hero-title">Transmission Line<br><span>Parameters</span> &amp; Voltage Sag</div>
  <div class="hero-sub">Analytical computation of distributed line parameters, ABCD matrices, and fault-induced voltage sag using physics-based modelling.</div>
  <div class="hero-pills">
    <span class="hero-pill">Short / Medium / Long Line Models</span>
    <span class="hero-pill">ABCD Parameters</span>
    <span class="hero-pill">Characteristic Impedance Zc</span>
    <span class="hero-pill">Propagation Constant γ</span>
    <span class="hero-pill">Voltage Sag Analysis</span>
    <span class="hero-pill">4 Conductor Types</span>
  </div>
</div>
""", unsafe_allow_html=True)

with st.spinner("Initialising…"):
    gb_model, gb_r2 = train_gb()

tab1, tab2, tab3 = st.tabs(["📐  Line Parameters", "⚡  Voltage Sag", "🔌  Conductor Reference"])

# ══════════════════════════════════════════════════════════════
# TAB 1 — LINE PARAMETERS
# ══════════════════════════════════════════════════════════════
with tab1:
    c_in, c_out = st.columns([1, 2.2], gap="large")

    with c_in:
        st.markdown('<div class="input-card"><span class="card-title">Line inputs</span>', unsafe_allow_html=True)
        length    = st.slider("Line length (km)", 20, 500, 150)
        conductor = st.selectbox("Conductor type", list(CONDUCTOR_DATA.keys()))
        freq      = st.selectbox("System frequency (Hz)", [50, 60])
        st.markdown("</div>", unsafe_allow_html=True)

    lp = calc_line_params(length, conductor, freq)

    with c_out:
        bc = {'Short Line':'badge-short','Medium Line (π)':'badge-medium','Long Line':'badge-long'}[lp['model']]
        st.markdown(f"""
        <span class="model-badge {bc}">
          {'●' if lp['model']=='Short Line' else ('◈' if lp['model']=='Medium Line (π)' else '◉')}
          &nbsp;{lp['model']}
        </span>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:10px;color:#2D3F52;margin-bottom:1rem;letter-spacing:0.05em;">{lp['model_eq']}</div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="param-grid">
          <div class="param-box">
            <div class="param-lbl">Total resistance R</div>
            <div class="param-val">{lp['R']:.4f}</div>
            <span class="param-unit">Ohms (Ω)</span>
            <div class="param-formula">{lp['p_r']} Ω/km × {length} km</div>
          </div>
          <div class="param-box blue">
            <div class="param-lbl">Total inductance L</div>
            <div class="param-val">{lp['L']*1e3:.3f}</div>
            <span class="param-unit">millihenries (mH)</span>
            <div class="param-formula">{lp['p_l']:.2f} mH/km × {length} km</div>
          </div>
          <div class="param-box green">
            <div class="param-lbl">Total capacitance C</div>
            <div class="param-val">{lp['C']*1e9:.2f}</div>
            <span class="param-unit">nanofarads (nF)</span>
            <div class="param-formula">{lp['p_c']:.2f} nF/km × {length} km</div>
          </div>
        </div>
        <div class="param-grid">
          <div class="param-box red">
            <div class="param-lbl">Series impedance Z</div>
            <div class="param-val" style="font-size:0.95rem;">{fc(lp['Z'])}</div>
            <span class="param-unit">Ω &nbsp;·&nbsp; R + jωL</span>
          </div>
          <div class="param-box blue">
            <div class="param-lbl">Shunt admittance Y</div>
            <div class="param-val" style="font-size:0.95rem;">{fc(lp['Y'])}</div>
            <span class="param-unit">S &nbsp;·&nbsp; jωC</span>
          </div>
          <div class="param-box purple">
            <div class="param-lbl">Characteristic impedance Zc</div>
            <div class="param-val" style="font-size:0.95rem;">{fc(lp['Zc'])}</div>
            <span class="param-unit">Ω &nbsp;·&nbsp; √(Z/Y)</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="sec-head">ABCD Parameters</div>', unsafe_allow_html=True)
    a1,a2,a3,a4 = st.columns(4, gap="medium")
    for col_a, name, val, desc, clr in [
        (a1,'A',lp['A'],'Voltage ratio','purple'),
        (a2,'B',lp['B'],'Transfer impedance (Ω)','blue'),
        (a3,'C',lp['C_abcd'],'Transfer admittance (S)','green'),
        (a4,'D',lp['D'],'Current ratio (= A)','purple'),
    ]:
        with col_a:
            st.markdown(f"""
            <div class="param-box {clr}">
              <div class="param-lbl">{name} &nbsp;·&nbsp; {desc}</div>
              <div class="param-val" style="font-size:0.88rem;">{fc(val)}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="matrix-wrap" style="margin-top:1rem;">
      <div style="font-family:'IBM Plex Mono',monospace;font-size:10px;color:#F59E0B;letter-spacing:0.15em;margin-bottom:0.8rem;">
        TRANSMISSION MATRIX &nbsp;·&nbsp; [Vs &nbsp;Is]ᵀ = [ABCD] · [Vr &nbsp;Ir]ᵀ
      </div>
      <div style="font-family:'IBM Plex Mono',monospace;color:#4A6378;font-size:14px;line-height:2.4;">
        ⎡ Vs ⎤ &nbsp;=&nbsp; ⎡ <span style="color:#F59E0B;">A</span> &nbsp;&nbsp;<span style="color:#60A5FA;">B</span> ⎤ &nbsp;⎡ Vr ⎤<br>
        ⎣ Is ⎦ &nbsp;&nbsp;&nbsp;&nbsp; ⎣ <span style="color:#34D399;">C</span> &nbsp;&nbsp;<span style="color:#F59E0B;">D</span> ⎦ &nbsp;⎣ Ir ⎦
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-head">R, L, C variation with line length</div>', unsafe_allow_html=True)
    lens = np.linspace(10, 500, 200)
    p = CONDUCTOR_DATA[conductor]
    fig_rlc = make_subplots(rows=1, cols=3, subplot_titles=['Resistance R (Ω)', 'Inductance L (mH)', 'Capacitance C (nF)'])
    for ci, (arr, color) in enumerate([(p['r']*lens,'#F59E0B'),(p['l']*lens*1e3,'#3B82F6'),(p['c']*lens*1e9,'#10B981')], 1):
        fig_rlc.add_trace(go.Scatter(x=lens, y=arr, mode='lines',
                                     line=dict(color=color, width=2.5),
                                     fill='tozeroy',
                                     fillcolor={'#F59E0B':'rgba(245,158,11,0.05)','#3B82F6':'rgba(59,130,246,0.05)','#10B981':'rgba(16,185,129,0.05)'}.get(color,'rgba(245,158,11,0.05)'),
                                     showlegend=False), row=1, col=ci)
        fig_rlc.add_vline(x=length, line_color='rgba(255,255,255,0.15)', line_dash='dot', line_width=1.5, row=1, col=ci)
    fig_rlc.update_layout(**PLOTLY_DARK, height=240, showlegend=False,
                          title=f'{conductor} ({CONDUCTOR_DATA[conductor]["full"]}) — parameter vs length')
    fig_rlc.update_xaxes(title_text='Length (km)', showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False)
    fig_rlc.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False)
    st.plotly_chart(fig_rlc, use_container_width=True)

    st.markdown('<div class="sec-head">Impedance magnitude vs frequency</div>', unsafe_allow_html=True)
    freqs = np.linspace(10, 200, 300)
    Z_mags = [abs(complex(lp['R'], 2*np.pi*f*lp['L'])) for f in freqs]
    fig_zf = go.Figure()
    fig_zf.add_trace(go.Scatter(x=freqs, y=Z_mags, mode='lines', name='|Z| (Ω)',
                                line=dict(color='#F59E0B', width=2.5),
                                fill='tozeroy', fillcolor='rgba(245,158,11,0.05)'))
    fig_zf.add_vline(x=freq, line_color='rgba(239,68,68,0.5)', line_dash='dash', line_width=1.5,
                     annotation_text=f'{freq} Hz', annotation_font_color='#EF4444', annotation_font_size=11)
    fig_zf.update_layout(**PLOTLY_DARK, height=220, title='Series impedance |Z| vs frequency',
                         xaxis_title='Frequency (Hz)', yaxis_title='|Z| (Ω)', showlegend=False)
    fig_zf.update_xaxes(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False)
    fig_zf.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False)
    st.plotly_chart(fig_zf, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — VOLTAGE SAG
# ══════════════════════════════════════════════════════════════
with tab2:
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown('<div class="input-card"><span class="card-title">Line</span>', unsafe_allow_html=True)
        sl = st.slider("Line length (km)", 20, 500, 150, key="sl")
        sc = st.selectbox("Conductor", list(CONDUCTOR_DATA.keys()), key="sc")
        st.markdown("</div>", unsafe_allow_html=True)
    with s2:
        st.markdown('<div class="input-card"><span class="card-title">Load</span>', unsafe_allow_html=True)
        sm = st.slider("Load (MVA)", 5, 90, 30, key="sm")
        sp = st.slider("Power factor", 0.70, 1.00, 0.85, 0.01, key="sp")
        st.markdown("</div>", unsafe_allow_html=True)
    with s3:
        st.markdown('<div class="input-card"><span class="card-title">Fault</span>', unsafe_allow_html=True)
        sfd = st.slider("Fault distance (pu)", 0.05, 1.00, 0.40, 0.05, key="sfd")
        sfz = st.slider("Fault impedance (pu)", 0.005, 0.15, 0.08, 0.005, key="sfz")
        st.markdown("<br>", unsafe_allow_html=True)
        go_btn = st.button("Calculate Voltage Sag", key="go")
        st.markdown("</div>", unsafe_allow_html=True)

    if go_btn:
        lps = calc_line_params(sl, sc)
        Zs  = complex(0.005, 0.05) + (lps['Z']/Z_BASE)*sfd
        Ppu = sm/S_BASE; Qpu = Ppu*np.tan(np.arccos(sp))
        Zld = 1.0/np.conj(complex(Ppu, Qpu))
        Zf  = complex(sfz*0.1, sfz)
        V_sag = calc_voltage_sag(1.0, Zs, Zf, Zld)
        depth = 1 - V_sag
        V_pre_mag = abs(1.0 * Zld / (Zs + Zld))
        row = pd.DataFrame([{'length_km':sl,'conductor_type':CONDUCTOR_MAP[sc],
                              'R_total_ohm':lps['R'],'L_total_mH':lps['L']*1e3,'C_total_nF':lps['C']*1e9,
                              'load_mva':sm,'power_factor':sp,'fault_distance_pu':sfd,'fault_impedance_pu':sfz}])
        V_ml = float(gb_model.predict(row[FEATURES])[0])

        r1, r2, r3 = st.columns(3, gap="medium")
        with r1:
            st.markdown(f"""<div class="sag-result">
              <div style="font-family:'IBM Plex Mono',monospace;font-size:9px;color:#2D3F52;letter-spacing:0.18em;text-transform:uppercase;margin-bottom:8px;">Voltage sag · analytical</div>
              <div class="sag-big">{V_sag:.4f}</div><div class="sag-pu">per unit</div>
              <div style="margin-top:10px;font-family:'IBM Plex Mono',monospace;font-size:12px;color:#2D3F52;">depth &nbsp;{depth*100:.2f}%</div>
              {sev(depth)}</div>""", unsafe_allow_html=True)
        with r2:
            st.markdown(f"""<div class="sag-result" style="border-color:rgba(16,185,129,0.15);">
              <div style="font-family:'IBM Plex Mono',monospace;font-size:9px;color:#2D3F52;letter-spacing:0.18em;text-transform:uppercase;margin-bottom:8px;">Pre-fault voltage</div>
              <div class="sag-big" style="font-size:2.6rem;">{V_pre_mag:.4f}</div><div class="sag-pu">per unit</div>
              <div style="margin-top:10px;font-family:'IBM Plex Mono',monospace;font-size:11px;color:#2D3F52;">Zs &nbsp;{fc(Zs)} Ω</div>
            </div>""", unsafe_allow_html=True)
        with r3:
            st.markdown(f"""<div class="sag-result" style="border-color:rgba(139,92,246,0.15);">
              <div style="font-family:'IBM Plex Mono',monospace;font-size:9px;color:#2D3F52;letter-spacing:0.18em;text-transform:uppercase;margin-bottom:8px;">ML-assisted check</div>
              <div class="sag-big" style="font-size:2.6rem;">{V_ml:.4f}</div><div class="sag-pu">per unit</div>
              <div style="margin-top:10px;font-family:'IBM Plex Mono',monospace;font-size:11px;color:#2D3F52;">R² &nbsp;{gb_r2:.4f}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec-head">Voltage sag gauge</div>', unsafe_allow_html=True)
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(V_sag, 4),
            delta={'reference':1.0,'valueformat':'.3f','suffix':' pu drop',
                   'font':{'family':'IBM Plex Mono','size':13}},
            number={'font':{'family':'Syne','color':'#E2E8F0','size':46},'suffix':' pu'},
            title={'text':'Receiving end voltage during fault',
                   'font':{'family':'IBM Plex Sans','size':12,'color':'#4A6378'}},
            gauge={
                'axis':{'range':[0,1],'tickfont':{'size':10,'color':'#4A6378'},
                        'tickcolor':'#4A6378'},
                'bar':{'color':'#F59E0B','thickness':0.18},
                'bgcolor':'#0D1117','borderwidth':0,
                'steps':[
                    {'range':[0.0,0.7],'color':'rgba(239,68,68,0.12)'},
                    {'range':[0.7,0.9],'color':'rgba(245,158,11,0.08)'},
                    {'range':[0.9,1.0],'color':'rgba(16,185,129,0.08)'},
                ],
                'threshold':{'line':{'color':'rgba(245,158,11,0.6)','width':2},
                             'thickness':0.75,'value':0.9}
            }
        ))
        fig_g.update_layout(**{**PLOTLY_DARK, 'margin': dict(l=30,r=30,t=40,b=10)}, height=260)
        st.plotly_chart(fig_g, use_container_width=True)

        st.markdown('<div class="sec-head">Sag profile vs line length</div>', unsafe_allow_html=True)
        lens_arr = np.linspace(10, 500, 150)
        fig_p = go.Figure()
        for pf_v, col in [(0.75,'#EF4444'),(0.85,'#F59E0B'),(0.95,'#10B981'),(1.0,'#3B82F6')]:
            sags = []
            for l in lens_arr:
                lp2=calc_line_params(l,sc)
                Zs2=(lp2['Z']/Z_BASE)*0.5+complex(0.005,0.05)
                Zld2=1.0/np.conj(complex(sm/S_BASE,(sm/S_BASE)*np.tan(np.arccos(pf_v))))
                sags.append(calc_voltage_sag(1.0,Zs2,Zf,Zld2))
            fig_p.add_trace(go.Scatter(x=lens_arr,y=sags,mode='lines',name=f'PF = {pf_v}',
                                       line=dict(color=col,width=2)))
        fig_p.add_vline(x=sl, line_color='rgba(255,255,255,0.2)', line_dash='dash', line_width=1.5,
                        annotation_text=f'{sl} km', annotation_font_color='rgba(255,255,255,0.4)')
        fig_p.add_hline(y=0.9, line_color='rgba(245,158,11,0.3)', line_dash='dot', line_width=1,
                        annotation_text='0.90 pu', annotation_font_color='rgba(245,158,11,0.5)')
        fig_p.update_layout(**PLOTLY_DARK, height=300,
                            xaxis_title='Line length (km)', yaxis_title='Voltage sag (pu)',
                            yaxis_range=[0.05,1.05],
                            legend=dict(orientation='h',yanchor='bottom',y=1.02,xanchor='right',x=1,
                                        bgcolor='rgba(0,0,0,0)',font=dict(size=11)))
        fig_p.update_xaxes(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False)
        fig_p.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False)
        st.plotly_chart(fig_p, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 3 — CONDUCTOR REFERENCE
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="sec-head">Conductor properties</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background:#111827;border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:0.5rem 0;margin-bottom:1.5rem;overflow:hidden;">
    <table class="cond-table">
      <thead><tr><th>Code</th><th>Full name</th><th>r (Ω/km)</th><th>l (mH/km)</th><th>c (nF/km)</th><th>Typical application</th></tr></thead>
      <tbody>
        <tr><td class="name-col">AAC</td><td class="note-col">All Aluminium Conductor</td><td>0.0550</td><td>1.350</td><td>9.20</td><td class="note-col">Low voltage &amp; distribution lines</td></tr>
        <tr><td class="name-col">AAAC</td><td class="note-col">All Aluminium Alloy Conductor</td><td>0.0400</td><td>1.200</td><td>9.80</td><td class="note-col">Coastal / corrosion-prone areas</td></tr>
        <tr><td class="name-col">ACAR</td><td class="note-col">Aluminium Conductor Alloy Reinforced</td><td>0.0450</td><td>1.280</td><td>9.60</td><td class="note-col">Medium &amp; long span HV lines</td></tr>
        <tr><td class="name-col">ACSR</td><td class="note-col">Aluminium Conductor Steel Reinforced</td><td>0.0500</td><td>1.300</td><td>9.50</td><td class="note-col">General HV transmission lines</td></tr>
      </tbody>
    </table>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-head">Per-unit-length parameter comparison</div>', unsafe_allow_html=True)
    cnames = list(CONDUCTOR_DATA.keys())
    cols4 = ['#F59E0B','#3B82F6','#10B981','#8B5CF6']
    fig_c = make_subplots(rows=1, cols=3, subplot_titles=['Resistance r (Ω/km)', 'Inductance l (mH/km)', 'Capacitance c (nF/km)'])
    for ci, key in enumerate(['r','l','c'], 1):
        vals = [CONDUCTOR_DATA[cn][key] * (1e3 if key=='l' else (1e9 if key=='c' else 1)) for cn in cnames]
        fig_c.add_trace(go.Bar(x=cnames, y=vals, marker_color=cols4, marker_line_width=0,
                               showlegend=False, text=[f'{v:.3f}' for v in vals],
                               textposition='outside', textfont=dict(family='IBM Plex Mono', size=10, color='#4A6378')),
                        row=1, col=ci)
    fig_c.update_layout(**PLOTLY_DARK, height=280, showlegend=False)
    fig_c.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False)
    fig_c.update_xaxes(showgrid=False)
    st.plotly_chart(fig_c, use_container_width=True)

    st.markdown('<div class="sec-head">Line classification</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:1.5rem;">
      <div class="param-box green">
        <div class="param-lbl">Short line</div>
        <div class="param-val">Length &lt; 80 km</div>
        <span class="param-unit">Capacitance neglected. Lumped R &amp; L only.</span>
        <div class="param-formula" style="margin-top:8px;">A = D = 1<br>B = Z<br>C = 0</div>
      </div>
      <div class="param-box" style="border-top-color:#F59E0B;">
        <div class="param-lbl">Medium line (nominal-π)</div>
        <div class="param-val">80 – 250 km</div>
        <span class="param-unit">Shunt capacitance split at both ends.</span>
        <div class="param-formula" style="margin-top:8px;">A = D = 1 + ZY/2<br>B = Z<br>C = Y(1 + ZY/4)</div>
      </div>
      <div class="param-box red">
        <div class="param-lbl">Long line (distributed)</div>
        <div class="param-val">Length &gt; 250 km</div>
        <span class="param-unit">Distributed params. Wave propagation effects.</span>
        <div class="param-formula" style="margin-top:8px;">A = D = cosh(γl)<br>B = Zc · sinh(γl)<br>C = sinh(γl) / Zc</div>
      </div>
    </div>""", unsafe_allow_html=True)

st.markdown('<div class="footer">Transmission Line Parameters &amp; Voltage Sag Calculator &nbsp;·&nbsp; Electrical Engineering</div>', unsafe_allow_html=True)
