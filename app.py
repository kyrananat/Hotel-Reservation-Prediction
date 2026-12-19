"""
LUMOS Hotel — Prediksi Pembatalan Reservasi
Aplikasi Streamlit berdasarkan notebook FP_DAMIN_A_lengkap.ipynb
(Komparasi Naive Bayes dan Random Forest + SMOTE-NC untuk Revenue Management).

Jalankan:  streamlit run app.py
"""
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import chi2_contingency
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="LUMOS Hotel | Prediksi Pembatalan",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

DRIVE_URL = "https://drive.google.com/uc?id=11iIlkzbY2g3tto3xCFebuLlsNygTLOUf"
RANDOM_STATE = 42

# Palet "LUMOS - Deep & Bold" (sama dengan notebook)
BURGUNDY, RED, ORANGE, GOLD = "#74182D", "#B51F2B", "#D45A1C", "#D5AD27"
CHARCOAL, GRAY, GREEN, BLUE = "#383838", "#858585", "#007D65", "#2869A8"
CREAM, CREAM_DARK = "#F5F1E9", "#E8DFCE"
PALETTE = [BURGUNDY, GOLD, GREEN, ORANGE, BLUE, RED, CHARCOAL, GRAY]
STATUS_COLOR = {"Canceled": BURGUNDY, "Not_Canceled": GREEN}
RISK_COLOR = {"Low": GREEN, "Medium": GOLD, "High": BURGUNDY}

CAT_COLS = ["type_of_meal_plan", "room_type_reserved", "market_segment_type"]
# 11 fitur hasil Sequential Feature Selection pada notebook
FITUR = [
    "no_of_weekend_nights", "no_of_week_nights", "required_car_parking_space",
    "room_type_reserved", "lead_time", "arrival_year", "arrival_month",
    "arrival_date", "market_segment_type", "avg_price_per_room",
    "no_of_special_requests",
]
REQUIRED_COLS = [
    "Booking_ID", "no_of_adults", "no_of_children", "no_of_weekend_nights",
    "no_of_week_nights", "type_of_meal_plan", "required_car_parking_space",
    "room_type_reserved", "lead_time", "arrival_year", "arrival_month",
    "arrival_date", "market_segment_type", "repeated_guest",
    "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled",
    "avg_price_per_room", "no_of_special_requests", "booking_status",
]
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

# Hasil evaluasi dari notebook (cross-validation pada data training)
NOTEBOOK_RESULTS = pd.DataFrame(
    [
        ["NB", "K-Fold", 0.41, 0.96, 0.14, 0.35, 0.52, 0.80, 0.66],
        ["NB", "Repeated Holdout", 0.42, 0.96, 0.16, 0.36, 0.52, 0.80, 0.66],
        ["NB+SMOTE", "K-Fold", 0.41, 0.96, 0.15, 0.35, 0.52, 0.79, 0.67],
        ["NB+SMOTE", "Repeated Holdout", 0.42, 0.95, 0.16, 0.36, 0.52, 0.80, 0.67],
        ["RF", "K-Fold", 0.90, 0.80, 0.94, 0.87, 0.84, 0.95, 0.93],
        ["RF", "Repeated Holdout", 0.90, 0.81, 0.95, 0.88, 0.84, 0.95, 0.93],
        ["RF+SMOTE", "K-Fold", 0.90, 0.83, 0.93, 0.85, 0.84, 0.95, 0.93],
        ["RF+SMOTE", "Repeated Holdout", 0.90, 0.83, 0.93, 0.85, 0.84, 0.95, 0.93],
    ],
    columns=["Model", "Metode", "Accuracy", "Sensitivity", "Specificity",
             "Precision", "F1", "AUC", "PR-AUC"],
)

# ----------------------------------------------------------------------------
# Tema: font, warna, animasi (CSS)
# ----------------------------------------------------------------------------
FONT_HEAD = "'Playfair Display', Georgia, serif"
FONT_BODY = "'DM Sans', 'Segoe UI', sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {{ font-family: {FONT_BODY}; color: {CHARCOAL}; }}
.stApp {{ background: {CREAM}; }}
h1, h2, h3, h4 {{ font-family: {FONT_HEAD} !important; color: {BURGUNDY}; letter-spacing: .2px; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ background: transparent; }}
footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}

/* ---------- animasi ---------- */
@keyframes fadeUp   {{ from {{opacity:0; transform:translateY(22px);}} to {{opacity:1; transform:none;}} }}
@keyframes fadeIn   {{ from {{opacity:0;}} to {{opacity:1;}} }}
@keyframes slideRight {{ from {{opacity:0; transform:translateX(-26px);}} to {{opacity:1; transform:none;}} }}
@keyframes shimmer  {{ 0% {{background-position:-200% 0;}} 100% {{background-position:200% 0;}} }}
@keyframes floaty   {{ 0%,100% {{transform:translateY(0) rotate(-4deg);}} 50% {{transform:translateY(-10px) rotate(4deg);}} }}
@keyframes twinkle  {{ 0%,100% {{opacity:1; transform:scale(1);}} 50% {{opacity:.45; transform:scale(.82);}} }}
@keyframes pulseRing{{ 0% {{box-shadow:0 0 0 0 rgba(213,173,39,.55);}} 100% {{box-shadow:0 0 0 18px rgba(213,173,39,0);}} }}
@keyframes drawLine {{ from {{width:0;}} to {{width:120px;}} }}

div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"],
div[data-testid="stForm"], div[data-testid="stExpander"], .lumos-card, .lumos-note {{
    animation: fadeUp .7s cubic-bezier(.2,.7,.2,1) both;
}}
div[data-testid="stPlotlyChart"] {{
    background:#fff; border:1px solid {CREAM_DARK}; border-radius:16px;
    padding:8px 10px; box-shadow:0 4px 18px rgba(116,24,45,.06);
    transition: transform .3s ease, box-shadow .3s ease;
}}
div[data-testid="stPlotlyChart"]:hover {{ transform:translateY(-3px); box-shadow:0 12px 28px rgba(116,24,45,.14); }}

/* ---------- hero ---------- */
.hero {{
    position:relative; overflow:hidden; border-radius:22px; padding:2.2rem 2.4rem;
    background: linear-gradient(120deg, #4d0f1e 0%, {BURGUNDY} 45%, #9a2a3f 100%);
    color:#fff; margin-bottom:1.3rem; animation: fadeIn .9s ease both;
    box-shadow:0 14px 40px rgba(116,24,45,.35);
}}
.hero::before {{
    content:""; position:absolute; inset:0; opacity:.14;
    background-image: repeating-linear-gradient(45deg, #fff 0 1px, transparent 1px 22px),
                      repeating-linear-gradient(-45deg, #fff 0 1px, transparent 1px 22px);
}}
.hero::after {{
    content:""; position:absolute; top:0; left:0; right:0; height:5px;
    background: linear-gradient(90deg, transparent, {GOLD}, #fff3c4, {GOLD}, transparent);
    background-size:200% 100%; animation: shimmer 3.2s linear infinite;
}}
.hero .stars {{ color:{GOLD}; font-size:1.05rem; letter-spacing:6px; animation: slideRight .8s .1s both; }}
.hero .stars span {{ display:inline-block; animation: twinkle 2.4s infinite; }}
.hero .stars span:nth-child(2) {{ animation-delay:.25s; }} .hero .stars span:nth-child(3) {{ animation-delay:.5s; }}
.hero .stars span:nth-child(4) {{ animation-delay:.75s; }} .hero .stars span:nth-child(5) {{ animation-delay:1s; }}
.hero h1 {{ color:#fff !important; font-size:2.35rem; margin:.35rem 0 .2rem; animation: slideRight .8s .2s both; }}
.hero p  {{ color:#f3e6cf; max-width:760px; margin:.3rem 0 0; font-size:1.02rem; animation: slideRight .8s .35s both; }}
.hero .rule {{ height:3px; background:{GOLD}; border-radius:3px; margin-top:.9rem; animation: drawLine 1.2s .5s both; }}
.hero .bell {{ position:absolute; right:2.4rem; top:50%; margin-top:-48px; font-size:5.4rem;
               animation: floaty 5s ease-in-out infinite; filter: drop-shadow(0 10px 16px rgba(0,0,0,.35)); }}

/* ---------- kartu & catatan ---------- */
.lumos-card {{ background:#fff; border:1px solid {CREAM_DARK}; border-left:5px solid {GOLD};
    border-radius:14px; padding:1rem 1.2rem; box-shadow:0 4px 16px rgba(116,24,45,.06);
    transition: transform .3s, box-shadow .3s; }}
.lumos-card:hover {{ transform: translateY(-4px); box-shadow:0 12px 26px rgba(116,24,45,.15); }}
.lumos-card h4 {{ margin:0 0 .25rem; font-size:1.05rem; }}
.lumos-card p {{ margin:0; font-size:.92rem; color:#5b5149; }}
.lumos-note {{ background:#fff8e1; border:1px dashed {GOLD}; border-radius:12px; padding:.8rem 1rem;
    font-size:.9rem; color:#6a5a1c; }}
.section-title {{ display:flex; align-items:center; gap:.6rem; margin:1.4rem 0 .6rem; animation: slideRight .7s both; }}
.section-title .dot {{ width:12px; height:12px; background:{GOLD}; border-radius:50%; animation: pulseRing 2s infinite; }}
.section-title h3 {{ margin:0; font-size:1.45rem; }}
.badge {{ display:inline-block; padding:.28rem .8rem; border-radius:999px; color:#fff; font-weight:700;
    font-size:.85rem; letter-spacing:.5px; animation: fadeIn .8s both; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #3d0c19 0%, {BURGUNDY} 60%, #5d1224 100%);
    border-right:3px solid {GOLD};
}}
section[data-testid="stSidebar"] * {{ color:#f6ead6; }}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ color:{GOLD} !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    background: rgba(255,255,255,.06); border:1px solid rgba(213,173,39,.25); border-radius:12px;
    padding:.55rem .8rem; margin-bottom:.4rem; width:100%; transition: all .25s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background: rgba(213,173,39,.22); transform: translateX(6px); border-color:{GOLD};
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(90deg, {GOLD}, #e8c85a); border-color:{GOLD};
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {{ color:#3d0c19 !important; font-weight:700; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
    background: rgba(255,255,255,.08); border:1.5px dashed {GOLD}; border-radius:14px; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{
    background: {GOLD}; border:none; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * {{ color:#3d0c19 !important; font-weight:700; }}
section[data-testid="stSidebar"] code {{ background: rgba(255,255,255,.15); color:{GOLD}; }}
.section-title h3 {{ color:{BURGUNDY} !important; }}
.brand {{ text-align:center; padding:.6rem 0 1rem; animation: fadeIn 1s both; }}
.brand .logo {{ font-size:2.6rem; display:inline-block; animation: floaty 5s ease-in-out infinite; }}
.brand .name {{ font-family:{FONT_HEAD}; font-size:1.6rem; font-weight:800; color:{GOLD}; letter-spacing:5px; }}
.brand .sub {{ font-size:.72rem; letter-spacing:3px; text-transform:uppercase; opacity:.8; }}

/* ---------- tombol, tab, input ---------- */
.stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {{
    background: linear-gradient(90deg, {BURGUNDY}, {RED}); color:#fff; border:none; border-radius:12px;
    font-weight:700; padding:.6rem 1.4rem; transition: all .25s ease; box-shadow:0 6px 16px rgba(116,24,45,.3);
}}
.stButton > button:hover, .stDownloadButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
    transform: translateY(-2px) scale(1.02); box-shadow:0 12px 24px rgba(116,24,45,.4); color:#fff; border:none;
}}
button[data-baseweb="tab"] {{ font-weight:600; transition: color .2s; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color:{BURGUNDY}; }}
div[data-baseweb="tab-highlight"] {{ background-color:{GOLD} !important; height:3px; }}
div[data-testid="stForm"] {{ background:#fff; border:1px solid {CREAM_DARK}; border-radius:16px; padding:1.2rem; }}
div[data-testid="stMetric"] {{ background:#fff; border:1px solid {CREAM_DARK}; border-radius:14px; padding:.8rem 1rem;
    border-top:4px solid {GOLD}; animation: fadeUp .7s both; transition: transform .25s; }}
div[data-testid="stMetric"]:hover {{ transform: translateY(-3px); }}
div[data-testid="stMetricValue"] {{ font-family:{FONT_HEAD}; color:{BURGUNDY}; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Helper tampilan
# ----------------------------------------------------------------------------
def hero(title: str, subtitle: str, icon: str = "🛎️") -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="stars"><span>★</span><span>★</span><span>★</span><span>★</span><span>★</span></div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="rule"></div>
            <div class="bell">{icon}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(
        f'<div class="section-title"><div class="dot"></div><h3>{title}</h3></div>',
        unsafe_allow_html=True,
    )


def info_card(title: str, body: str) -> str:
    return f'<div class="lumos-card"><h4>{title}</h4><p>{body}</p></div>'



def render_html(html: str, height: int) -> None:
    """Tampilkan HTML+JS interaktif. Memakai st.iframe (Streamlit baru), fallback ke components.html."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # Streamlit versi lama
        import streamlit.components.v1 as components
        components.html(html, height=height)


def kpi_row(items: list[dict], height: int = 138) -> None:
    """Kartu KPI dengan animasi count-up (HTML + JS di iframe)."""
    payload = json.dumps(items)
    html = f"""
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;700&family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
    <style>
      body {{ margin:0; font-family:'DM Sans',sans-serif; background:transparent; }}
      .row {{ display:grid; grid-template-columns:repeat({len(items)},1fr); gap:14px; }}
      .k {{ position:relative; overflow:hidden; background:#fff; border:1px solid {CREAM_DARK}; border-radius:16px;
            padding:16px 18px; box-shadow:0 4px 16px rgba(116,24,45,.08); opacity:0; transform:translateY(24px);
            animation:up .7s cubic-bezier(.2,.7,.2,1) forwards; transition:transform .3s, box-shadow .3s; }}
      .k:hover {{ transform:translateY(-5px); box-shadow:0 14px 28px rgba(116,24,45,.18); }}
      .k::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:6px; background:var(--c); }}
      .k::after {{ content:""; position:absolute; right:-30px; top:-30px; width:90px; height:90px; border-radius:50%;
                   background:var(--c); opacity:.10; }}
      .ic {{ position:absolute; right:14px; bottom:8px; font-size:30px; opacity:.85; }}
      .l {{ font-size:12px; letter-spacing:1.4px; text-transform:uppercase; color:#7b6f63; font-weight:700; }}
      .v {{ font-family:'Playfair Display',serif; font-size:32px; font-weight:700; color:var(--c); margin-top:6px; }}
      .s {{ font-size:12px; color:#8a7f73; margin-top:2px; }}
      @keyframes up {{ to {{ opacity:1; transform:none; }} }}
    </style>
    <div class="row" id="row"></div>
    <script>
      const items = {payload};
      const row = document.getElementById('row');
      const fmt = (v, d) => v.toLocaleString('id-ID', {{minimumFractionDigits:d, maximumFractionDigits:d}});
      items.forEach((it, i) => {{
        const el = document.createElement('div');
        el.className = 'k'; el.style.animationDelay = (i*0.12)+'s'; el.style.setProperty('--c', it.color);
        el.innerHTML = `<div class="l">${{it.label}}</div><div class="v">0</div><div class="s">${{it.sub||''}}</div><div class="ic">${{it.icon||''}}</div>`;
        row.appendChild(el);
        const out = el.querySelector('.v'); const dur = 1500; const t0 = performance.now() + i*120;
        const tick = (t) => {{
          const p = Math.min(Math.max((t - t0)/dur, 0), 1); const e = 1 - Math.pow(1-p, 3);
          out.textContent = (it.prefix||'') + fmt(it.value*e, it.decimals||0) + (it.suffix||'');
          if (p < 1) requestAnimationFrame(tick);
        }};
        requestAnimationFrame(tick);
      }});
    </script>"""
    render_html(html, height)


def gauge_html(prob: float, level: str, color: str) -> None:
    """Gauge setengah lingkaran dengan animasi jarum + count-up."""
    html = f"""
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@600&family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
    <style>
      body {{ margin:0; font-family:'DM Sans',sans-serif; text-align:center; }}
      .box {{ background:#fff; border:1px solid {CREAM_DARK}; border-radius:18px; padding:10px 10px 14px;
              box-shadow:0 6px 22px rgba(116,24,45,.1); animation:in .8s both; }}
      @keyframes in {{ from {{opacity:0; transform:scale(.9);}} to {{opacity:1; transform:none;}} }}
      .pct {{ font-family:'Playfair Display',serif; font-size:44px; color:{color}; margin-top:-34px; }}
      .lv  {{ font-weight:700; letter-spacing:2px; color:{color}; font-size:13px; text-transform:uppercase; }}
    </style>
    <div class="box">
      <svg viewBox="0 0 200 115" width="100%">
        <defs><linearGradient id="g" x1="0" x2="1">
          <stop offset="0" stop-color="{GREEN}"/><stop offset=".5" stop-color="{GOLD}"/><stop offset="1" stop-color="{BURGUNDY}"/>
        </linearGradient></defs>
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#eee5d3" stroke-width="16" stroke-linecap="round"/>
        <path id="arc" d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#g)" stroke-width="16"
              stroke-linecap="round" stroke-dasharray="251.3" stroke-dashoffset="251.3"/>
        <g id="needle" transform="rotate(-90 100 100)">
          <polygon points="97,100 103,100 100,34" fill="#383838"/><circle cx="100" cy="100" r="7" fill="{GOLD}" stroke="#383838" stroke-width="2"/>
        </g>
      </svg>
      <div class="pct" id="pct">0%</div><div class="lv">Risiko {level}</div>
    </div>
    <script>
      const target = {prob:.6f}; const arc = document.getElementById('arc');
      const needle = document.getElementById('needle'); const pct = document.getElementById('pct');
      const t0 = performance.now(); const dur = 1600;
      const tick = (t) => {{
        const p = Math.min((t-t0)/dur,1); const e = 1-Math.pow(1-p,4); const v = target*e;
        arc.style.strokeDashoffset = 251.3*(1-v);
        needle.setAttribute('transform', 'rotate(' + (-90 + 180*v) + ' 100 100)');
        pct.textContent = (v*100).toFixed(1) + '%';
        if (p<1) requestAnimationFrame(tick);
      }}; requestAnimationFrame(tick);
    </script>"""
    render_html(html, 275)


def style_fig(fig: go.Figure, title: str | None = None, height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family=FONT_HEAD, size=18, color=BURGUNDY)) if title else None,
        font=dict(family=FONT_BODY, color=CHARCOAL, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE, height=height, margin=dict(l=20, r=20, t=60 if title else 20, b=70),
        legend=dict(orientation="h", x=0, y=-0.14, yanchor="top"),
        hoverlabel=dict(font_family=FONT_BODY, bgcolor="#fff"),
        transition=dict(duration=600, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor="#EFE8DA", zerolinecolor="#E0D6C2", linecolor="#D6CCB8")
    fig.update_yaxes(gridcolor="#EFE8DA", zerolinecolor="#E0D6C2", linecolor="#D6CCB8")
    return fig


def with_play(fig: go.Figure, kind: str = "bar", horizontal: bool = False, steps: int = 18) -> go.Figure:
    """Tambahkan animasi 'tumbuh' + tombol putar pada grafik batang/garis."""
    traces = [t for t in fig.data]
    if not traces:
        return fig
    if kind == "bar":
        key = "x" if horizontal else "y"
        arrs = [np.asarray(getattr(t, key), dtype=float) for t in traces]
        if fig.layout.barmode == "stack":
            top = np.nansum(np.vstack(arrs), axis=0).max()
        else:
            top = max(np.nanmax(a) for a in arrs)
        rng = [0, float(top) * 1.18]
        (fig.update_xaxes if horizontal else fig.update_yaxes)(range=rng)
        frames = []
        for k in range(steps + 1):
            f = k / steps
            frames.append(go.Frame(
                name=str(k),
                data=[go.Bar(**{key: a * f}) for a in arrs],
                traces=list(range(len(traces))),
            ))
    else:  # line / scatter: gambar bertahap dari kiri ke kanan
        xs = [np.asarray(t.x) for t in traces]
        ys = [np.asarray(t.y, dtype=float) for t in traces]
        ymax = max(np.nanmax(y) for y in ys)
        ymin = min(np.nanmin(y) for y in ys)
        pad = (ymax - ymin) * 0.12 or 1
        fig.update_yaxes(range=[min(0, ymin - pad) if ymin >= 0 else ymin - pad, ymax + pad])
        xall = pd.Series(np.concatenate([np.asarray(x) for x in xs]))
        if np.issubdtype(xall.dtype, np.datetime64):
            fig.update_xaxes(range=[xall.min().isoformat(), xall.max().isoformat()])
        else:
            fig.update_xaxes(range=[xall.min() - 0.5, xall.max() + 0.5])
        frames = []
        for k in range(1, steps + 1):
            frames.append(go.Frame(
                name=str(k),
                data=[go.Scatter(x=x[: max(2, int(len(x) * k / steps))], y=y[: max(2, int(len(y) * k / steps))])
                      for x, y in zip(xs, ys)],
                traces=list(range(len(traces))),
            ))
    fig.frames = frames
    fig.update_layout(updatemenus=[dict(
        type="buttons", showactive=False, direction="left", x=1, xanchor="right", y=-0.13, yanchor="top",
        pad=dict(r=4, t=0), bgcolor=GOLD, bordercolor=BURGUNDY, font=dict(color="#3d0c19", family=FONT_BODY),
        buttons=[dict(label="▶ Putar animasi", method="animate",
                      args=[None, dict(frame=dict(duration=45, redraw=True), fromcurrent=False,
                                       transition=dict(duration=30, easing="cubic-out"))])],
    )])
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


def rupiah_like(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _validate(df: pd.DataFrame) -> list[str]:
    return [c for c in REQUIRED_COLS if c not in df.columns]


@st.cache_data(show_spinner="Memuat data reservasi…")
def load_default() -> pd.DataFrame | None:
    """Cari CSV lokal di folder data/, jika tidak ada ambil dari Google Drive (seperti notebook)."""
    for p in sorted(Path("data").glob("*.csv")):
        try:
            d = pd.read_csv(p)
            if not _validate(d):
                return d
        except Exception:
            continue
    try:
        return pd.read_csv(DRIVE_URL)
    except Exception:
        return None


@st.cache_data(show_spinner="Membaca file…")
def read_upload(content: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(content))


@st.cache_data(show_spinner=False)
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["cancel_flag"] = d["booking_status"].map({"Not_Canceled": 0, "Canceled": 1})
    d["total_nights"] = d["no_of_weekend_nights"] + d["no_of_week_nights"]
    d["estimated_booking_value"] = d["avg_price_per_room"] * d["total_nights"]
    d["arrival_month_date"] = pd.to_datetime(
        d["arrival_year"].astype(str) + "-" + d["arrival_month"].astype(str) + "-01", errors="coerce"
    )
    d["lead_time_group"] = pd.cut(
        d["lead_time"], bins=[-1, 30, 90, 180, 365, np.inf],
        labels=["0–30", "31–90", "91–180", "181–365", ">365"],
    )
    return d


# ----------------------------------------------------------------------------
# Model (replikasi pipeline notebook: Scaler + OrdinalEncoder → SMOTENC → OHE → RF)
# ----------------------------------------------------------------------------
def build_pipeline(model, smote: bool = True) -> ImbPipeline:
    num = [c for c in FITUR if c not in CAT_COLS]
    cat = [c for c in FITUR if c in CAT_COLS]
    idx = list(range(len(num), len(FITUR)))
    steps = [("prep", make_column_transformer(
        (StandardScaler(), num),
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
        sparse_threshold=0))]
    if smote:
        steps.append(("smote", SMOTENC(categorical_features=idx, random_state=RANDOM_STATE) if idx
                      else SMOTE(random_state=RANDOM_STATE)))
    steps.append(("ohe", make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), idx), remainder="passthrough", sparse_threshold=0)))
    steps.append(("model", model))
    return ImbPipeline(steps)


@st.cache_resource(show_spinner=False)
def train_final_model(_d: pd.DataFrame, data_key: str):
    """Latih RF + SMOTE-NC (model terpilih di notebook) dan hitung metrik data testing."""
    X, y = _d[FITUR], _d["cancel_flag"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    model = build_pipeline(rf, smote=True).fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_te, prob)
    metrics = {
        "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
        "AUC": roc_auc_score(y_te, prob), "PR-AUC": average_precision_score(y_te, prob),
    }
    rt = _d.loc[X_te.index, ["Booking_ID", "arrival_month_date", "avg_price_per_room", "total_nights",
                              "estimated_booking_value", "cancel_flag"]].copy()
    rt["Actual Status"] = y_te.map({0: "Not_Canceled", 1: "Canceled"})
    rt["Cancellation Probability"] = prob
    rt["Risk Level"] = pd.cut(prob, bins=[-0.001, 0.40, 0.70, 1.001], labels=["Low", "Medium", "High"])
    rt["Expected Booking Value at Risk"] = prob * rt["estimated_booking_value"]
    return dict(model=model, X_test=X_te, y_test=y_te, prob=prob, metrics=metrics,
                cm=confusion_matrix(y_te, pred), fpr=fpr, tpr=tpr, risk=rt,
                n_train=len(X_tr), n_test=len(X_te))


@st.cache_resource(show_spinner=False)
def get_importance(_model, _X_test: pd.DataFrame, _y_test: pd.Series, data_key: str) -> pd.DataFrame:
    imp = permutation_importance(_model, _X_test, _y_test, scoring="f1", n_repeats=3,
                                 random_state=RANDOM_STATE)
    return (pd.DataFrame({"Feature": _X_test.columns, "Importance": imp.importances_mean})
            .sort_values("Importance", ascending=False))


def risk_label(p: float) -> str:
    return "Low" if p <= 0.40 else ("Medium" if p <= 0.70 else "High")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="logo">🏨</div><div class="name">LUMOS</div>'
        '<div class="sub">Hotel · Revenue Intelligence</div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigasi",
        ["🏠  Beranda", "📊  Eksplorasi Data", "🧠  Performa Model", "🔮  Prediksi Reservasi", "⚠️  Risiko & Overbooking"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Sumber data**")
    up = st.file_uploader("Unggah CSV reservasi (opsional)", type=["csv"])
    st.caption("Tanpa unggahan, aplikasi memakai file di folder `data/` atau data Google Drive dari notebook.")

raw = read_upload(up.getvalue()) if up is not None else load_default()
if raw is None:
    st.error("Data tidak dapat dimuat otomatis. Unggah file CSV *Hotel Reservations* melalui sidebar "
             "atau simpan di folder `data/`.")
    st.stop()
missing = _validate(raw)
if missing:
    st.error(f"Kolom berikut tidak ditemukan pada data: {', '.join(missing)}")
    st.stop()

df = prepare(raw)
data_key = f"{len(df)}-{int(pd.util.hash_pandas_object(raw[['lead_time', 'avg_price_per_room']], index=False).sum() % 10**9)}"

with st.sidebar:
    st.markdown("---")
    st.caption(f"📁 {len(df):,} reservasi · {df.shape[1] - 5} variabel".replace(",", "."))
    st.caption("Proyek Final · Data Mining · Naive Bayes vs Random Forest + SMOTE-NC")

# ----------------------------------------------------------------------------
# Halaman: Beranda
# ----------------------------------------------------------------------------
if page.endswith("Beranda"):
    hero("Prediksi Pembatalan Reservasi Hotel",
         "Dashboard Revenue Management untuk mengenali reservasi berisiko batal lebih awal — "
         "membandingkan Naive Bayes dan Random Forest dengan penyeimbangan kelas SMOTE-NC.")

    n_all = len(df)
    n_cancel = int(df["cancel_flag"].sum())
    lost = df.loc[df["cancel_flag"] == 1, "estimated_booking_value"].sum()
    total_val = df["estimated_booking_value"].sum()
    kpi_row([
        dict(label="Total Reservasi", value=n_all, color=BURGUNDY, icon="🛏️", sub="seluruh data"),
        dict(label="Cancellation Rate", value=n_cancel / n_all * 100, decimals=1, suffix="%", color=RED,
             icon="❌", sub=f"{n_cancel:,} reservasi batal".replace(",", ".")),
        dict(label="Rata-rata Harga Kamar", value=float(df["avg_price_per_room"].mean()), decimals=1,
             color=GOLD, icon="💰", sub="per malam"),
        dict(label="Estimasi Lost Revenue", value=lost / total_val * 100, decimals=1, suffix="%", color=GREEN,
             icon="📉", sub=f"{rupiah_like(lost)} unit data"),
    ])

    c1, c2 = st.columns([1, 1.5])
    with c1:
        counts = df["booking_status"].value_counts().reindex(["Canceled", "Not_Canceled"])
        fig = go.Figure(go.Pie(
            labels=counts.index, values=counts.values, hole=0.58, sort=False,
            marker=dict(colors=[STATUS_COLOR[s] for s in counts.index], line=dict(color="#fff", width=3)),
            pull=[0.06, 0], textinfo="percent+label", textfont=dict(color="#fff", size=13),
            rotation=90,
        ))
        fig.add_annotation(text=f"<b>{n_all:,}</b><br>reservasi".replace(",", "."), showarrow=False,
                           font=dict(family=FONT_HEAD, size=20, color=BURGUNDY))
        style_fig(fig, "Distribusi Status Reservasi", 400).update_layout(showlegend=False)
        show(fig, "home_pie")
    with c2:
        ms = (df.dropna(subset=["arrival_month_date"]).groupby(["arrival_month_date", "booking_status"])
              .size().unstack(fill_value=0))
        fig = go.Figure()
        for s in ["Not_Canceled", "Canceled"]:
            fig.add_trace(go.Scatter(x=ms.index, y=ms[s], name=s, mode="lines+markers",
                                     line=dict(color=STATUS_COLOR[s], width=3), marker=dict(size=7),
                                     fill="tozeroy", fillcolor="rgba(0,0,0,0.03)"))
        style_fig(fig, "Tren Bulanan Reservasi menurut Status", 400)
        with_play(fig, "line")
        show(fig, "home_trend")

    section("Ringkasan Temuan")
    k1, k2, k3 = st.columns(3)
    lead_rate = df.groupby("lead_time_group", observed=False)["cancel_flag"].mean() * 100
    seg_rate = df.groupby("market_segment_type")["cancel_flag"].mean().sort_values(ascending=False) * 100
    sp_rate = df.groupby("no_of_special_requests")["cancel_flag"].mean() * 100
    k1.markdown(info_card("⏳ Lead time", f"Cancellation rate tertinggi ada pada kelompok lead time "
                          f"<b>{lead_rate.idxmax()} hari</b> ({lead_rate.max():.1f}%)."), unsafe_allow_html=True)
    k2.markdown(info_card("🛒 Segmen pasar", f"Segmen <b>{seg_rate.index[0]}</b> memiliki cancellation rate "
                          f"tertinggi ({seg_rate.iloc[0]:.1f}%)."), unsafe_allow_html=True)
    k3.markdown(info_card("💬 Special request", f"Tamu tanpa special request batal {sp_rate.get(0, np.nan):.1f}% — "
                          f"lebih sering dibanding yang memiliki permintaan khusus."), unsafe_allow_html=True)

    st.markdown("")
    st.markdown(
        '<div class="lumos-note">🎯 <b>Target:</b> <code>booking_status</code> (Canceled = 1, Not_Canceled = 0). '
        "Evaluasi tidak hanya accuracy, tetapi juga recall kelas Canceled, F1-score, ROC-AUC, dan PR-AUC.</div>",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# Halaman: Eksplorasi
# ----------------------------------------------------------------------------
elif page.endswith("Eksplorasi Data"):
    hero("Eksplorasi Data Reservasi", "Pola pembatalan berdasarkan segmen pasar, tipe kamar, perilaku tamu, "
         "lead time, dan musim kedatangan.", "🧭")

    t1, t2, t3, t4, t5 = st.tabs(["🛒 Segmen & Kamar", "👥 Perilaku Tamu", "⏳ Lead Time & Musiman",
                                  "💰 Lost Revenue", "🧪 Uji Chi-square"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            seg = df["market_segment_type"].value_counts()
            fig = go.Figure(go.Bar(y=seg.index[::-1], x=seg.values[::-1], orientation="h", marker_color=GOLD,
                                   text=seg.values[::-1], textposition="outside"))
            style_fig(fig, "Jumlah Reservasi per Market Segment", 380)
            with_play(fig, "bar", horizontal=True)
            show(fig, "seg_count")
        with c2:
            adr = df.groupby("market_segment_type")["avg_price_per_room"].mean().sort_values(ascending=False)
            fig = go.Figure(go.Bar(x=adr.index, y=adr.values, marker_color=BURGUNDY,
                                   text=[f"{v:.1f}" for v in adr.values], textposition="outside"))
            style_fig(fig, "Rata-rata Harga Kamar per Market Segment", 380)
            with_play(fig, "bar")
            show(fig, "seg_adr")
        c3, c4 = st.columns(2)
        with c3:
            ct = pd.crosstab(df["market_segment_type"], df["booking_status"], normalize="index") * 100
            fig = go.Figure()
            for s in ["Canceled", "Not_Canceled"]:
                fig.add_trace(go.Bar(y=ct.index, x=ct[s], name=s, orientation="h", marker_color=STATUS_COLOR[s]))
            fig.update_layout(barmode="stack")
            style_fig(fig, "Proporsi Pembatalan per Market Segment (%)", 380)
            with_play(fig, "bar", horizontal=True)
            show(fig, "seg_prop")
        with c4:
            ct = pd.crosstab(df["room_type_reserved"], df["booking_status"])
            fig = go.Figure()
            for s in ["Canceled", "Not_Canceled"]:
                fig.add_trace(go.Bar(x=ct.index, y=ct[s], name=s, marker_color=STATUS_COLOR[s]))
            fig.update_layout(barmode="group")
            style_fig(fig, "Status Booking per Tipe Kamar", 380)
            with_play(fig, "bar")
            show(fig, "room_status")

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            sr = df.groupby("no_of_special_requests")["cancel_flag"].mean() * 100
            fig = go.Figure(go.Bar(x=sr.index.astype(str), y=sr.values, marker_color=BURGUNDY,
                                   text=[f"{v:.1f}%" for v in sr.values], textposition="outside"))
            style_fig(fig, "Cancellation Rate menurut Jumlah Special Requests", 380)
            fig.update_xaxes(title="Jumlah special requests"); fig.update_yaxes(title="Cancellation rate (%)")
            with_play(fig, "bar")
            show(fig, "special")
        with c2:
            rg = (df.groupby("repeated_guest")["cancel_flag"].mean() * 100).rename({0: "Tamu Baru", 1: "Tamu Lama"})
            fig = go.Figure(go.Bar(x=rg.index, y=rg.values, marker_color=[GOLD, GREEN],
                                   text=[f"{v:.1f}%" for v in rg.values], textposition="outside"))
            style_fig(fig, "Cancellation Rate: Tamu Baru vs Tamu Lama", 380)
            fig.update_yaxes(title="Cancellation rate (%)")
            with_play(fig, "bar")
            show(fig, "repeat")
        c3, c4 = st.columns(2)
        with c3:
            pr = df.groupby("no_of_previous_cancellations")["cancel_flag"].agg(["mean", "count"]).reset_index()
            pr = pr[pr["count"] >= 30]
            fig = go.Figure(go.Bar(x=pr["no_of_previous_cancellations"].astype(str), y=pr["mean"] * 100,
                                   marker_color=BURGUNDY, text=[f"{v * 100:.1f}%" for v in pr["mean"]],
                                   textposition="outside"))
            style_fig(fig, "Cancellation Rate menurut Riwayat Pembatalan", 380)
            fig.update_xaxes(title="Jumlah previous cancellations")
            with_play(fig, "bar")
            show(fig, "prevc")
        with c4:
            comp = pd.Series({"Adults": df["no_of_adults"].sum(), "Children": df["no_of_children"].sum()})
            fig = go.Figure(go.Pie(labels=comp.index, values=comp.values, hole=0.55,
                                   marker=dict(colors=[GREEN, GOLD], line=dict(color="#fff", width=3)),
                                   textinfo="percent+label"))
            style_fig(fig, "Komposisi Adults dan Children", 380).update_layout(showlegend=False)
            show(fig, "comp")

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            lr = df.groupby("lead_time_group", observed=False)["cancel_flag"].mean() * 100
            fig = go.Figure(go.Bar(x=lr.index.astype(str), y=lr.values, marker_color=BURGUNDY,
                                   text=[f"{v:.1f}%" for v in lr.values], textposition="outside"))
            style_fig(fig, "Cancellation Rate menurut Kelompok Lead Time", 400)
            fig.update_xaxes(title="Lead time (hari)"); fig.update_yaxes(title="Cancellation rate (%)")
            with_play(fig, "bar")
            show(fig, "lead")
        with c2:
            fig = go.Figure()
            for s in ["Not_Canceled", "Canceled"]:
                fig.add_trace(go.Histogram(x=df.loc[df["booking_status"] == s, "lead_time"], name=s,
                                           marker_color=STATUS_COLOR[s], opacity=0.75, nbinsx=30))
            fig.update_layout(barmode="overlay")
            style_fig(fig, "Distribusi Lead Time vs Status Booking", 400)
            show(fig, "lead_hist")
        c3, c4 = st.columns(2)
        with c3:
            mr = df.groupby("arrival_month")["cancel_flag"].mean() * 100
            fig = go.Figure(go.Scatter(x=mr.index, y=mr.values, mode="lines+markers",
                                       line=dict(color=BURGUNDY, width=3), marker=dict(size=9, color=GOLD,
                                       line=dict(color=BURGUNDY, width=2))))
            style_fig(fig, "Cancellation Rate per Bulan Kedatangan (%)", 400)
            fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=BULAN)
            with_play(fig, "line")
            show(fig, "month_rate")
        with c4:
            fig = go.Figure()
            for s in ["Not_Canceled", "Canceled"]:
                fig.add_trace(go.Box(y=df.loc[df["booking_status"] == s, "avg_price_per_room"], name=s,
                                     marker_color=STATUS_COLOR[s], boxmean=True))
            style_fig(fig, "Harga Kamar vs Status Booking", 400).update_layout(showlegend=False)
            show(fig, "price_box")

        mt = df.dropna(subset=["arrival_month_date"]).groupby("arrival_month_date").size()
        fig = go.Figure(go.Scatter(x=mt.index, y=mt.values, mode="lines+markers", fill="tozeroy",
                                   line=dict(color=GOLD, width=3), fillcolor="rgba(213,173,39,.15)"))
        style_fig(fig, "Monthly Hotel Reservation Trend", 380)
        with_play(fig, "line")
        show(fig, "monthly_all")

    with t4:
        lost_df = df[df["cancel_flag"] == 1]
        lost_tot = lost_df["estimated_booking_value"].sum()
        pct = lost_tot / df["estimated_booking_value"].sum() * 100
        m1, m2 = st.columns(2)
        m1.metric("Total lost revenue (estimasi)", rupiah_like(lost_tot))
        m2.metric("Persentase dari total nilai booking", f"{pct:.2f}%")
        lm = lost_df.groupby("arrival_month_date")["estimated_booking_value"].sum().dropna()
        fig = go.Figure(go.Scatter(x=lm.index, y=lm.values, mode="lines+markers", fill="tozeroy",
                                   line=dict(color=BURGUNDY, width=3), fillcolor="rgba(116,24,45,.12)"))
        style_fig(fig, "Lost Revenue per Bulan", 400)
        with_play(fig, "line")
        show(fig, "lost_month")
        st.caption("Estimated booking value = avg_price_per_room × total malam menginap. Angka ini estimasi, "
                   "bukan pendapatan aktual.")

    with t5:
        kategorik = [c for c in df.select_dtypes(exclude="number").columns
                     if c not in ["Booking_ID", "booking_status", "arrival_month_date", "lead_time_group"]]
        rows = []
        for col in kategorik:
            tab = pd.crosstab(df[col], df["booking_status"])
            chi2, p, dof, _ = chi2_contingency(tab)
            denom = min(tab.shape) - 1
            rows.append({"Variabel": col, "Chi-square": chi2, "p-value": p,
                         "Cramér's V": np.sqrt(chi2 / (tab.to_numpy().sum() * denom)) if denom > 0 else np.nan})
        chi = pd.DataFrame(rows).sort_values("Cramér's V", ascending=False)
        st.dataframe(chi.style.format({"Chi-square": "{:,.2f}", "p-value": "{:.2e}", "Cramér's V": "{:.3f}"})
                     .background_gradient(subset=["Cramér's V"], cmap="YlOrBr"), width="stretch", hide_index=True)

        num_df = df.select_dtypes(include="number").drop(columns=["cancel_flag"], errors="ignore").copy()
        num_df["booking_status"] = df["cancel_flag"]
        corr = num_df.corr()
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1,
                                   colorscale=[[0, GREEN], [0.5, "#FAF8F3"], [1, BURGUNDY]],
                                   text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=9)))
        style_fig(fig, "Korelasi Variabel Numerik", 620)
        show(fig, "corr")

# ----------------------------------------------------------------------------
# Halaman: Performa Model
# ----------------------------------------------------------------------------
elif page.endswith("Performa Model"):
    hero("Performa Model", "Perbandingan Naive Bayes dan Random Forest, dengan dan tanpa SMOTE-NC. "
         "Model terpilih: Random Forest + SMOTE-NC.", "🧠")

    section("Hasil Cross-Validation (dari notebook)")
    st.caption("Evaluasi pada data training: Stratified 5-Fold dan Repeated Holdout (10×, 80:20).")
    metric_cols = ["Accuracy", "Sensitivity", "Specificity", "Precision", "F1", "AUC", "PR-AUC"]
    st.dataframe(
        NOTEBOOK_RESULTS.style.format({c: "{:.2f}" for c in metric_cols})
        .background_gradient(subset=["F1", "AUC", "Sensitivity"], cmap="YlOrBr"),
        width="stretch", hide_index=True,
    )
    kf = NOTEBOOK_RESULTS[NOTEBOOK_RESULTS["Metode"] == "K-Fold"].set_index("Model")
    fig = go.Figure()
    for m, color in zip(["Accuracy", "Sensitivity", "F1", "AUC"], [GOLD, GREEN, ORANGE, BURGUNDY]):
        fig.add_trace(go.Bar(x=kf.index, y=kf[m], name=m, marker_color=color))
    fig.update_layout(barmode="group")
    style_fig(fig, "Perbandingan Model (5-Fold CV)", 400)
    with_play(fig, "bar")
    show(fig, "cmp_models")

    section("Evaluasi pada Data Testing (dilatih ulang di aplikasi)")
    with st.spinner("Melatih Random Forest + SMOTE-NC… (hanya saat pertama kali, ±1 menit)"):
        res = train_final_model(df, data_key)
    m = res["metrics"]
    cols = st.columns(6)
    for c, (k, v) in zip(cols, m.items()):
        c.metric(k, f"{v:.3f}")
    st.caption(f"Data training: {res['n_train']:,} · Data testing: {res['n_test']:,} (split 80:20 stratified)"
               .replace(",", "."))

    c1, c2 = st.columns(2)
    with c1:
        cm = res["cm"]
        labels = ["Not_Canceled", "Canceled"]
        fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "#FAF8F3"], [1, GREEN]],
                                   text=cm, texttemplate="<b>%{text}</b>", textfont=dict(size=20),
                                   showscale=False))
        style_fig(fig, "Confusion Matrix (threshold 0.50)", 400)
        fig.update_xaxes(title="Prediksi"); fig.update_yaxes(title="Aktual", autorange="reversed")
        show(fig, "cm")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GRAY, dash="dash"),
                                 name="Acak", showlegend=False))
        fig.add_trace(go.Scatter(x=res["fpr"], y=res["tpr"], mode="lines", name="RF + SMOTE-NC",
                                 line=dict(color=BURGUNDY, width=3), fill="tozeroy",
                                 fillcolor="rgba(116,24,45,.10)"))
        style_fig(fig, f"Kurva ROC (AUC = {m['AUC']:.3f})", 400)
        fig.update_xaxes(title="False Positive Rate"); fig.update_yaxes(title="True Positive Rate")
        with_play(fig, "line")
        show(fig, "roc")

    section("Faktor Penentu Pembatalan")
    with st.spinner("Menghitung permutation importance…"):
        imp = get_importance(res["model"], res["X_test"], res["y_test"], data_key)
    top = imp.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(y=top["Feature"], x=top["Importance"].clip(lower=0), orientation="h",
                           marker_color=GOLD, text=[f"{v:.3f}" for v in top["Importance"]],
                           textposition="outside"))
    style_fig(fig, "Top 10 Faktor Pembatalan (Permutation Importance, scoring F1)", 430)
    with_play(fig, "bar", horizontal=True)
    show(fig, "imp")

    with st.expander("Fitur yang dipakai model (hasil Sequential Feature Selection di notebook)"):
        st.write(", ".join(f"`{f}`" for f in FITUR))

# ----------------------------------------------------------------------------
# Halaman: Prediksi
# ----------------------------------------------------------------------------
elif page.endswith("Prediksi Reservasi"):
    hero("Prediksi Reservasi", "Masukkan detail reservasi untuk mengetahui peluang pembatalan, tingkat risiko, "
         "dan nilai booking yang berisiko hilang.", "🔮")
    with st.spinner("Menyiapkan model… (hanya saat pertama kali, ±1 menit)"):
        res = train_final_model(df, data_key)
    model = res["model"]

    tab_single, tab_batch = st.tabs(["🛎️ Satu Reservasi", "📑 Banyak Reservasi (CSV)"])

    with tab_single:
        with st.form("form_pred"):
            c1, c2, c3 = st.columns(3)
            with c1:
                arrival = st.date_input("Tanggal kedatangan", value=pd.Timestamp("2018-07-15"),
                                        min_value=pd.Timestamp("2017-01-01"), max_value=pd.Timestamp("2030-12-31"))
                lead = st.number_input("Lead time (hari)", 0, 800, 120)
                seg = st.selectbox("Market segment", sorted(df["market_segment_type"].unique()))
            with c2:
                room = st.selectbox("Tipe kamar", sorted(df["room_type_reserved"].unique()))
                price = st.number_input("Harga rata-rata per kamar", 0.0, 1000.0,
                                        float(round(df["avg_price_per_room"].median(), 1)), step=1.0)
                spec = st.slider("Jumlah special request", 0, 5, 0)
            with c3:
                wk_end = st.number_input("Malam akhir pekan", 0, 14, 1)
                wk_day = st.number_input("Malam hari kerja", 0, 30, 2)
                park = st.radio("Butuh parkir mobil?", [0, 1], format_func=lambda v: "Ya" if v else "Tidak",
                                horizontal=True)
            go_pred = st.form_submit_button("✨ Prediksi Risiko Pembatalan")

        if go_pred:
            row = pd.DataFrame([{
                "no_of_weekend_nights": wk_end, "no_of_week_nights": wk_day, "required_car_parking_space": park,
                "room_type_reserved": room, "lead_time": lead, "arrival_year": arrival.year,
                "arrival_month": arrival.month, "arrival_date": arrival.day, "market_segment_type": seg,
                "avg_price_per_room": price, "no_of_special_requests": spec,
            }])[FITUR]
            p = float(model.predict_proba(row)[0, 1])
            lv = risk_label(p)
            nights = wk_end + wk_day
            value = price * nights

            g, r = st.columns([1, 1.4])
            with g:
                gauge_html(p, lv, RISK_COLOR[lv])
            with r:
                st.markdown(f'<span class="badge" style="background:{RISK_COLOR[lv]}">RISIKO {lv.upper()}</span>',
                            unsafe_allow_html=True)
                a, b = st.columns(2)
                a.metric("Nilai booking (estimasi)", rupiah_like(value))
                b.metric("Expected value at risk", rupiah_like(p * value))
                advice = {
                    "Low": "Reservasi relatif aman. Pertahankan komunikasi standar dan konfirmasi menjelang kedatangan.",
                    "Medium": "Pertimbangkan pengingat konfirmasi dan penawaran kecil (mis. upgrade sarapan) "
                              "untuk meningkatkan komitmen tamu.",
                    "High": "Prioritaskan konfirmasi ulang, pertimbangkan deposit/kebijakan pembatalan lebih ketat, "
                            "dan masukkan ke perhitungan overbooking.",
                }[lv]
                st.markdown(f'<div class="lumos-note">💡 {advice}</div>', unsafe_allow_html=True)

            lg = pd.cut([lead], bins=[-1, 30, 90, 180, 365, np.inf],
                        labels=["0–30", "31–90", "91–180", "181–365", ">365"])[0]
            r1 = df.loc[df["lead_time_group"] == lg, "cancel_flag"].mean() * 100
            r2 = df.loc[df["market_segment_type"] == seg, "cancel_flag"].mean() * 100
            r3 = df.loc[df["no_of_special_requests"] == spec, "cancel_flag"].mean() * 100
            base = df["cancel_flag"].mean() * 100
            st.markdown("")
            fig = go.Figure(go.Bar(
                x=[f"Lead time {lg} hari", f"Segmen {seg}", f"{spec} special request", "Rata-rata seluruh data"],
                y=[r1, r2, r3, base], marker_color=[BURGUNDY, GOLD, ORANGE, GRAY],
                text=[f"{v:.1f}%" for v in (r1, r2, r3, base)], textposition="outside"))
            style_fig(fig, "Konteks: cancellation rate historis untuk profil serupa", 340)
            fig.update_yaxes(title="Cancellation rate (%)")
            with_play(fig, "bar")
            show(fig, "ctx")
            st.caption("Probabilitas berasal dari model yang dilatih dengan SMOTE-NC sehingga cenderung lebih "
                       "tinggi dari peluang sebenarnya; gunakan sebagai skor prioritas, bukan kepastian.")

    with tab_batch:
        st.write("Unggah CSV dengan kolom fitur model berikut:")
        st.code(", ".join(FITUR), language="text")
        tmpl = df[FITUR].head(20)
        st.download_button("⬇️ Unduh template contoh", tmpl.to_csv(index=False).encode(), "template_prediksi.csv",
                           "text/csv")
        f = st.file_uploader("File CSV reservasi baru", type=["csv"], key="batch")
        if f is not None:
            new = pd.read_csv(f)
            lack = [c for c in FITUR if c not in new.columns]
            if lack:
                st.error(f"Kolom belum lengkap: {', '.join(lack)}")
            else:
                probs = model.predict_proba(new[FITUR])[:, 1]
                out = new.copy()
                out["Cancellation Probability"] = probs
                out["Risk Level"] = [risk_label(p) for p in probs]
                if {"avg_price_per_room", "no_of_weekend_nights", "no_of_week_nights"} <= set(out.columns):
                    out["Expected Value at Risk"] = probs * out["avg_price_per_room"] * (
                        out["no_of_weekend_nights"] + out["no_of_week_nights"])
                counts = out["Risk Level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
                a, b, c = st.columns(3)
                a.metric("Risiko Low", int(counts["Low"])); b.metric("Risiko Medium", int(counts["Medium"]))
                c.metric("Risiko High", int(counts["High"]))
                st.dataframe(out.sort_values("Cancellation Probability", ascending=False),
                             width="stretch", hide_index=True)
                st.download_button("⬇️ Unduh hasil prediksi", out.to_csv(index=False).encode(),
                                   "hasil_prediksi.csv", "text/csv")

# ----------------------------------------------------------------------------
# Halaman: Risiko & Overbooking
# ----------------------------------------------------------------------------
else:
    hero("Risiko Pembatalan & Overbooking", "Segmentasi reservasi berdasarkan probabilitas batal, estimasi "
         "nilai yang berisiko, serta simulasi kebijakan overbooking.", "⚠️")
    with st.spinner("Menyiapkan model… (hanya saat pertama kali, ±1 menit)"):
        res = train_final_model(df, data_key)
    rt = res["risk"].copy()

    thr = st.slider("Threshold klasifikasi (probabilitas ≥ threshold → diprediksi Canceled)", 0.10, 0.90, 0.50, 0.05)
    pred = (rt["Cancellation Probability"] >= thr).astype(int)
    y_true = rt["cancel_flag"]
    kpi_row([
        dict(label="Risiko High", value=int((rt["Risk Level"] == "High").sum()), color=BURGUNDY, icon="🔴",
             sub="probabilitas > 0,70"),
        dict(label="Risiko Medium", value=int((rt["Risk Level"] == "Medium").sum()), color=GOLD, icon="🟡",
             sub="0,40 – 0,70"),
        dict(label="Risiko Low", value=int((rt["Risk Level"] == "Low").sum()), color=GREEN, icon="🟢",
             sub="≤ 0,40"),
        dict(label="Expected Value at Risk", value=float(rt["Expected Booking Value at Risk"].sum()), decimals=0,
             color=RED, icon="💸", sub="bukan lost revenue aktual"),
    ])
    a, b, c = st.columns(3)
    a.metric("Precision", f"{precision_score(y_true, pred, zero_division=0):.3f}")
    b.metric("Recall (Canceled)", f"{recall_score(y_true, pred, zero_division=0):.3f}")
    c.metric("F1-score", f"{f1_score(y_true, pred, zero_division=0):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        rc = rt["Risk Level"].value_counts().reindex(["Low", "Medium", "High"])
        fig = go.Figure(go.Bar(x=rc.index.astype(str), y=rc.values, marker_color=[RISK_COLOR[i] for i in rc.index],
                               text=rc.values, textposition="outside"))
        style_fig(fig, "Jumlah Booking per Tingkat Risiko", 400)
        with_play(fig, "bar")
        show(fig, "risk_count")
    with c2:
        ob = rt.dropna(subset=["arrival_month_date"]).groupby("arrival_month_date").agg(
            Prediksi=("Cancellation Probability", "mean"), Aktual=("cancel_flag", "mean")) * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ob.index, y=ob["Prediksi"], name="Prediksi", mode="lines+markers",
                                 line=dict(color=GOLD, width=3)))
        fig.add_trace(go.Scatter(x=ob.index, y=ob["Aktual"], name="Aktual", mode="lines+markers",
                                 line=dict(color=BURGUNDY, width=3)))
        style_fig(fig, "Cancel Rate Prediksi vs Aktual (Data Testing, %)", 400)
        with_play(fig, "line")
        show(fig, "pred_vs_act")

    section("Simulator Overbooking")
    months = sorted(rt["arrival_month_date"].dropna().unique())
    labels = {m: pd.Timestamp(m).strftime("%b %Y") for m in months}
    cc1, cc2 = st.columns(2)
    sel = cc1.selectbox("Bulan kedatangan", months, format_func=lambda m: labels[m])
    safety = cc2.slider("Faktor kehati-hatian (persentase dari ekspektasi pembatalan)", 0, 100, 60, 5)
    sub = rt[rt["arrival_month_date"] == sel]
    exp_cancel = float(sub["Cancellation Probability"].sum())
    suggest = int(np.floor(exp_cancel * safety / 100))
    o1, o2, o3 = st.columns(3)
    o1.metric("Reservasi pada bulan ini", len(sub))
    o2.metric("Ekspektasi pembatalan", f"{exp_cancel:.1f}")
    o3.metric("Saran kamar overbooking", suggest)
    st.markdown('<div class="lumos-note">ℹ️ Simulasi memakai sampel data testing dan probabilitas model yang belum '
                "dikalibrasi, sehingga hasilnya perlu disesuaikan dengan kapasitas hotel, biaya walk-away, dan "
                "kebijakan manajemen.</div>", unsafe_allow_html=True)

    section("15 Reservasi dengan Expected Value at Risk Tertinggi")
    top = (rt.sort_values("Expected Booking Value at Risk", ascending=False).head(15)
           [["Booking_ID", "avg_price_per_room", "total_nights", "estimated_booking_value", "Actual Status",
             "Cancellation Probability", "Risk Level", "Expected Booking Value at Risk"]])
    st.dataframe(
        top.style.format({"avg_price_per_room": "{:.1f}", "estimated_booking_value": "{:,.1f}",
                          "Cancellation Probability": "{:.1%}", "Expected Booking Value at Risk": "{:,.1f}"})
        .background_gradient(subset=["Cancellation Probability"], cmap="YlOrBr"),
        width="stretch", hide_index=True)
    st.download_button("⬇️ Unduh tabel risiko (CSV)",
                       rt.drop(columns=["cancel_flag"]).sort_values("Expected Booking Value at Risk", ascending=False)
                       .to_csv(index=False).encode(), "tabel_risiko_pembatalan.csv", "text/csv")

st.markdown(
    f'<div style="text-align:center; color:{GRAY}; font-size:.8rem; margin-top:2.5rem;">'
    "🏨 LUMOS Hotel · Prediksi Pembatalan Reservasi · dibangun dengan Streamlit</div>",
    unsafe_allow_html=True,
)
