import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="Historical Data-Based AQI Prediction & Forecasting System",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# comment this section if u want to connect github within the website
# st.markdown(
#     """
#     <style>
#     /* Hide top-right GitHub icon, Fork/Share toolbar, and menu */
#     #MainMenu {visibility: hidden;}
#     [data-testid="stToolbar"] {display: none !important;}
#     [data-testid="stStatusWidget"] {display: none !important;}
#     footer {display: none !important;}
#     </style>
#     """,
#     unsafe_allow_html=True,
# )

# --- CUSTOM CSS FOR PROFESSIONAL DARK DASHBOARD (FROM YOUR FIRST WEBSITE) ---
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 2rem;
        }
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
        }
        .hero-sub {
            font-size: 0.95rem;
            color: #94a3b8;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .kpi-card {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.82rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.85rem;
            color: #cbd5e1;
            margin-top: 0.35rem;
        }
        .cat-pill {
            display: inline-block;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #0b1120;
            margin-left: 0.35rem;
            vertical-align: middle;
        }
        .legend-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.32rem 0.55rem;
            border-radius: 6px;
            margin-bottom: 0.3rem;
            font-size: 0.82rem;
            background: rgba(255, 255, 255, 0.04);
        }
        .legend-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE = Path(__file__).resolve().parent

# Indian CPCB AQI Category Palette & Advisories
BANDS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
EDGES = [50, 100, 200, 300, 400]

CAT_COLORS = {
    "Good": "#22c55e",
    "Satisfactory": "#84cc16",
    "Moderate": "#f97316",
    "Poor": "#f6d105",
    "Very Poor": "#ef4444",
    "Severe": "#991b1b",
}

CAT_RANGES = [
    ("Good", "0–50"),
    ("Satisfactory", "51–100"),
    ("Moderate", "101–200"),
    ("Poor", "201–300"),
    ("Very Poor", "301–400"),
    ("Severe", "401–500"),
]

# Tuple per band: (Healthy adult advice, Sensitive group advice)
ADVICE = [
    ("Unrestricted outdoor activity; baseline air quality.", "Minimal impact. Safe for all outdoor activities."),
    ("Normal outdoor activity.", "Minor breathing discomfort possible for highly sensitive individuals."),
    ("Generally acceptable for healthy adults.", "Sensitive groups (children, elderly, asthma/heart/lung) should limit prolonged exertion."),
    ("Breathing discomfort to most people on prolonged exposure.", "Reduce prolonged or heavy outdoor exertion; sensitive groups should stay indoors."),
    ("Respiratory illness on prolonged exposure. Limit outdoor exertion.", "Avoid outdoor physical exertion; use well-fitted filtration if outdoors."),
    ("Affects healthy people seriously. Avoid outdoor activity.", "Remain indoors and keep indoor air clean; seek medical care if symptomatic."),
]

MODEL_COLORS = {
    "V2 Ridge": "#38bdf8",
    "V2+Lockdown Ridge": "#0ea5e9",
    "V1 Ridge": "#22c55e",
    "Hybrid": "#f97316",
    "LSTM (5-seed mean)": "#a855f7",
    "BiGRU (5-seed mean)": "#ec4899",
    "GRU (5-seed mean)": "#14b8a6",
    "Conv1D-GRU (5-seed mean)": "#eab308",
    "V2 LightGBM": "#84cc16",
    "V2 XGBoost": "#fb7185",
    "Persistence": "#94a3b8",
    "Damped persistence": "#64748b",
    "Climatology": "#cbd5e1",
}


def band_idx(val: float) -> int:
    return int(np.clip(np.digitize(np.round(float(val)), EDGES, right=True), 0, len(BANDS) - 1))


def aqi_to_cat(val: float) -> str:
    return BANDS[band_idx(val)]


def style_plotly(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(family="Inter, sans-serif", color="#e2e8f0"),
        height=height,
        margin=dict(l=20, r=20, t=55, b=85),
        legend=dict(
            orientation="h",
            title_text="",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", showline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", showline=False),
    )
    return fig


def add_aqi_bands(fig: go.Figure, y_max: float = 220):
    bands = [
        (0, 50, "rgba(34, 197, 94, 0.08)"),
        (50, 100, "rgba(132, 204, 22, 0.08)"),
        (100, 200, "rgba(250, 204, 21, 0.08)"),
        (200, max(250, y_max), "rgba(249, 115, 22, 0.08)"),
    ]
    for y0, y1, color in bands:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0, layer="below")
    for lvl in [50, 100, 200]:
        fig.add_hline(y=lvl, line_dash="dot", line_color="rgba(148,163,184,0.35)", line_width=1)


@st.cache_resource
def load_artifacts():
    for fname in ["aqi_v3_artifacts.joblib", "aqi_artifacts.joblib"]:
        p = BASE / fname
        if p.exists():
            return joblib.load(p)
    return None


@st.cache_data
def load_history_csv():
    for name in ["mumbai_aqi_v3.csv", "mumbai_aqi_imd_v2.csv", "mumbai-daily-aqi.csv"]:
        p = BASE / name
        if p.exists():
            df = pd.read_csv(p, comment="#")
            date_col = "date" if "date" in df.columns else df.columns[0]
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = (
                df.dropna(subset=[date_col])
                .sort_values(date_col)
                .drop_duplicates(subset=[date_col])
                .set_index(date_col)
            )
            if "aqi" in df.columns:
                df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
            return df
    return None


@st.cache_data(ttl=3600)
def load_open_meteo():
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            timeout=8,
            params={
                "latitude": 19.076,
                "longitude": 72.8777,
                "timezone": "Asia/Kolkata",
                "forecast_days": 7,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
            },
        )
        r.raise_for_status()
        return pd.DataFrame(r.json()["daily"])
    except Exception:
        return None


art = load_artifacts()
hist_df = load_history_csv()

if art is not None and "recent_history" in art:
    rh = art["recent_history"].copy()
    rh["date"] = pd.to_datetime(rh["date"])
    aqi_raw = rh.dropna(subset=["aqi"]).sort_values("date").set_index("date")["aqi"].astype(float)
    if hist_df is not None and "aqi" in hist_df.columns:
        aqi_full = hist_df["aqi"].dropna().astype(float).combine_first(aqi_raw).sort_index()
    else:
        aqi_full = aqi_raw
    meta = art.get("meta", {})
    H = meta.get("horizons", [1, 2, 3, 5, 7])
    v2_cols = meta.get("v2_cols", [])
    live_models = art.get("live_ridge_models") or art.get("live_models") or {}
    base_wx = dict(art.get("latest_row", {}))
elif hist_df is not None and "aqi" in hist_df.columns:
    aqi_full = hist_df["aqi"].dropna().astype(float)
    meta = {"train_period": "2015–2023", "val_period": "2023–2024", "test_period": "2024–2026", "n_test_days": 746}
    H = [1, 2, 3, 5, 7]
    v2_cols = []
    live_models = {}
    base_wx = {}
else:
    st.error("Place `aqi_v3_artifacts.joblib` or `mumbai_aqi_v3.csv` next to `app.py` to initialize live data.")
    st.stop()

# ---------------------------------------------------------------------------
# SIDEBAR (EXACT STYLING FROM YOUR FIRST WEBSITE + CSV UPLOADER)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌫️ Mumbai AQI Intelligence")
    st.caption("CPCB + IMD (43003 & 43057) + ERA5 • v3")
    st.divider()

    show_bands = st.toggle("Show CPCB AQI Color Zones", value=True)

    st.markdown("#### CPCB AQI Scale")
    for cat_name, rng_txt in CAT_RANGES:
        color = CAT_COLORS[cat_name]
        st.markdown(
            f"""
            <div class="legend-row">
                <span><span class="legend-dot" style="background:{color};"></span>{cat_name}</span>
                <span style="color:#94a3b8;">{rng_txt}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    up_csv = st.file_uploader("Upload newer CPCB readings (date, aqi)", type="csv")
    st.caption("Format: YYYY-MM-DD in `date` column.")

    st.divider()
    st.markdown("#### Dataset & v3 Pipeline")
    st.markdown(
        f"""
- **Series:** Mumbai Daily AQI (2015–2026)
- **Splits:** Purged 70 / 10 / 20
  - Train: {meta.get('train_period', '2015–2023')}
  - Val: {meta.get('val_period', '2023–2024')}
  - Test: {meta.get('test_period', '2024–2026')}
- **Target:** ΔAQI (change-based forecasting)
- **Uncertainty:** 90% Split-Conformal Intervals
        """
    )

if up_csv is not None:
    try:
        extra = pd.read_csv(up_csv)
        extra["date"] = pd.to_datetime(extra["date"], format="%Y-%m-%d")
        extra_s = extra.dropna(subset=["date", "aqi"]).set_index("date")["aqi"].astype(float)
        aqi_full = extra_s.combine_first(aqi_full).sort_index()
    except Exception:
        st.sidebar.warning("Could not parse uploaded CSV; expected columns `date` and `aqi`.")

# ---------------------------------------------------------------------------
# CAUSAL FORECAST ENGINE
# ---------------------------------------------------------------------------
origin = aqi_full.index[-1]
now = float(aqi_full.iloc[-1])
lag_window = aqi_full.reindex(pd.date_range(origin - pd.Timedelta(days=13), origin)).ffill().bfill()
conformal_df = art.get("conformal_df", pd.DataFrame()) if art else pd.DataFrame()


def run_forecast(wx_override: dict | None = None) -> pd.DataFrame:
    wx = dict(base_wx)
    if wx_override:
        wx.update(wx_override)

    rows = []
    for h in H:
        t_date = origin + pd.Timedelta(days=int(h))
        doy = t_date.dayofyear
        feat = {
            "aqi_today": now,
            "lag1": float(lag_window.iloc[-2]),
            "lag2": float(lag_window.iloc[-3]),
            "lag6": float(lag_window.iloc[-7]),
            "avg3": float(lag_window.tail(3).mean()),
            "avg7": float(lag_window.tail(7).mean()),
            "std7": float(lag_window.tail(7).std()),
            "diff1": float(now - lag_window.iloc[-2]),
            "diff7": float(now - lag_window.iloc[-8]),
            "sin_doy": float(np.sin(2 * np.pi * doy / 365.25)),
            "cos_doy": float(np.cos(2 * np.pi * doy / 365.25)),
            "dow": float(t_date.dayofweek),
        }
        for c in v2_cols:
            feat.setdefault(c, float(pd.to_numeric(wx.get(c, 0.0), errors="coerce") or 0.0))

        delta_pred = 0.0
        m = live_models.get(int(h)) if isinstance(live_models, dict) else None
        if m is not None and v2_cols:
            X_df = (
                pd.DataFrame([[feat[c] for c in v2_cols]], columns=v2_cols)
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0.0)
            )
            delta_pred = float(m.predict(X_df)[0])

        pred_val = float(np.clip(now + delta_pred, 0.0, 500.0))
        hw = 20.0
        if not conformal_df.empty and "Horizon" in conformal_df.columns:
            match_ci = conformal_df[conformal_df["Horizon"] == f"+{h}d"]
            if not match_ci.empty and "Interval_Half_Width_AQI" in match_ci.columns:
                hw = float(match_ci["Interval_Half_Width_AQI"].iloc[0])
        elif art is not None and "test_explorer" in art and int(h) in art["test_explorer"]:
            e = art["test_explorer"][int(h)]
            if "V2 Ridge" in e.get("preds", {}):
                hw = float(np.quantile(np.abs(np.array(e["y_true"]) - np.array(e["preds"]["V2 Ridge"])), 0.9))

        b_i = band_idx(pred_val)
        rows.append(
            {
                "horizon": f"+{h}d",
                "h_int": int(h),
                "date": t_date,
                "aqi": round(pred_val, 1),
                "delta": round(pred_val - now, 1),
                "err": round(hw, 1),
                "ci_low": round(max(0.0, pred_val - hw), 1),
                "ci_high": round(min(500.0, pred_val + hw), 1),
                "band": BANDS[b_i],
                "color": CAT_COLORS[BANDS[b_i]],
            }
        )
    return pd.DataFrame(rows)


fc = run_forecast()

# ---------------------------------------------------------------------------
# HERO HEADER & CPCB SCALE BAR + HORIZON KPI CARDS (FIRST WEBSITE STYLING)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box" style="text-align: center;">
        <h2 class="hero-title" style="margin: 0; padding: 0;">Historical Data-Based AQI Prediction & Forecasting System</h2>
        <p class="hero-sub">Mumbai Daily Air Quality (2015–2026) • IMD &amp; ERA5 Meteorological Fusion • Multi-Horizon ΔAQI Forecasting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

age = (pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize() - origin).days
now_band = BANDS[band_idx(now)]
st.write(f"Last CPCB reading: **{now:.0f} ({now_band})** on **{origin:%d %b %Y}**.")
if age > 1:
    st.warning(
        f"This reading is {age} days old, so forecasts count from {origin:%d %b %Y}, not from today. "
        "Upload newer readings in the sidebar to shift the forecast origin."
    )

# CPCB 0-500 visual indicator strip
marker = min(now, 500.0) / 5.0
widths = [50, 50, 100, 100, 100, 100]
strip = "".join(
    f'<div style="flex:{w};background:{CAT_COLORS[b]};height:14px"></div>'
    for w, b in zip(widths, BANDS)
)
st.markdown(
    f'<div style="display:flex;border-radius:8px;overflow:hidden;border:1px solid rgba(148,163,184,0.25);">{strip}</div>'
    f'<div style="margin-left:calc({marker}% - 7px);font-size:13px;color:#f8fafc;">▲</div>',
    unsafe_allow_html=True,
)
st.caption("CPCB scale (0 to 500): " + " • ".join(f"{b} ({r})" for b, r in CAT_RANGES))


def kpi_html(label, value, badge_cat, subtext):
    bg = CAT_COLORS.get(badge_cat, "#94a3b8")
    return f"""
    <div class="kpi-card" style="border-top: 3px solid {bg};">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}<span class="cat-pill" style="background:{bg};">{badge_cat}</span></div>
        <div class="kpi-sub">{subtext}</div>
    </div>
    """


kpi_cols = st.columns(len(fc))
for col, r in zip(kpi_cols, fc.itertuples()):
    with col:
        st.markdown(
            kpi_html(
                f"{r.horizon} ({r.date:%a %d %b})",
                f"{r.aqi:.0f}",
                r.band,
                f"{r.delta:+.0f} pts • 90% CI [{r.ci_low:.0f}–{r.ci_high:.0f}]",
            ),
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 5 CONTENT TABS (EXACT CONTENT & Q&A PLANNER FROM YOUR DOCUMENT)
# ---------------------------------------------------------------------------
t1, t2, t3, t4, t5 = st.tabs(
    [
        "📈 Forecast & Plan Your Day",
        "📅 History & Seasonality",
        "🌦️ Weather & What-If",
        "🎯 How Accurate Is It",
        "ℹ️ About & Methodology",
    ]
)

# ==========================================
# TAB 1: FORECAST + "PLAN YOUR DAY" Q&A
# ==========================================
with t1:
    past = aqi_full[aqi_full.index >= origin - pd.Timedelta(days=45)]
    x_fc = [origin] + list(fc["date"])
    y_fc = [now] + list(fc["aqi"])
    y_hi = [now] + list(fc["ci_high"])
    y_lo = [now] + list(fc["ci_low"])
    fc_colors = [CAT_COLORS[now_band]] + list(fc["color"])

    col_chart, col_gauge = st.columns([2.4, 1])

    with col_chart:
        fig = go.Figure()
        if show_bands:
            add_aqi_bands(fig, y_max=max(float(past.max()), float(fc["ci_high"].max())) + 25)

        fig.add_trace(go.Scatter(x=x_fc, y=y_hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=x_fc,
                y=y_lo,
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.14)",
                name="Typical 90% Error Range",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=past.index,
                y=past.values,
                mode="lines+markers",
                name="Observed (Last 45 Days)",
                line=dict(color="#38bdf8", width=2.6),
                marker=dict(size=4, color="#e0f2fe"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_fc,
                y=y_fc,
                mode="lines+markers",
                name="V2-IMD Forecast (ΔAQI)",
                line=dict(color="#f97316", width=3, dash="dash"),
                marker=dict(size=9, color=fc_colors, line=dict(width=1.5, color="#0f172a")),
            )
        )
        fig.update_layout(
            title="Mumbai AQI: Recent 45-Day Trend & Multi-Horizon Forecast",
            xaxis_title="Date",
            yaxis_title="CPCB AQI",
            hovermode="x unified",
        )
        st.plotly_chart(style_plotly(fig, height=420), use_container_width=True)

    with col_gauge:
        next_row = fc.iloc[0]
        gauge_color = next_row["color"]
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=float(next_row["aqi"]),
                delta={"reference": now, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#22c55e"}},
                title={
                    "text": f"Next-Day AQI ({next_row['horizon']})<br><span style='font-size:0.8em;color:{gauge_color}'>{next_row['band']}</span>"
                },
                gauge={
                    "axis": {"range": [0, 300], "tickcolor": "#94a3b8"},
                    "bar": {"color": gauge_color},
                    "bgcolor": "rgba(15, 23, 42, 0.8)",
                    "steps": [
                        {"range": [0, 50], "color": "rgba(34, 197, 94, 0.22)"},
                        {"range": [50, 100], "color": "rgba(132, 204, 22, 0.22)"},
                        {"range": [100, 200], "color": "rgba(250, 204, 21, 0.22)"},
                        {"range": [200, 300], "color": "rgba(249, 115, 22, 0.25)"},
                    ],
                },
            )
        )
        st.plotly_chart(style_plotly(fig_g, height=320), use_container_width=True)
        st.info(f"**Next-Day Guidance ({next_row['band']}):** {ADVICE[band_idx(next_row['aqi'])][1]}")

    # --- INTERACTIVE Q&A: PLAN YOUR DAY (EXACT LOGIC FROM YOUR DOCUMENT) ---
    st.subheader("Plan your day")
    days = {f"{d:%a %d %b} ({h})": n for n, (d, h) in enumerate(zip(fc["date"], fc["horizon"]))}
    pick = st.radio("Which day?", list(days), horizontal=True)
    who = st.radio(
        "Who is going out?",
        ["Healthy adult", "Child, older person, or asthma/heart/lung patient"],
        horizontal=True,
    )
    what = st.radio(
        "What will you do?",
        ["Walk or commute", "Run, sport or hard work"],
        horizontal=True,
    )

    r_pick = fc.iloc[days[pick]]
    i_band = band_idx(r_pick["aqi"])
    sensitive = who != "Healthy adult"
    hard = what != "Walk or commute"

    table = {
        (False, False): [0, 0, 0, 1, 2, 2],
        (False, True): [0, 0, 1, 2, 2, 2],
        (True, False): [0, 0, 1, 2, 2, 2],
        (True, True): [0, 1, 2, 2, 2, 2],
    }
    level = table[(sensitive, hard)][i_band]
    box = [st.success, st.warning, st.error][level]
    verdict = ["Go ahead", "Go, but take it easy", "Better to postpone or stay indoors"][level]

    box(
        f"### {verdict}\n"
        f"Expected AQI **{r_pick['aqi']:.0f} ({BANDS[i_band]})** on **{r_pick['date']:%a %d %b}**. "
        f"{ADVICE[i_band][1 if sensitive else 0]}"
    )
    st.write(
        f"The actual value will usually fall between **{r_pick['ci_low']:.0f} and {r_pick['ci_high']:.0f}** "
        f"(±{r_pick['err']:.0f} AQI points, 90% split-conformal range)."
    )
    if r_pick["date"].date() < pd.Timestamp.now(tz="Asia/Kolkata").date():
        st.caption("This date has already passed. Upload newer readings in the sidebar to plan ahead.")
    st.caption("A simple guide based on the forecast CPCB band, not medical advice.")

    # Schedule table + download button
    st.subheader("Forecast Schedule & Conformal Uncertainty")
    out = fc[["date", "horizon", "aqi", "delta", "ci_low", "ci_high", "band", "err"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.columns = ["Date", "Horizon", "Forecast AQI", "Change vs Latest", "90% CI Low", "90% CI High", "Category", "±Error"]

    def highlight_cat(val):
        c = CAT_COLORS.get(val, "#94a3b8")
        return f"background-color: {c}; color: #0f172a; font-weight: 700;"

    st.dataframe(out.style.map(highlight_cat, subset=["Category"]), use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Forecast CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name="mumbai_aqi_forecast.csv",
        mime="text/csv",
    )

# ==========================================
# TAB 2: HISTORY & SEASONALITY
# ==========================================
with t2:
    st.subheader("Mumbai Long-Term Air Quality Patterns (2015–2026)")
    df_h = pd.DataFrame(
        {
            "date": aqi_full.index,
            "aqi": aqi_full.values,
            "year": aqi_full.index.year,
            "month": aqi_full.index.month,
            "band": [aqi_to_cat(v) for v in aqi_full.values],
        }
    )

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = df_h.groupby("month")["aqi"].mean().reset_index()
    monthly["month_name"] = monthly["month"].apply(lambda m: month_names[m - 1])
    monthly["color"] = monthly["aqi"].apply(lambda v: CAT_COLORS[aqi_to_cat(v)])

    yearly = df_h.groupby("year")["aqi"].mean().reset_index()

    h1, h2 = st.columns(2)
    with h1:
        fig_m = go.Figure(
            go.Bar(
                x=monthly["month_name"],
                y=monthly["aqi"].round(1),
                marker_color=monthly["color"],
                text=monthly["aqi"].round(0).astype(int),
                textposition="outside",
            )
        )
        fig_m.update_layout(title="Average AQI by Month (Monsoon Clean vs. Winter Peak)", yaxis_title="Mean AQI")
        st.plotly_chart(style_plotly(fig_m, height=380), use_container_width=True)

    with h2:
        fig_y = go.Figure(
            go.Scatter(
                x=yearly["year"],
                y=yearly["aqi"].round(1),
                mode="lines+markers+text",
                text=yearly["aqi"].round(0).astype(int),
                textposition="top center",
                line=dict(color="#38bdf8", width=3),
                marker=dict(size=9, color="#f8fafc"),
            )
        )
        fig_y.update_layout(title="Yearly Mean AQI (Post-2023 Distribution Shift)", xaxis_title="Year", yaxis_title="Mean AQI")
        st.plotly_chart(style_plotly(fig_y, height=380), use_container_width=True)

    b1, b2 = st.columns(2)
    with b1:
        piv_hm = df_h.pivot_table(index="year", columns="month", values="aqi", aggfunc="mean")
        piv_hm.columns = [month_names[m - 1] for m in piv_hm.columns]
        fig_hm = px.imshow(
            piv_hm.round(0),
            text_auto=True,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            title="Year × Month Mean AQI Heatmap",
        )
        st.plotly_chart(style_plotly(fig_hm, height=420), use_container_width=True)

    with b2:
        share = pd.crosstab(df_h["year"], df_h["band"], normalize="index") * 100
        share = share[[b for b in BANDS if b in share.columns]]
        fig_sh = px.bar(
            share.round(1),
            color_discrete_map=CAT_COLORS,
            title="Annual CPCB Category Composition (% of Days)",
            labels={"value": "% of Days", "year": "Year"},
        )
        st.plotly_chart(style_plotly(fig_sh, height=420), use_container_width=True)

# ==========================================
# TAB 3: WEATHER AND WHAT-IF
# ==========================================
with t3:
    st.subheader("Meteorological Sensitivity & What-If Scenario Simulator")
    c1, c2, c3 = st.columns(3)
    dw = c1.slider("Wind speed shift (km/h)", -8.0, 15.0, 0.0, 0.5)
    dr = c2.slider("24h rainfall shift (mm)", 0.0, 50.0, 0.0, 2.0)
    dh = c3.slider("Humidity shift (%)", -20.0, 20.0, 0.0, 2.0)

    override = {
        "wind_speed_mean": max(0.0, float(base_wx.get("wind_speed_mean", 10.0)) + dw),
        "wind_speed_10m_max": max(0.0, float(base_wx.get("wind_speed_10m_max", 16.0)) + dw),
        "precipitation_sum": float(base_wx.get("precipitation_sum", 0.0)) + dr,
        "rain_3d_sum": float(base_wx.get("rain_3d_sum", 0.0)) + dr,
        "humidity_mean": float(np.clip(float(base_wx.get("humidity_mean", 70.0)) + dh, 0.0, 100.0)),
    }
    scen_fc = run_forecast(override)

    fig_s = go.Figure()
    if show_bands:
        add_aqi_bands(fig_s, y_max=max(float(fc["aqi"].max()), float(scen_fc["aqi"].max())) + 30)
    fig_s.add_trace(
        go.Scatter(
            x=fc["date"],
            y=fc["aqi"],
            mode="lines+markers",
            name="Baseline Forecast",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=8),
        )
    )
    fig_s.add_trace(
        go.Scatter(
            x=scen_fc["date"],
            y=scen_fc["aqi"],
            mode="lines+markers",
            name="What-If Weather Scenario",
            line=dict(color="#f97316", width=3, dash="dash"),
            marker=dict(size=9),
        )
    )
    fig_s.update_layout(
        title="Baseline vs. Simulated Weather Scenario Across Forecast Horizons",
        xaxis_title="Forecast Date",
        yaxis_title="Predicted AQI",
        hovermode="x unified",
    )
    st.plotly_chart(style_plotly(fig_s, height=380), use_container_width=True)

    w_left, w_right = st.columns(2)
    corr_df = art.get("corr_summary", pd.DataFrame()) if art else pd.DataFrame()
    if not corr_df.empty and {"Feature", "Raw_Correlation", "Deseasonalized_Anomaly_r"}.issubset(corr_df.columns):
        with w_left:
            corr_sorted = corr_df.sort_values("Raw_Correlation")
            fig_cr = go.Figure()
            fig_cr.add_trace(
                go.Bar(
                    y=corr_sorted["Feature"],
                    x=corr_sorted["Raw_Correlation"],
                    name="Raw Seasonal r",
                    orientation="h",
                    marker_color="#f97316",
                )
            )
            fig_cr.add_trace(
                go.Bar(
                    y=corr_sorted["Feature"],
                    x=corr_sorted["Deseasonalized_Anomaly_r"],
                    name="Deseasonalized Daily Anomaly r",
                    orientation="h",
                    marker_color="#22c55e",
                )
            )
            fig_cr.update_layout(
                title="IMD + ERA5 Weather Drivers: Seasonal vs. Daily Anomaly Effect",
                xaxis_title="Correlation (r) with CPCB AQI",
                barmode="group",
            )
            st.plotly_chart(style_plotly(fig_cr, height=380), use_container_width=True)

    with w_right:
        st.markdown("#### Live Open-Meteo 7-Day Weather Reference (Mumbai)")
        wx_7d = load_open_meteo()
        if wx_7d is not None:
            st.dataframe(wx_7d, use_container_width=True, hide_index=True)
        else:
            st.info("External Open-Meteo weather feed is offline in this environment; cached IMD/ERA5 baseline state is active.")

# ==========================================
# TAB 4: HOW ACCURATE IS IT
# ==========================================
with t4:
    st.subheader(f"Untouched Holdout Benchmarks & Error Diagnostics ({meta.get('test_period', '2024–2026')})")

    lb = art.get("leaderboard", pd.DataFrame()).copy() if art else pd.DataFrame()
    if not lb.empty:
        if "Category_acc" in lb.columns and "Category_Acc" not in lb.columns:
            lb["Category_Acc"] = lb["Category_acc"]
        metrics_avail = [m for m in ["MAE", "RMSE", "Skill_vs_Pers", "MAE_highAQI", "Category_Acc"] if m in lb.columns]
        col_m1, col_m2 = st.columns([1, 2])
        metric = col_m1.selectbox("Evaluation Metric", metrics_avail, index=0)
        lower_is_better = metric in ["MAE", "RMSE", "MAE_highAQI"]

        c_left, c_right = st.columns(2)
        with c_left:
            fig_bar = px.bar(
                lb,
                x="Horizon",
                y=metric,
                color="Model",
                barmode="group",
                color_discrete_map=MODEL_COLORS,
                title=f"Test {metric} by Model & Horizon ({'Lower' if lower_is_better else 'Higher'} is Better)",
            )
            fig_bar.update_xaxes(type="category", title="Forecast Horizon (Days Ahead)")
            st.plotly_chart(style_plotly(fig_bar, height=400), use_container_width=True)

        with c_right:
            fig_line = px.line(
                lb,
                x="Horizon",
                y=metric,
                color="Model",
                markers=True,
                color_discrete_map=MODEL_COLORS,
                title=f"{metric} Progression Across Horizons",
            )
            fig_line.update_traces(line=dict(width=2.5), marker=dict(size=7))
            fig_line.update_xaxes(title="Days Ahead", tickvals=H)
            st.plotly_chart(style_plotly(fig_line, height=400), use_container_width=True)

        st.markdown("#### Detailed Comparison Matrix (Best per Horizon Highlighted)")
        piv = lb.pivot(index="Model", columns="Horizon", values=metric).round(3)
        piv.columns = [f"+{c}d" for c in piv.columns]
        styled_piv = (
            piv.style.highlight_min(axis=0, color="#14532d")
            if lower_is_better
            else piv.style.highlight_max(axis=0, color="#14532d")
        )
        st.dataframe(styled_piv.format("{:.3f}"), use_container_width=True)

    # Interactive Test-Set Explorer
    te = art.get("test_explorer", {}) if art else {}
    if te:
        st.divider()
        st.subheader("Interactive Test-Set Explorer & CPCB Band Confusion Matrix")
        avail_h = sorted(te.keys())
        sample_preds = list(te[avail_h[0]].get("preds", {}).keys())
        default_m = next((m for m in ["V2 Ridge", "Hybrid", "BiGRU (5-seed mean)", "LSTM (5-seed mean)"] if m in sample_preds), sample_preds[0])

        col_a, col_b, col_c = st.columns(3)
        h_sel = col_a.selectbox("Forecast Horizon (Days Ahead)", avail_h, index=0)
        m_sel = col_b.selectbox("Model to Inspect", sample_preds, index=sample_preds.index(default_m))
        n_days = col_c.slider("Recent Test Days Window", min_value=60, max_value=365, value=150)

        ex_h = te[h_sel]
        y_full = np.array(ex_h["y_true"], dtype=float)
        p_full = np.array(ex_h["preds"][m_sel], dtype=float)
        b_full = np.array(ex_h["preds"].get("Persistence", p_full), dtype=float)
        dt_full = pd.to_datetime(ex_h["dates"])

        mae_m = float(np.mean(np.abs(y_full - p_full)))
        mae_b = float(np.mean(np.abs(y_full - b_full)))
        rmse_m = float(np.sqrt(np.mean((y_full - p_full) ** 2)))
        gain_pct = 100.0 * (mae_b - mae_m) / max(mae_b, 1e-8)
        cat_acc = 100.0 * float(np.mean([band_idx(y) == band_idx(p) for y, p in zip(y_full, p_full)]))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{m_sel} MAE (+{h_sel}d)", f"{mae_m:.2f}", delta=f"{mae_m - mae_b:+.2f} vs Persistence", delta_color="inverse")
        k2.metric(f"{m_sel} RMSE", f"{rmse_m:.2f}")
        k3.metric("Gain vs Persistence", f"{gain_pct:+.1f}%")
        k4.metric("CPCB Category Accuracy", f"{cat_acc:.1f}%")

        idx_sl = dt_full[-n_days:]
        fig_test = go.Figure()
        if show_bands:
            add_aqi_bands(fig_test, y_max=float(np.max(y_full[-n_days:])) + 25)
        fig_test.add_trace(go.Scatter(x=idx_sl, y=y_full[-n_days:], name="Actual AQI", line=dict(color="#f8fafc", width=2.4)))
        fig_test.add_trace(
            go.Scatter(x=idx_sl, y=b_full[-n_days:], name="Persistence Baseline", line=dict(color="#64748b", width=1.6, dash="dot"))
        )
        fig_test.add_trace(
            go.Scatter(x=idx_sl, y=p_full[-n_days:], name=m_sel, line=dict(color=MODEL_COLORS.get(m_sel, "#f97316"), width=2.4))
        )
        fig_test.update_layout(
            title=f"+{h_sel}-Day Forecast vs Actual (Last {n_days} Test Days)",
            xaxis_title="Forecast Origin Date",
            yaxis_title="CPCB AQI",
            hovermode="x unified",
        )
        st.plotly_chart(style_plotly(fig_test, height=400), use_container_width=True)

        d_left, d_right = st.columns(2)
        with d_left:
            cm = pd.crosstab(
                pd.Series([BANDS[band_idx(v)] for v in y_full], name="Actual (CPCB)"),
                pd.Series([BANDS[band_idx(v)] for v in p_full], name="Predicted"),
            )
            st.markdown(f"**CPCB Category Confusion Matrix (+{h_sel}d • {m_sel})**")
            st.dataframe(cm, use_container_width=True)

        with d_right:
            shap_df = art.get("shap_summary", pd.DataFrame()) if art else pd.DataFrame()
            if not shap_df.empty and {"Feature", "Mean_Abs_SHAP"}.issubset(shap_df.columns):
                top_shap = shap_df.sort_values("Mean_Abs_SHAP", ascending=True).tail(10)
                fig_sh = px.bar(
                    top_shap,
                    x="Mean_Abs_SHAP",
                    y="Feature",
                    orientation="h",
                    title="Top Feature Impact (Mean |SHAP| — V2-IMD Ridge)",
                    color_discrete_sequence=["#38bdf8"],
                )
                st.plotly_chart(style_plotly(fig_sh, height=340), use_container_width=True)

# ==========================================
# TAB 5: ABOUT & METHODOLOGY
# ==========================================
with t5:
    st.subheader("System Architecture, Data Provenance & Statistical Rigor")
    st.markdown(
        """
- **Multi-Source Data Provenance:** Combines official CPCB daily Mumbai AQI (2015–2026) with surface meteorological observations from **IMD Santacruz (43003)**, **IMD Colaba (43057)**, and **IMD Autographic Pressure**, using pre-validation calibrated ERA5 reanalysis only to fill remaining gaps[cite: 1, 2, 3, 4].
- **Leak-Free ΔAQI Framing:** Targets are never interpolated (`y_true` remains strictly raw). Models predict net change **ΔAQI = AQI(t + h) − AQI(t)** anchored to today's observed AQI, eliminating bias from Mumbai's post-2023 downward baseline shift[cite: 7, 8].
- **Purged Chronological Validation:** Evaluated on an untouched 2024–2026 holdout split with horizon-aware purge gaps, **14-day block-bootstrap** confidence intervals ($B = 2,000$), and **90% split-conformal prediction intervals**[cite: 8, 12, 13].
- **Medical Disclaimer:** CPCB guidance and the *"Plan your day"* tool provide informational air-quality context only and do not constitute medical advice[cite: 28].
        """
    )

    boot_df = art.get("bootstrap_df", pd.DataFrame()) if art else pd.DataFrame()
    if not boot_df.empty and "Block" in boot_df.columns:
        st.markdown("#### 14-Day Moving-Block Bootstrap Significance Table (B = 2,000)")
        st.dataframe(boot_df[boot_df["Block"] == 14].drop(columns=["Block"]), use_container_width=True, hide_index=True)
