from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="Mumbai AQI Intelligence",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 1. DESIGN TOKENS & CALM ENTERPRISE THEME
# ---------------------------------------------------------------------------
BANDS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
BAND_RANGES = ["0–50", "51–100", "101–200", "201–300", "301–400", "401–500"]
COLORS = ["#2E9E5B", "#8DB83A", "#E5B300", "#E8751A", "#D13B32", "#7F1D1D"]
EDGES = [50, 100, 200, 300, 400]
ADVICE = [
    "Unrestricted outdoor activity; baseline air quality.",
    "Normal outdoor activity; minor discomfort possible for highly sensitive individuals.",
    "Sensitive groups should limit prolonged outdoor exertion; monitor symptoms.",
    "Reduce prolonged or heavy outdoor exertion; sensitive groups should stay indoors.",
    "Avoid outdoor physical exertion; use well-fitted filtration if outdoors.",
    "Remain indoors and keep indoor air clean; seek medical care if symptomatic.",
]
CAT_COLOR_MAP = dict(zip(BANDS, COLORS))

MODEL_COLORS = {
    "V2 Ridge": "#38BDF8",
    "V2+Lockdown Ridge": "#0EA5E9",
    "V1 Ridge": "#2E9E5B",
    "Hybrid": "#D49642",
    "LSTM (5-seed mean)": "#A855F7",
    "BiGRU (5-seed mean)": "#EC4899",
    "GRU (5-seed mean)": "#14B8A6",
    "Conv1D-GRU (5-seed mean)": "#E5B300",
    "V2 LightGBM": "#8DB83A",
    "V2 XGBoost": "#FB7185",
    "Persistence": "#94A3B8",
    "Damped persistence": "#64748B",
    "Climatology": "#CBD5E1",
}

st.markdown(
    """
    <style>
    :root {
        --bg-canvas: #0B1120;
        --bg-card: #111827;
        --bg-control: #172033;
        --text-primary: #F1F5F9;
        --text-muted: #94A3B8;
        --accent-sky: #38BDF8;
        --accent-gold: #D49642;
        --border-subtle: rgba(148, 163, 184, 0.16);
    }
    .stApp {
        background-color: var(--bg-canvas);
        color: var(--text-primary);
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.25rem;
        max-width: 1320px;
    }
    section[data-testid="stSidebar"] {
        background-color: #090E1A;
        border-right: 1px solid var(--border-subtle);
    }
    .sys-header {
        background-color: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1.15rem 1.5rem;
        margin-bottom: 1rem;
    }
    .sys-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
        letter-spacing: -0.015em;
    }
    .sys-subtitle {
        font-size: 0.9rem;
        color: var(--text-muted);
        margin: 0.25rem 0 0 0;
    }
    .kpi-box {
        background-color: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
    }
    .kpi-num {
        font-size: 1.55rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0.2rem 0;
    }
    .kpi-meta {
        font-size: 0.8rem;
        color: var(--text-muted);
    }
    .section-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .section-heading {
        font-size: 1rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0 0 0.65rem 0;
    }
    .scale-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.32rem 0;
        font-size: 0.82rem;
        color: #CBD5E1;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    }
    .scale-row:last-child {
        border-bottom: none;
    }
    .dot {
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 50%;
        margin-right: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE = Path(__file__).resolve().parent


def band_idx(val: float) -> int:
    return int(np.clip(np.digitize(round(float(val)), EDGES, right=True), 0, len(BANDS) - 1))


def aqi_to_cat(val: float) -> str:
    return BANDS[band_idx(val)]


def apply_chart_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=16, r=16, t=42, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.16)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.16)"),
    )
    return fig


def add_cpcb_zones(fig: go.Figure, show_zones: bool) -> go.Figure:
    if not show_zones:
        return fig
    zones = [(0, 50, "#2E9E5B"), (50, 100, "#8DB83A"), (100, 200, "#E5B300"), (200, 300, "#E8751A")]
    for y0, y1, col in zones:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=col, opacity=0.05, line_width=0)
    return fig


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
            df = df.dropna(subset=[date_col]).sort_values(date_col).drop_duplicates(subset=[date_col]).set_index(date_col)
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

# Build working AQI series from artifacts or CSV
if art is not None and "recent_history" in art:
    rh = art["recent_history"].copy()
    rh["date"] = pd.to_datetime(rh["date"])
    aqi_raw = rh.dropna(subset=["aqi"]).sort_values("date").set_index("date")["aqi"].astype(float)
    if hist_df is not None and "aqi" in hist_df.columns:
        aqi_raw = hist_df["aqi"].dropna().astype(float).combine_first(aqi_raw).sort_index()
    meta = art.get("meta", {})
    horizons = meta.get("horizons", [1, 2, 3, 5, 7])
    v2_cols = meta.get("v2_cols", [])
    live_models = art.get("live_ridge_models") or art.get("live_models") or {}
    base_wx = dict(art.get("latest_row", {}))
elif hist_df is not None and "aqi" in hist_df.columns:
    aqi_raw = hist_df["aqi"].dropna().astype(float)
    meta = {"test_period": "2024–2026", "n_test_days": 746}
    horizons = [1, 2, 3, 5, 7]
    v2_cols = []
    live_models = {}
    base_wx = {}
else:
    st.error("Place `aqi_v3_artifacts.joblib` or a Mumbai AQI CSV next to `app.py` to initialize live data.")
    st.stop()

# ---------------------------------------------------------------------------
# 2. CONSISTENT LEFT SIDEBAR RAIL
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Mumbai AQI Intelligence")
    st.caption("CPCB + IMD (43003 & 43057) • ΔAQI Pipeline")

    page = st.radio(
        "Navigation",
        [
            "Live Forecast",
            "Scenario & Weather",
            "Model Benchmarks",
            "Test-Set Explorer",
            "Historical Seasonality",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    show_zones = st.toggle("Show CPCB AQI Color Zones", value=True)

    st.markdown("#### CPCB AQI Scale")
    for label, rng, col in zip(BANDS, BAND_RANGES, COLORS):
        st.markdown(
            f'<div class="scale-row"><span><span class="dot" style="background:{col};"></span>{label}</span><span>{rng}</span></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    up_csv = st.file_uploader("Upload newer CPCB readings (date, aqi)", type="csv")
    st.caption("Format: YYYY-MM-DD in `date` column.")

if up_csv is not None:
    try:
        extra = pd.read_csv(up_csv)
        extra["date"] = pd.to_datetime(extra["date"], format="%Y-%m-%d")
        extra_s = extra.dropna(subset=["date", "aqi"]).set_index("date")["aqi"].astype(float)
        aqi_raw = extra_s.combine_first(aqi_raw).sort_index()
    except Exception:
        st.sidebar.warning("Could not parse uploaded CSV; expected columns `date` and `aqi`.")

# ---------------------------------------------------------------------------
# 3. CAUSAL FORECAST ENGINE
# ---------------------------------------------------------------------------
origin_dt = aqi_raw.index[-1]
aqi_today = float(aqi_raw.iloc[-1])
lag_window = aqi_raw.reindex(pd.date_range(origin_dt - pd.Timedelta(days=13), origin_dt)).ffill().bfill()


def run_forecast(wx_override: dict | None = None) -> pd.DataFrame:
    wx = dict(base_wx)
    if wx_override:
        wx.update(wx_override)

    rows = []
    for h in horizons:
        t_date = origin_dt + pd.Timedelta(days=h)
        doy = t_date.dayofyear
        feat = {
            "aqi_today": aqi_today,
            "lag1": float(lag_window.iloc[-2]),
            "lag2": float(lag_window.iloc[-3]),
            "lag6": float(lag_window.iloc[-7]),
            "avg3": float(lag_window.tail(3).mean()),
            "avg7": float(lag_window.tail(7).mean()),
            "std7": float(lag_window.tail(7).std()),
            "diff1": float(aqi_today - lag_window.iloc[-2]),
            "diff7": float(aqi_today - lag_window.iloc[-8]),
            "sin_doy": float(np.sin(2 * np.pi * doy / 365.25)),
            "cos_doy": float(np.cos(2 * np.pi * doy / 365.25)),
            "dow": float(t_date.dayofweek),
        }
        for c in v2_cols:
            feat.setdefault(c, float(pd.to_numeric(wx.get(c, 0.0), errors="coerce") or 0.0))

        delta_pred = 0.0
        m = live_models.get(h) if isinstance(live_models, dict) else None
        if m is not None and v2_cols:
            X_df = pd.DataFrame([[feat[c] for c in v2_cols]], columns=v2_cols).apply(pd.to_numeric, errors="coerce").fillna(0.0)
            delta_pred = float(m.predict(X_df)[0])

        pred_val = float(np.clip(aqi_today + delta_pred, 0.0, 500.0))
        hw = 20.0
        if art is not None and "test_explorer" in art and h in art["test_explorer"]:
            e = art["test_explorer"][h]
            if "V2 Ridge" in e.get("preds", {}):
                hw = float(np.quantile(np.abs(np.array(e["y_true"]) - np.array(e["preds"]["V2 Ridge"])), 0.9))

        b_idx = band_idx(pred_val)
        rows.append(
            {
                "Horizon": f"+{h}d",
                "Date": t_date,
                "Day": t_date.strftime("%a %d %b"),
                "Forecast_AQI": round(pred_val, 1),
                "Delta": round(pred_val - aqi_today, 1),
                "CI_Low": round(max(0.0, pred_val - hw), 1),
                "CI_High": round(min(500.0, pred_val + hw), 1),
                "Band": BANDS[b_idx],
                "Color": COLORS[b_idx],
                "Advice": ADVICE[b_idx],
            }
        )
    return pd.DataFrame(rows)


fc_df = run_forecast()
d1 = fc_df.iloc[0]
d7 = fc_df.iloc[-1]
b_now = band_idx(aqi_today)

# ---------------------------------------------------------------------------
# 4. UNIFORM TOP HEADER & KPI STRIP (SHARED ACROSS ALL PAGES)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="sys-header">
        <div class="sys-title">Historical Data-Based AQI Prediction &amp; Forecasting System</div>
        <div class="sys-subtitle">Mumbai Daily Air Quality (2015–2026) • Multi-Horizon ΔAQI Modeling &amp; Meteorological Fusion</div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    f'<div class="kpi-box"><div class="kpi-label">Latest Observed ({origin_dt:%Y-%m-%d})</div>'
    f'<div class="kpi-num">{aqi_today:.0f}</div>'
    f'<div class="kpi-meta"><span class="dot" style="background:{COLORS[b_now]};"></span>{BANDS[b_now]}</div></div>',
    unsafe_allow_html=True,
)
k2.markdown(
    f'<div class="kpi-box"><div class="kpi-label">Next-Day ({d1["Date"]:%Y-%m-%d})</div>'
    f'<div class="kpi-num">{d1["Forecast_AQI"]:.0f}</div>'
    f'<div class="kpi-meta">{d1["Delta"]:+.0f} vs latest • {d1["Band"]}</div></div>',
    unsafe_allow_html=True,
)
k3.markdown(
    f'<div class="kpi-box"><div class="kpi-label">+7 Day ({d7["Date"]:%Y-%m-%d})</div>'
    f'<div class="kpi-num">{d7["Forecast_AQI"]:.0f}</div>'
    f'<div class="kpi-meta">{d7["Delta"]:+.0f} vs latest • {d7["Band"]}</div></div>',
    unsafe_allow_html=True,
)
k4.markdown(
    f'<div class="kpi-box"><div class="kpi-label">90% Interval (+7d)</div>'
    f'<div class="kpi-num">{d7["CI_Low"]:.0f}–{d7["CI_High"]:.0f}</div>'
    f'<div class="kpi-meta">Split-conformal range • {d7["Band"]}</div></div>',
    unsafe_allow_html=True,
)

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 5. PAGE VIEWS
# ---------------------------------------------------------------------------
if page == "Live Forecast":
    st.markdown('<div class="section-card"><div class="section-heading">Recent Trend &amp; Multi-Horizon Forecast</div>', unsafe_allow_html=True)
    hist_tail = aqi_raw[aqi_raw.index >= origin_dt - pd.Timedelta(days=35)]
    x_fc = [origin_dt] + list(fc_df["Date"])
    y_fc = [aqi_today] + list(fc_df["Forecast_AQI"])
    y_hi = [aqi_today] + list(fc_df["CI_High"])
    y_lo = [aqi_today] + list(fc_df["CI_Low"])

    fig = go.Figure()
    add_cpcb_zones(fig, show_zones)
    fig.add_trace(go.Scatter(x=x_fc, y=y_hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x_fc, y=y_lo, line=dict(width=0), fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.14)", name="90% Interval",
        )
    )
    fig.add_trace(go.Scatter(x=hist_tail.index, y=hist_tail.values, name="Observed AQI", line=dict(color="#94A3B8", width=2.2)))
    fig.add_trace(
        go.Scatter(
            x=x_fc, y=y_fc, name="Forecast AQI",
            line=dict(color="#38BDF8", width=3, dash="dash"),
            mode="lines+markers", marker=dict(size=7, color="#D49642"),
        )
    )
    st.plotly_chart(apply_chart_theme(fig, height=370), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<div class="section-card"><div class="section-heading">Horizon Schedule &amp; Uncertainty</div>', unsafe_allow_html=True)
        tbl = fc_df[["Horizon", "Day", "Forecast_AQI", "Delta", "CI_Low", "CI_High", "Band"]].copy()
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Forecast CSV",
            data=tbl.to_csv(index=False).encode("utf-8"),
            file_name="mumbai_aqi_forecast.csv",
            mime="text/csv",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card"><div class="section-heading">CPCB Guidance by Horizon</div>', unsafe_allow_html=True)
        for _, r in fc_df.iloc[[0, -1]].iterrows():
            st.markdown(
                f'<div class="scale-row"><strong>{r["Horizon"]} ({r["Day"]}) • {r["Forecast_AQI"]:.0f} ({r["Band"]})</strong></div>'
                f'<p style="color:#CBD5E1;font-size:0.86rem;margin:0.35rem 0 0.85rem 0;">{r["Advice"]}</p>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

elif page == "Scenario & Weather":
    st.markdown('<div class="section-card"><div class="section-heading">Input Sensitivity &amp; Weather Context</div>', unsafe_allow_html=True)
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
    scen_df = run_forecast(override)

    fig_s = go.Figure()
    add_cpcb_zones(fig_s, show_zones)
    fig_s.add_trace(
        go.Scatter(
            x=fc_df["Day"], y=fc_df["Forecast_AQI"],
            mode="lines+markers", name="Baseline Forecast",
            line=dict(color="#38BDF8", width=2.8), marker=dict(size=7),
        )
    )
    fig_s.add_trace(
        go.Scatter(
            x=scen_df["Day"], y=scen_df["Forecast_AQI"],
            mode="lines+markers", name="Scenario Forecast",
            line=dict(color="#D49642", width=2.8, dash="dash"), marker=dict(size=8),
        )
    )
    fig_s.update_layout(xaxis_title="Forecast Horizon", yaxis_title="Predicted AQI", hovermode="x unified")
    st.plotly_chart(apply_chart_theme(fig_s, height=350), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    w_left, w_right = st.columns([1.25, 1])
    with w_left:
        st.markdown('<div class="section-card"><div class="section-heading">IMD + ERA5 Driver Correlations</div>', unsafe_allow_html=True)
        corr_df = art.get("corr_summary", pd.DataFrame()) if art else pd.DataFrame()
        if not corr_df.empty and {"Feature", "Raw_Correlation", "Deseasonalized_Anomaly_r"}.issubset(corr_df.columns):
            corr_sorted = corr_df.sort_values("Raw_Correlation")
            fig_cr = go.Figure()
            fig_cr.add_trace(
                go.Bar(
                    y=corr_sorted["Feature"], x=corr_sorted["Raw_Correlation"],
                    name="Raw Seasonal r", orientation="h", marker_color="#D49642",
                )
            )
            fig_cr.add_trace(
                go.Bar(
                    y=corr_sorted["Feature"], x=corr_sorted["Deseasonalized_Anomaly_r"],
                    name="Deseasonalized Anomaly r", orientation="h", marker_color="#2E9E5B",
                )
            )
            fig_cr.update_layout(xaxis_title="Correlation (r) with CPCB AQI", barmode="group")
            st.plotly_chart(apply_chart_theme(fig_cr, height=340), use_container_width=True)
        else:
            st.caption("Driver correlation summary not present in loaded artifact.")
        st.markdown("</div>", unsafe_allow_html=True)

    with w_right:
        st.markdown('<div class="section-card"><div class="section-heading">Open-Meteo 7-Day Weather Reference (Mumbai)</div>', unsafe_allow_html=True)
        wx_7d = load_open_meteo()
        if wx_7d is not None:
            st.dataframe(wx_7d, use_container_width=True, hide_index=True)
        else:
            st.caption("External weather feed unavailable in current session.")
        st.markdown("</div>", unsafe_allow_html=True)

elif page == "Model Benchmarks":
    st.markdown('<div class="section-card"><div class="section-heading">Holdout Model Benchmarks</div>', unsafe_allow_html=True)
    lb = art.get("leaderboard", pd.DataFrame()).copy() if art else pd.DataFrame()
    if not lb.empty:
        if "Category_acc" in lb.columns and "Category_Acc" not in lb.columns:
            lb["Category_Acc"] = lb["Category_acc"]
        metrics = [m for m in ["MAE", "RMSE", "Skill_vs_Pers", "MAE_highAQI", "Category_Acc"] if m in lb.columns]
        m_sel = st.selectbox("Metric", metrics, index=0)
        lower_is_better = m_sel in ["MAE", "RMSE", "MAE_highAQI"]

        c_left, c_right = st.columns(2)
        with c_left:
            fig_b = px.bar(
                lb, x="Horizon", y=m_sel, color="Model", barmode="group", text_auto=".2f",
                color_discrete_map=MODEL_COLORS,
            )
            fig_b.update_xaxes(type="category", title="Forecast Horizon (Days Ahead)")
            st.plotly_chart(apply_chart_theme(fig_b, height=370), use_container_width=True)

        with c_right:
            fig_l = px.line(
                lb, x="Horizon", y=m_sel, color="Model", markers=True,
                color_discrete_map=MODEL_COLORS,
            )
            fig_l.update_traces(line=dict(width=2.4), marker=dict(size=7))
            fig_l.update_xaxes(title="Days Ahead", tickvals=horizons)
            st.plotly_chart(apply_chart_theme(fig_l, height=370), use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-heading">Horizon Comparison Matrix</div>', unsafe_allow_html=True)
        piv = lb.pivot(index="Model", columns="Horizon", values=m_sel).round(3)
        piv.columns = [f"+{c}d" for c in piv.columns]
        styled_piv = (
            piv.style.highlight_min(axis=0, color="#14532D")
            if lower_is_better
            else piv.style.highlight_max(axis=0, color="#14532D")
        )
        st.dataframe(styled_piv.format("{:.3f}"), use_container_width=True)

        boot_df = art.get("bootstrap_df", pd.DataFrame()) if art else pd.DataFrame()
        if not boot_df.empty and "Block" in boot_df.columns:
            st.markdown('<div class="section-heading" style="margin-top:1rem;">14-Day Block-Bootstrap Significance</div>', unsafe_allow_html=True)
            st.dataframe(boot_df[boot_df["Block"] == 14].drop(columns=["Block"]), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.caption("Benchmark table not present in loaded artifact.")
        st.markdown("</div>", unsafe_allow_html=True)

elif page == "Test-Set Explorer":
    st.markdown('<div class="section-card"><div class="section-heading">Holdout Trajectory &amp; Band Alignment</div>', unsafe_allow_html=True)
    te = art.get("test_explorer", {}) if art else {}
    if te:
        h_keys = sorted(te.keys())
        sample_preds = list(te[h_keys[0]].get("preds", {}).keys())
        default_m = next((m for m in ["V2 Ridge", "Hybrid", "BiGRU (5-seed mean)", "LSTM (5-seed mean)"] if m in sample_preds), sample_preds[0])

        c1, c2, c3 = st.columns(3)
        h_pick = c1.selectbox("Horizon", h_keys, format_func=lambda x: f"+{x}d")
        m_pick = c2.selectbox("Model", sample_preds, index=sample_preds.index(default_m))
        n_days = c3.slider("Recent Test Window (Days)", min_value=60, max_value=365, value=150)

        ex_h = te[h_pick]
        y_t = np.array(ex_h["y_true"], dtype=float)
        y_p = np.array(ex_h["preds"][m_pick], dtype=float)
        y_pers = np.array(ex_h["preds"].get("Persistence", y_p), dtype=float)
        dt_t = pd.to_datetime(ex_h["dates"])

        mae_m = float(np.mean(np.abs(y_t - y_p)))
        mae_b = float(np.mean(np.abs(y_t - y_pers)))
        rmse_m = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
        cat_acc = 100.0 * float(np.mean([band_idx(y) == band_idx(p) for y, p in zip(y_t, y_p)]))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"MAE (+{h_pick}d)", f"{mae_m:.2f}", delta=f"{mae_m - mae_b:+.2f} vs Persistence", delta_color="inverse")
        m2.metric("RMSE", f"{rmse_m:.2f}")
        m3.metric("Persistence MAE", f"{mae_b:.2f}")
        m4.metric("CPCB Band Accuracy", f"{cat_acc:.1f}%")

        fig_e = go.Figure()
        add_cpcb_zones(fig_e, show_zones)
        fig_e.add_trace(go.Scatter(x=dt_t[-n_days:], y=y_t[-n_days:], name="Actual", line=dict(color="#F1F5F9", width=2.2)))
        fig_e.add_trace(go.Scatter(x=dt_t[-n_days:], y=y_pers[-n_days:], name="Persistence", line=dict(color="#64748B", width=1.6, dash="dot")))
        fig_e.add_trace(go.Scatter(x=dt_t[-n_days:], y=y_p[-n_days:], name=m_pick, line=dict(color=MODEL_COLORS.get(m_pick, "#38BDF8"), width=2.2)))
        fig_e.update_layout(hovermode="x unified")
        st.plotly_chart(apply_chart_theme(fig_e, height=370), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        d_left, d_right = st.columns(2)
        with d_left:
            st.markdown('<div class="section-card"><div class="section-heading">CPCB Band Confusion Matrix</div>', unsafe_allow_html=True)
            cm = pd.crosstab(
                pd.Series([BANDS[band_idx(v)] for v in y_t], name="Actual"),
                pd.Series([BANDS[band_idx(v)] for v in y_p], name="Predicted"),
            )
            st.dataframe(cm, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with d_right:
            st.markdown('<div class="section-card"><div class="section-heading">Top Feature Impact (Mean |SHAP|)</div>', unsafe_allow_html=True)
            shap_df = art.get("shap_summary", pd.DataFrame()) if art else pd.DataFrame()
            if not shap_df.empty and {"Feature", "Mean_Abs_SHAP"}.issubset(shap_df.columns):
                top_shap = shap_df.sort_values("Mean_Abs_SHAP", ascending=True).tail(10)
                fig_sh = px.bar(top_shap, x="Mean_Abs_SHAP", y="Feature", orientation="h", color_discrete_sequence=["#38BDF8"])
                st.plotly_chart(apply_chart_theme(fig_sh, height=320), use_container_width=True)
            else:
                st.caption("SHAP feature summary not present in loaded artifact.")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.caption("Test-set predictions not present in loaded artifact.")
        st.markdown("</div>", unsafe_allow_html=True)

else:  # Historical Seasonality
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df_s = pd.DataFrame({
        "Date": aqi_raw.index,
        "Year": aqi_raw.index.year,
        "Month": aqi_raw.index.month,
        "MonthName": [month_names[m - 1] for m in aqi_raw.index.month],
        "AQI": aqi_raw.values,
        "Band": [aqi_to_cat(v) for v in aqi_raw.values],
    })

    st.markdown('<div class="section-card"><div class="section-heading">Monthly &amp; Annual Distribution</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig_m = px.box(
            df_s, x="MonthName", y="AQI",
            category_orders={"MonthName": month_names},
            color_discrete_sequence=["#38BDF8"],
        )
        fig_m.update_xaxes(title="Month")
        st.plotly_chart(apply_chart_theme(fig_m, height=360), use_container_width=True)
    with c2:
        share = pd.crosstab(df_s["Year"], df_s["Band"], normalize="index") * 100
        share = share[[b for b in BANDS if b in share.columns]]
        fig_y = px.bar(share, color_discrete_map=CAT_COLOR_MAP, labels={"value": "% of Days", "year": "Year"})
        st.plotly_chart(apply_chart_theme(fig_y, height=360), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card"><div class="section-heading">Year × Month Mean AQI &amp; Annual Trend</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        piv_hm = df_s.pivot_table(index="Year", columns="Month", values="AQI", aggfunc="mean")
        piv_hm.columns = [month_names[m - 1] for m in piv_hm.columns]
        fig_hm = px.imshow(piv_hm.round(0), text_auto=True, color_continuous_scale="YlOrRd", aspect="auto")
        st.plotly_chart(apply_chart_theme(fig_hm, height=380), use_container_width=True)
    with b2:
        yearly = df_s.groupby("Year")["AQI"].mean().reset_index()
        fig_yr = px.line(yearly, x="Year", y="AQI", markers=True, text=yearly["AQI"].round(0).astype(int), color_discrete_sequence=["#D49642"])
        fig_yr.update_traces(textposition="top center", line=dict(width=2.6), marker=dict(size=8))
        st.plotly_chart(apply_chart_theme(fig_yr, height=380), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
