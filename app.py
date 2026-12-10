from pathlib import Path
import joblib, numpy as np, pandas as pd, requests, streamlit as st
import plotly.express as px, plotly.graph_objects as go
import streamlit.components.v1 as components

st.set_page_config(page_title="Mumbai Air Quality", page_icon="🌫️", layout="wide")

# ---------- custom styling ----------
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0C4A6E 100%);
        border: 1.5px solid rgba(56, 189, 248, 0.42);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.1rem;
        text-align: center;
        box-shadow: 0 8px 24px rgba(2, 132, 199, 0.14);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 1.02rem;
        color: #7DD3FC;
        margin-top: 0.45rem;
        margin-bottom: 0;
        font-weight: 500;
    }
    .reading-highlight {
        display: inline-block;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        margin-bottom: 0.75rem;
        font-size: 1.02rem;
    }
    .plan-section-header {
        background: linear-gradient(90deg, rgba(14, 116, 144, 0.22) 0%, rgba(30, 41, 59, 0.35) 100%);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-left: 5px solid #38BDF8;
        border-radius: 12px;
        padding: 0.75rem 1.1rem;
        margin-top: 1.25rem;
        margin-bottom: 0.85rem;
    }
    .plan-section-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0;
        color: #F8FAFC;
    }
    .plan-section-sub {
        font-size: 0.88rem;
        color: #94A3B8;
        margin: 0.15rem 0 0 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE = Path(__file__).resolve().parent
BANDS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
COLORS = ["#2E9E5B", "#8DB83A", "#E5B300", "#E8751A", "#D13B32", "#7F1D1D"]
EDGES = [50, 100, 200, 300, 400]
ADVICE = [
    ("Enjoy outdoor activity.", "No special precautions."),
    ("Normal outdoor activity is fine.", "Sensitive people may feel minor breathing discomfort."),
    ("Most people can carry on; ease off if you cough or feel breathless.", "People with asthma, lung or heart disease should limit hard outdoor exercise."),
    ("Cut down long or intense outdoor exercise.", "Sensitive groups should stay indoors where possible."),
    ("Avoid outdoor exercise; consider a well-fitted N95.", "Sensitive groups should stay indoors."),
    ("Stay indoors.", "Seek medical help for breathing difficulty."),
]
NAMES = {"aqi_today": "Latest AQI", "lag1": "AQI 1 day earlier", "lag2": "AQI 2 days earlier",
         "lag6": "AQI 6 days earlier", "avg3": "3-day average", "avg7": "7-day average",
         "std7": "7-day variability", "diff1": "1-day change", "diff7": "7-day change",
         "sin_doy": "Season (sine)", "cos_doy": "Season (cosine)", "dow": "Day of week",
         "temperature_2m_mean": "Mean temperature", "temp_range": "Day-night range",
         "coast_inland_dtmin": "Colaba-Santacruz night gap", "humidity_mean": "Humidity",
         "precipitation_sum": "Rain", "rain_3d_sum": "3-day rain", "wind_speed_mean": "Mean wind",
         "wind_speed_10m_max": "Peak wind", "wind_sin": "Wind direction (east-west)",
         "wind_cos": "Wind direction (north-south)", "pressure_mean": "Pressure",
         "shortwave_radiation_sum": "Sunlight", "imd_fog_flag": "Fog"}

PAGE_TABS = [
    "Forecast",
    "History",
    "Weather and what-if",
    "How accurate is it",
    "About",
]

def select_sidebar_tab(tab_label: str):
    components.html(
        f"""
        <script>
        const target = {tab_label!r};
        const doc = window.parent.document;
        const tabs = Array.from(doc.querySelectorAll('button[data-baseweb="tab"]'));
        const match = tabs.find(el => el.innerText.trim() === target);
        if (match) {{
            match.click();
            match.scrollIntoView({{ behavior: "smooth", block: "nearest" }});
        }}
        </script>
        """,
        height=0,
        width=0,
    )

def band(v):
    return int(np.digitize(round(float(v)), EDGES, right=True))

def show(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", title_text=""))
    st.plotly_chart(fig, use_container_width=True)

@st.cache_resource
def load_art():
    return joblib.load(BASE / "aqi_v3_artifacts.joblib")

@st.cache_data
def load_csv():
    return pd.read_csv(BASE / "mumbai_aqi_v3.csv", parse_dates=["date"]).set_index("date").sort_index()

@st.cache_data(ttl=3600)
def live_weather():
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=8, params={
            "latitude": 19.076, "longitude": 72.8777, "timezone": "Asia/Kolkata", "forecast_days": 7,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"})
        r.raise_for_status()
        return pd.DataFrame(r.json()["daily"])
    except Exception:
        return None

art, data = load_art(), load_csv()
meta = art["meta"]
H, cols, models = meta["horizons"], meta["v2_cols"], art["live_models"]

# ---------- inputs ----------
with st.sidebar:
    st.header("Update readings")
    up = st.file_uploader("Newer CPCB readings (CSV with date, aqi)", type="csv")
    st.caption("Dates as YYYY-MM-DD. Weather inputs stay at the last bundled day.")

    st.divider()
    st.subheader("Pages")
    for p_name in PAGE_TABS:
        if st.button(p_name, key=f"nav_{p_name}", use_container_width=True):
            st.session_state["active_sidebar_tab"] = p_name

aqi = data["aqi"].dropna()
if up is not None:
    try:
        new = pd.read_csv(up)
        new["date"] = pd.to_datetime(new["date"], format="%Y-%m-%d")
        new = new.dropna().set_index("date")["aqi"].astype(float)
        aqi = new.combine_first(aqi).sort_index()
    except Exception:
        st.sidebar.error("Could not read that file. It needs columns date and aqi.")

origin, now = aqi.index[-1], float(aqi.iloc[-1])
a = aqi.reindex(pd.date_range(origin - pd.Timedelta(days=13), origin)).ffill().bfill()
base_wx = dict(art["latest_row"])

def features(h, wx):
    t = origin + pd.Timedelta(days=h)
    f = {"aqi_today": now, "lag1": a.iloc[-2], "lag2": a.iloc[-3], "lag6": a.iloc[-7],
         "avg3": a.tail(3).mean(), "avg7": a.tail(7).mean(), "std7": a.tail(7).std(),
         "diff1": now - a.iloc[-2], "diff7": now - a.iloc[-8],
         "sin_doy": np.sin(2*np.pi*t.dayofyear/365.25), "cos_doy": np.cos(2*np.pi*t.dayofyear/365.25),
         "dow": t.dayofweek}
    return pd.DataFrame([{c: float(f.get(c, wx.get(c, 0.0))) for c in cols}])

def forecast(wx):
    return [float(np.clip(now + models[h].predict(features(h, wx))[0], 0, 500)) for h in H]

def half_width(h):
    e = art["test_explorer"][h]
    return float(np.quantile(np.abs(np.array(e["y_true"]) - np.array(e["preds"]["V2 Ridge"])), 0.9))

pred = forecast(base_wx)
fc = pd.DataFrame({"h": H, "date": [origin + pd.Timedelta(days=h) for h in H], "aqi": pred,
                   "err": [half_width(h) for h in H]})
fc["band"] = [BANDS[band(v)] for v in fc.aqi]

# ---------- hero header ----------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">Historical Data-Based AQI Prediction and Forecasting Platform</div>
        <div class="hero-sub">Urban air quality intelligence and multi-horizon forecasting platform for Mumbai 2015–2026</div>
    </div>
    """,
    unsafe_allow_html=True,
)

now_band_idx = band(now)
now_color = COLORS[now_band_idx]
st.markdown(
    f'<div class="reading-highlight" style="border-left-color:{now_color};">'
    f'Last CPCB reading: <strong>{now:.0f} (<span style="color:{now_color};">{BANDS[now_band_idx]}</span>)</strong> on <strong>{origin:%d %b %Y}</strong>.'
    f'</div>',
    unsafe_allow_html=True,
)

marker = min(now, 500) / 5
widths = [50, 50, 100, 100, 100, 100]
strip = "".join(f'<div style="flex:{w};background:{c};height:18px"></div>' for w, c in zip(widths, COLORS))
st.markdown(f'<div style="display:flex;border-radius:9px;overflow:hidden">{strip}</div>'
            f'<div style="margin-left:calc({marker}% - 7px);font-size:14px">▲</div>', unsafe_allow_html=True)
st.caption("CPCB scale, 0 to 500: " + ", ".join(BANDS))

for col, r in zip(st.columns(len(H)), fc.itertuples()):
    col.metric(f"{r.date:%a %d %b}", f"{r.aqi:.0f}", f"{r.aqi - now:+.0f}", delta_color="inverse")
    col.markdown(f'<span style="color:{COLORS[band(r.aqi)]}">●</span> {r.band}', unsafe_allow_html=True)

t1, t2, t3, t4, t5 = st.tabs(["Forecast", "History", "Weather and what-if", "How accurate is it", "About"])

if "active_sidebar_tab" in st.session_state:
    select_sidebar_tab(st.session_state.pop("active_sidebar_tab"))

with t1:
    past = aqi[aqi.index >= origin - pd.Timedelta(days=45)]
    x = [origin] + list(fc.date)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=[now] + list(fc.aqi + fc.err),
        line=dict(width=0), showlegend=False, hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=x, y=[now] + list((fc.aqi - fc.err).clip(0)),
        line=dict(width=0), fill="tonexty",
        fillcolor="rgba(56, 189, 248, 0.16)", name="Typical 90% error range"
    ))
    fig.add_trace(go.Scatter(
        x=past.index, y=past, name="Observed",
        line=dict(color="#38BDF8", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=x, y=[now] + list(fc.aqi), name="Forecast",
        line=dict(color="#FACC15", width=3, dash="dash"),
        mode="lines+markers", marker=dict(size=6, color="#FACC15")
    ))
    show(fig)

    st.markdown(
        """
        <div class="plan-section-header">
            <div class="plan-section-title">🧭 Plan your day</div>
            <div class="plan-section-sub">Personalized outdoor activity guidance based on your forecast day and sensitivity</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        days = {f"{d:%a %d %b}": n for n, d in enumerate(fc.date)}
        pick = st.radio("Which day?", list(days), horizontal=True)
        who = st.radio("Who is going out?", ["Healthy adult", "Child, older person, or asthma/heart/lung patient"], horizontal=True)
        what = st.radio("What will you do?", ["Walk or commute", "Run, sport or hard work"], horizontal=True)
        r = fc.iloc[days[pick]]
        i = band(r.aqi)
        sensitive, hard = who != "Healthy adult", what != "Walk or commute"
        table = {(False, False): [0, 0, 0, 1, 2, 2], (False, True): [0, 0, 1, 2, 2, 2],
                 (True, False): [0, 0, 1, 2, 2, 2], (True, True): [0, 1, 2, 2, 2, 2]}
        level = table[(sensitive, hard)][i]
        box = [st.success, st.warning, st.error][level]
        verdict = ["Go ahead", "Go, but take it easy", "Better to postpone or stay indoors"][level]
        box(f"### {verdict}\nExpected AQI **{r.aqi:.0f} ({BANDS[i]})**. {ADVICE[i][1 if sensitive else 0]}")
        st.write(f"The actual value will usually fall between **{max(r.aqi - r.err, 0):.0f} and {min(r.aqi + r.err, 500):.0f}**.")
        if r.date.date() < pd.Timestamp.now(tz="Asia/Kolkata").date():
            st.caption("This date has already passed. Upload newer readings to plan ahead.")

    out = fc[["date", "aqi", "band", "err"]].round(0)
    st.download_button("Download forecast CSV", out.to_csv(index=False), "mumbai_aqi_forecast.csv")

with t2:
    years = sorted(aqi.index.year.unique(), reverse=True)
    y = st.selectbox("Year", years)
    s = aqi[aqi.index.year == y]
    m1, m2, m3 = st.columns(3)
    m1.metric("Average AQI", f"{s.mean():.0f}")
    m2.metric("Days above 100", int((s > 100).sum()))
    m3.metric("Worst day", f"{s.max():.0f}", f"{s.idxmax():%d %b}", delta_color="off")
    grid = pd.DataFrame({"m": s.index.month, "d": s.index.day, "v": s.values}).pivot(index="m", columns="d", values="v")
    scale = []
    for lo, hi, col in zip([0] + EDGES, EDGES + [500], COLORS):
        scale += [[lo/500, col], [hi/500, col]]
    fig = go.Figure(go.Heatmap(z=grid.values, x=grid.columns, y=[pd.Timestamp(2000, m, 1).strftime("%b") for m in grid.index],
                               colorscale=scale, zmin=0, zmax=500, xgap=2, ygap=2, showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=f"Daily AQI, {y} (colour = CPCB band)")
    show(fig)
    allv = pd.DataFrame({"year": aqi.index.year, "Month": aqi.index.month, "AQI": aqi.values,
                         "Band": [BANDS[band(v)] for v in aqi]})
    l, r = st.columns(2)
    with l:
        show(px.box(allv, x="Month", y="AQI", title="Which months are worst"))
    with r:
        share = pd.crosstab(allv.year, allv.Band, normalize="index") * 100
        share = share[[b for b in BANDS if b in share]]
        show(px.bar(share, title="Share of recorded days in each band (%)",
                    color_discrete_map=dict(zip(BANDS, COLORS))))
    st.caption("Years with missing days (such as 2015, which starts in August) are not directly comparable.")

with t3:
    st.subheader("What-if")
    st.caption("This shows how the model responds to changed inputs. It is not proof of physical cause.")
    s1, s2, s3 = st.columns(3)
    dw = s1.slider("Wind change (km/h)", -5.0, 10.0, 0.0, 0.5)
    rain = s2.slider("Extra rain (mm)", 0.0, 50.0, 0.0, 2.0)
    dh = s3.slider("Humidity change (points)", -20.0, 20.0, 0.0, 2.0)
    wx = dict(base_wx)
    for k in ["wind_speed_mean", "wind_speed_10m_max"]:
        wx[k] = max(0, wx[k] + dw)
    wx["precipitation_sum"] += rain
    wx["rain_3d_sum"] += rain
    wx["humidity_mean"] = float(np.clip(wx["humidity_mean"] + dh, 0, 100))
    cmp = pd.DataFrame({"Date": fc.date, "Baseline": fc.aqi, "Scenario": forecast(wx)})
    show(px.line(cmp, x="Date", y=["Baseline", "Scenario"], markers=True), 300)
    corr = art["corr_summary"].rename(columns={"Raw_Correlation": "Including season",
                                               "Deseasonalized_Anomaly_r": "Season removed"})
    corr["Feature"] = corr.Feature.map(lambda k: NAMES.get(k, k))
    show(px.bar(corr, y="Feature", x=["Including season", "Season removed"], barmode="group", orientation="h",
                title="Weather and AQI correlation"), 420)
    live = live_weather()
    st.subheader("Mumbai weather, next 7 days")
    if live is None:
        st.info("The weather service did not respond. Reload to try again.")
    else:
        live.columns = ["Date", "Max °C", "Min °C", "Rain mm", "Peak wind km/h"]
        st.dataframe(live, hide_index=True, use_container_width=True)
        st.caption("From Open-Meteo, for context only. It does not feed the AQI forecast.")

with t4:
    lb = art["leaderboard"]
    h = st.selectbox("Test horizon (days ahead)", H)
    e = art["test_explorer"][h]
    y_true = np.array(e["y_true"])
    model_names = list(e["preds"])
    lstm_idx = next((i for i, m in enumerate(model_names) if "lstm" in m.lower()), 0)
    name = st.selectbox("Model", model_names, index=lstm_idx)
    p = np.array(e["preds"][name])
    bt = np.array([band(v) for v in y_true])
    bp = np.array([band(v) for v in p])
    bad, flag = y_true > 100, p > 100
    k = st.columns(4)
    k[0].metric("Average error (AQI)", f"{np.abs(y_true - p).mean():.1f}")
    k[1].metric("Correct band", f"{(bt == bp).mean():.0%}")
    k[2].metric("Days above 100 caught", f"{(bad & flag).sum() / max(bad.sum(), 1):.0%}")
    k[3].metric("Alerts that were right", f"{(bad & flag).sum() / max(flag.sum(), 1):.0%}")
    ts = pd.DataFrame({"Date": pd.to_datetime(e["dates"]), "Actual": y_true, "Predicted": p})
    show(px.line(ts, x="Date", y=["Actual", "Predicted"]))
    rank = lb[lb.Horizon == h].sort_values("MAE")
    fig = px.bar(rank, x="MAE", y="Model", orientation="h", title="All models, average error (lower is better)")
    fig.update_yaxes(autorange="reversed")
    show(fig, 520)
    st.write("Confusion matrix (rows are actual, columns are predicted)")
    st.dataframe(pd.crosstab(pd.Series([BANDS[i] for i in bt], name="Actual"),
                             pd.Series([BANDS[i] for i in bp], name="Predicted")), use_container_width=True)
    st.write("Is the gain real? 14-day block bootstrap, 95% interval")
    b = art["bootstrap_df"]
    st.dataframe(b[(b.Block == 14) & (b.Horizon == f"+{h}d")].drop(columns="Block"),
                 hide_index=True, use_container_width=True)

with t5:
    st.markdown(f"""
**Data.** CPCB daily AQI, IMD Santacruz and Colaba weather, with ERA5 filling gaps and adding some variables.

**Live forecast.** Ridge regression predicting the change in AQI. It is not the deep model that won validation.

**Test period.** {meta['test_period']}.

**Error range.** 90th percentile of V2 Ridge test errors. The live model is refit on all data, so treat it as a guide.

**Limits.** One city-wide value, no station detail, no pollutant breakdown, and sudden spikes are hard to predict.
""")
