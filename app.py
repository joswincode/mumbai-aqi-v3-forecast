from pathlib import Path
import joblib, numpy as np, pandas as pd, requests, streamlit as st
import plotly.express as px, plotly.graph_objects as go

st.set_page_config(page_title="Mumbai Air Quality", page_icon="🌫️", layout="wide")
BASE = Path(__file__).resolve().parent
NAVY, TEAL, ORANGE, GREY = "#16365c", "#3b7f8c", "#e3a23a", "#a3abb5"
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
         "temperature_2m_mean": "Mean temperature", "temperature_2m_max": "Max temperature",
         "temperature_2m_min": "Min temperature", "temp_range": "Day-night range",
         "coast_inland_dtmin": "Colaba-Santacruz night gap", "humidity_mean": "Humidity",
         "precipitation_sum": "Rain", "rain_3d_sum": "3-day rain", "wind_speed_mean": "Mean wind",
         "wind_speed_10m_max": "Peak wind", "wind_sin": "Wind direction (east-west)",
         "wind_cos": "Wind direction (north-south)", "pressure_mean": "Pressure",
         "imd_sunshine_mins": "Sunshine duration", "shortwave_radiation_sum": "Sunlight", "imd_fog_flag": "Fog"}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Source+Sans+3:wght@400;600&display=swap');
html, body, p, label, button {{font-family:'Source Sans 3',sans-serif}}
h1, h2, h3, .big {{font-family:'Sora',sans-serif !important; color:{NAVY}}}
.block-container {{max-width:1200px; padding-top:3.5rem}}
.hero {{background:{NAVY}; border-radius:18px; padding:26px 30px 20px; margin-bottom:16px}}
.hero h1 {{color:#fff !important; font-size:1.7rem; padding:0 0 10px}}
.hero p, .hero small {{color:#dbe6f2}}
.scale {{display:flex; height:14px; border-radius:7px; overflow:hidden}}
.keys {{display:flex; flex-wrap:wrap; gap:14px; font-size:.85rem; color:#dbe6f2}}
.day {{background:#fff; border-radius:14px; border-top:7px solid; padding:12px 14px; margin-bottom:10px; color:{NAVY}}}
.big {{font-size:2.3rem; line-height:1.2}}
[data-testid="stMetric"], [data-testid="stPlotlyChart"] {{background:#fff; border:1px solid #e1e7ef; border-radius:14px; padding:10px}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{color:{NAVY} !important}}
.stTabs [data-baseweb="tab"] p {{font-size:1.05rem; font-weight:600}}
</style>""", unsafe_allow_html=True)

def band(v):
    return int(np.digitize(round(float(v)), EDGES, right=True))

def show(fig, h=380):
    fig.update_layout(height=h, template="plotly_white", margin=dict(l=10, r=25, t=110, b=45),
                      font=dict(family="Source Sans 3, sans-serif", color=NAVY, size=12), paper_bgcolor="#fff",
                      plot_bgcolor="#fff", title=dict(x=0.02, y=0.97, xanchor="left", yanchor="top", font=dict(size=15)),
                      legend=dict(orientation="h", title_text="", y=1.02, yanchor="bottom", font=dict(size=11)))
    fig.update_xaxes(automargin=True); fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme=None)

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

# ---------- header ----------
age = (pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize() - origin).days
marker = min(now, 500) / 5
strip = "".join(f'<div style="flex:{w};background:{c}"></div>' for w, c in zip([50, 50, 100, 100, 100, 100], COLORS))
keys = "".join(f'<span><b style="color:{c}">●</b> {b}</span>' for b, c in zip(BANDS, COLORS))
st.markdown(f'<div class="hero"><h1>Historical Data-Based AQI Prediction and Forecasting Platform</h1>'
            f'<p>Last CPCB reading: <b>{now:.0f} ({BANDS[band(now)]})</b> on {origin:%d %b %Y}.</p>'
            f'<div class="scale">{strip}</div><div style="margin-left:calc({marker}% - 7px);color:#fff">▲</div>'
            f'<small>CPCB scale, 0 to 500</small><div class="keys">{keys}</div></div>', unsafe_allow_html=True)
if age > 1:
    st.warning(f"This reading is {age} days old, so forecasts count from {origin:%d %b}, not from today. "
               "Upload newer readings in the sidebar.")

for col, r in zip(st.columns(len(H)), fc.itertuples()):
    c = COLORS[band(r.aqi)]
    col.markdown(f'<div class="day" style="border-color:{c}"><b>{r.date:%a %d %b}</b><div class="big">{r.aqi:.0f}</div>'
                 f'<span style="color:{c}">●</span> {r.band}<br><small>{r.aqi - now:+.0f} from last reading</small></div>',
                 unsafe_allow_html=True)

t1, t2, t3, t4, t5 = st.tabs(["Forecast", "History", "Weather and what-if", "How accurate is it", "About"])

with t1:
    past = aqi[aqi.index >= origin - pd.Timedelta(days=45)]
    x = [origin] + list(fc.date)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[now] + list(fc.aqi + fc.err), line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=[now] + list((fc.aqi - fc.err).clip(0)), line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(59,127,140,0.18)", name="Typical 90% error range"))
    fig.add_trace(go.Scatter(x=past.index, y=past, name="Observed", line=dict(color=NAVY, width=2.5)))
    fig.add_trace(go.Scatter(x=x, y=[now] + list(fc.aqi), name="Forecast", mode="lines+markers",
                             line=dict(color=ORANGE, width=3, dash="dash"), marker=dict(size=8)))
    show(fig, 420)

    st.subheader("Plan your day")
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
    st.caption("A simple guide based on the forecast CPCB band, not medical advice.")
    out = fc[["date", "aqi", "band", "err"]].round(0)
    st.download_button("Download forecast CSV", out.to_csv(index=False), "mumbai_aqi_forecast.csv")

with t2:
    y = st.selectbox("Year", sorted(aqi.index.year.unique(), reverse=True))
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
                               colorscale=scale, zmin=0, zmax=500, xgap=3, ygap=3, showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=f"Daily AQI, {y} (colour = CPCB band)")
    show(fig)
    allv = pd.DataFrame({"year": aqi.index.year, "Month": aqi.index.month, "AQI": aqi.values,
                         "Band": [BANDS[band(v)] for v in aqi]})
    l, r = st.columns(2)
    with l:
        show(px.box(allv, x="Month", y="AQI", title="Which months are worst", color_discrete_sequence=[TEAL]))
    with r:
        share = pd.crosstab(allv.year, allv.Band, normalize="index") * 100
        share = share[[b for b in BANDS if b in share]]
        show(px.bar(share, title="Share of recorded days in each band (%)", color_discrete_map=dict(zip(BANDS, COLORS))))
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
    show(px.line(cmp, x="Date", y=["Baseline", "Scenario"], markers=True, color_discrete_sequence=[NAVY, ORANGE]), 300)
    corr = art["corr_summary"].rename(columns={"Raw_Correlation": "Including season",
                                               "Deseasonalized_Anomaly_r": "Season removed"})
    corr["Feature"] = corr.Feature.map(lambda k: NAMES.get(k, k))
    show(px.bar(corr, y="Feature", x=["Including season", "Season removed"], barmode="group", orientation="h",
                title="Weather and AQI correlation", color_discrete_sequence=[GREY, ORANGE]), 460)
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
    show(px.line(ts, x="Date", y=["Actual", "Predicted"], color_discrete_sequence=[ORANGE, NAVY]))
    rank = lb[lb.Horizon == h].sort_values("MAE")
    fig = px.bar(rank, x="MAE", y="Model", orientation="h", title="All models, average error (lower is better)")
    fig.update_traces(marker_color=[ORANGE if m == name else TEAL for m in rank.Model])
    fig.update_yaxes(autorange="reversed")
    show(fig, 560)
    st.write("Confusion matrix (rows are actual, columns are predicted)")
    st.dataframe(pd.crosstab(pd.Series([BANDS[i] for i in bt], name="Actual"),
                             pd.Series([BANDS[i] for i in bp], name="Predicted")), use_container_width=True)
    st.write("Is the gain real? 14-day block bootstrap, 95% interval")
    b = art["bootstrap_df"]
    st.dataframe(b[(b.Block == 14) & (b.Horizon == f"+{h}d")].drop(columns="Block"),
                 hide_index=True, use_container_width=True)


with t5:
    st.title("About Our Project")

    st.subheader("01 — Project Overview")
    st.markdown("""
    - Developed an urban air-quality prediction and forecasting platform focused on Mumbai.
    - Combines historical AQI observations with meteorological information.
    - Forecasts AQI at five future horizons: 1, 2, 3, 5 and 7 days.
    - Aims to make air-quality trends and future pollution levels easier to understand.
    """)

    st.divider()

    st.subheader("02 — Our Data & Methodology")
    st.markdown("""
    - **Data sources:** CPCB for AQI, IMD for ground-based weather and ERA5 for supplementary weather data.
    - Combined datasets into a unified daily time series.
    - Applied data cleaning, missing-value handling and plausibility checks.
    - Engineered AQI lag, rolling, calendar and weather features.
    """)

    st.divider()

    st.subheader("03 — Machine Learning Approach")
    st.markdown("""
    - Explored Ridge Regression, XGBoost, LightGBM, GRU, LSTM, BiGRU and Conv1D-GRU.
    - Tested persistence, climatology and ensemble approaches as comparisons.
    - Predicted changes in AQI rather than directly predicting future AQI values.
    - Selected the best-performing model separately for each forecast horizon using validation MAE.
    """)

    st.markdown("**Selected models from the V3 results:**")

    st.table(pd.DataFrame({
        "Forecast horizon": ["+1 day", "+2 days", "+3 days", "+5 days", "+7 days"],
        "Selected model": ["LSTM", "LSTM", "BiGRU", "GRU", "BiGRU"]
    }))

    st.divider()

    st.subheader("04 — Key Research Findings")
    st.markdown("""
    - Lag-1 AQI autocorrelation of approximately **0.889** indicates strong day-to-day pollution persistence.
    - Historical analysis showed seasonal variations in Mumbai's AQI.
    - Monsoon months generally showed cleaner conditions than November–February.
    - Adding weather features improved Ridge Regression performance compared with its V1 configuration across all five horizons.
    """)

    st.divider()

    st.subheader("05 — Model Reliability")
    st.markdown("""
    - Used chronological train-validation-test splits to prevent future information leakage.
    - Evaluated models using MAE, RMSE, skill scores and AQI category consistency.
    - Applied block-bootstrap analysis and 90% split-conformal prediction intervals.
    - Used five independent training seeds to examine deep-learning model stability.
    """)

    st.divider()

    st.subheader("06 — Limitations & Future Scope")
    st.markdown("""
    - Current predictions represent Mumbai at a city-wide level, not individual monitoring stations.
    - Unexpected pollution spikes and extreme AQI categories remain challenging to predict.
    - Current forecasting uses historical weather information rather than future weather forecasts.
    - Future scope includes real-time weather forecasts, station-wise predictions and additional pollution indicators.
    """)

