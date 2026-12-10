from pathlib import Path
import joblib, numpy as np, pandas as pd, requests, streamlit as st
import plotly.express as px, plotly.graph_objects as go
import inspect

st.set_page_config(page_title="Mumbai Air Quality", page_icon="🌫️", layout="wide",
                   initial_sidebar_state="expanded")

# Force Streamlit's own widgets (dataframes, uploader, sliders) onto the dark theme
# without needing a .streamlit/config.toml file next to app.py.
try:
    from streamlit import config as _stcfg
    for _k, _v in {"theme.base": "dark", "theme.primaryColor": "#38BDF8",
                   "theme.backgroundColor": "#0B1120", "theme.secondaryBackgroundColor": "#111827",
                   "theme.textColor": "#F8FAFC"}.items():
        _stcfg.set_option(_k, _v)
except Exception:
    pass

BASE = Path(__file__).parent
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
NAMES = {"aqi_today": "Today's AQI", "lag1": "AQI 1 day earlier", "lag2": "AQI 2 days earlier",
         "lag6": "AQI 6 days earlier", "avg3": "3-day average", "avg7": "7-day average",
         "std7": "7-day variability", "diff1": "1-day change", "diff7": "7-day change",
         "sin_doy": "Season (sine)", "cos_doy": "Season (cosine)", "dow": "Day of week",
         "temperature_2m_mean": "Mean temperature", "temp_range": "Day-night range",
         "coast_inland_dtmin": "Colaba-Santacruz night gap", "humidity_mean": "Humidity",
         "precipitation_sum": "Rain", "rain_3d_sum": "3-day rain", "wind_speed_mean": "Mean wind",
         "wind_speed_10m_max": "Peak wind", "wind_sin": "Wind direction (east-west)",
         "wind_cos": "Wind direction (north-south)", "pressure_mean": "Pressure",
         "shortwave_radiation_sum": "Sunlight", "imd_fog_flag": "Fog"}

CYAN, GOLD, MUTED, SLATE = "#38BDF8", "#FACC15", "#94A3B8", "#334155"
SCALE_W = [50, 50, 100, 100, 100, 100]
_stops, _acc = [], 0
for _w, _c in zip(SCALE_W, COLORS):
    _stops.append(f"{_c} {_acc / 5:.0f}% {(_acc + _w) / 5:.0f}%")
    _acc += _w
CPCB_GRADIENT = "linear-gradient(90deg, " + ", ".join(_stops) + ")"


STRETCH = ({"width": "stretch"} if "width" in inspect.signature(st.button).parameters
           else {"use_container_width": True})


def band(v):
    return int(np.digitize(round(float(v)), EDGES, right=True))


# ---------- design system ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');
:root{--bg:#0B1120;--card:#111827;--elev:#1E293B;--side:#0F172A;--line:rgba(148,163,184,.16);
--text:#F8FAFC;--muted:#94A3B8;--cyan:#38BDF8;--gold:#FACC15;--mono:'JetBrains Mono',ui-monospace,monospace;}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMarkdownContainer"],button,input,textarea,select{font-family:'Inter',system-ui,sans-serif;}
.stApp,[data-testid="stAppViewContainer"]{background:var(--bg);color:var(--text);}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,[data-testid="stDecoration"]{visibility:hidden;height:0;}
.block-container,[data-testid="stMainBlockContainer"]{padding-top:1.5rem!important;padding-bottom:3rem;max-width:1440px;}
[data-testid="stVerticalBlock"]{gap:1rem;}
h1,h2,h3,h4{color:var(--text);letter-spacing:-.01em;}
p,li,label,[data-testid="stCaptionContainer"]{color:var(--muted);}
[data-testid="stWidgetLabel"] p{color:var(--muted);font-size:.8rem;font-weight:500;}

/* sidebar */
[data-testid="stSidebar"]{background:var(--side);border-right:1px solid rgba(148,163,184,.12);}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.85rem;}
[data-testid="stFileUploaderDropzone"]{background:var(--elev);border:1px dashed rgba(56,189,248,.35);border-radius:12px;}
[data-testid="stFileUploaderDropzone"] *{color:var(--muted);}

/* cards: keyed containers (st-key-card_*) render as elevated surfaces */
[class*="st-key-card_"]{background:var(--card);border:1px solid var(--line);border-radius:16px;
box-shadow:0 4px 20px rgba(0,0,0,.25);padding:1.15rem 1.25rem;transition:all .2s ease;}
[class*="st-key-card_q"]:hover{background:var(--elev);border-color:rgba(56,189,248,.3);}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:16px!important;}

/* tabs */
.stTabs [role="tablist"]{gap:.35rem;background:var(--card);padding:.35rem;border-radius:999px;
border:1px solid var(--line)!important;box-shadow:none!important;width:fit-content;max-width:100%;overflow-x:auto;margin-bottom:.5rem;}
.stTabs [role="tablist"]:before,.stTabs [role="tablist"]:after{display:none!important;}
.stTabs [role="tab"]{height:auto;padding:.5rem 1.1rem!important;border-radius:999px;color:var(--muted);border:0!important;
box-shadow:none!important;font-weight:500;background:transparent;transition:all .2s ease;white-space:nowrap;margin:0!important;}
.stTabs [role="tab"]:after,.stTabs [role="tab"]:before{display:none!important;}
.stTabs [role="tab"]:hover{background:var(--elev);color:var(--text);}
.stTabs [role="tab"] p{color:inherit;font-size:.9rem;}
.stTabs [role="tab"][aria-selected="true"]{background:rgba(56,189,248,.14)!important;color:var(--cyan)!important;}
.stTabs [role="tab"][aria-selected="true"] p{color:var(--cyan)!important;font-weight:600;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}

/* buttons */
.stButton>button,.stDownloadButton>button{background:var(--elev);color:var(--text);border:1px solid rgba(148,163,184,.25);
border-radius:10px;font-weight:600;padding:.5rem .9rem;transition:all .2s ease;}
.stButton>button:hover{border-color:var(--cyan);color:var(--cyan);background:rgba(56,189,248,.08);}
.stDownloadButton>button{background:var(--cyan);color:#0B1120;border-color:var(--cyan);}
.stDownloadButton>button:hover{background:#7DD3FC;border-color:#7DD3FC;color:#0B1120;}
.stDownloadButton>button p{color:#0B1120;font-weight:700;}

/* inputs */
[data-baseweb="select"]>div{background:var(--elev)!important;border:1px solid rgba(148,163,184,.25)!important;border-radius:10px!important;}
[data-baseweb="select"]>div:hover{border-color:var(--cyan)!important;}
[data-baseweb="popover"] ul{background:var(--elev);}
[data-testid="stSlider"] [role="slider"]{background:var(--cyan);border:3px solid #0B1120;box-shadow:0 0 0 2px var(--cyan);}
[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"]{color:var(--muted);font-family:var(--mono);}
[data-testid="stThumbValue"]{color:var(--cyan);font-family:var(--mono);font-weight:700;}

/* segmented control / radio pills */
[data-testid="stButtonGroup"] button{background:var(--elev);border:1px solid rgba(148,163,184,.22);color:var(--muted);transition:all .2s ease;}
[data-testid="stButtonGroup"] button:hover{color:var(--text);border-color:rgba(56,189,248,.5);}
[data-testid="stBaseButton-segmented_controlActive"]{background:rgba(56,189,248,.16)!important;border-color:var(--cyan)!important;color:var(--cyan)!important;}
[data-testid="stBaseButton-segmented_controlActive"] p{color:var(--cyan)!important;font-weight:600;}
[data-testid="stRadio"] [role="radiogroup"]{gap:.5rem;flex-wrap:wrap;}
[data-testid="stRadio"] [role="radiogroup"] label{background:var(--elev);border:1px solid rgba(148,163,184,.22);border-radius:999px;padding:.3rem .8rem;margin:0;}

/* expanders */
[data-testid="stExpander"] details{background:var(--card);border:1px solid var(--line);border-radius:14px;transition:all .2s ease;}
[data-testid="stExpander"] details:hover{border-color:rgba(56,189,248,.35);}
[data-testid="stExpander"] summary{padding:.9rem 1.1rem;}
[data-testid="stExpander"] summary p{color:var(--text);font-weight:600;}
[data-testid="stAlert"]{border-radius:12px;}

/* custom components */
.mono{font-family:var(--mono);}
.eyebrow{font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:600;}
.sec-title{font-size:1.05rem;font-weight:700;color:var(--text);margin:0;}
.sec-sub{font-size:.85rem;color:var(--muted);margin:.15rem 0 0;line-height:1.5;}
.badge{display:inline-flex;align-items:center;gap:.45rem;padding:.25rem .7rem;border-radius:999px;font-size:.78rem;
font-weight:600;color:var(--text);border:1px solid;white-space:nowrap;}
.badge i{width:8px;height:8px;border-radius:50%;display:inline-block;}
.topbar{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;flex-wrap:wrap;}
.topbar h1{font-size:clamp(1.5rem,2.6vw,2.15rem);font-weight:800;margin:0;padding:0;line-height:1.15;}
.topbar p{margin:.3rem 0 0;font-size:.9rem;}
.live-pill{display:inline-flex;align-items:center;gap:.5rem;padding:.45rem .9rem;border-radius:999px;background:var(--card);
border:1px solid var(--line);font-size:.8rem;color:var(--muted);}
.live-pill b{color:var(--text);font-family:var(--mono);font-weight:500;}
.live-dot{width:8px;height:8px;border-radius:50%;background:var(--cyan);box-shadow:0 0 0 4px rgba(56,189,248,.18);}
.stale{display:flex;gap:.8rem;align-items:flex-start;padding:.85rem 1.1rem;border-radius:14px;
background:rgba(250,204,21,.07);border:1px solid rgba(250,204,21,.28);color:#FDE68A;font-size:.88rem;line-height:1.5;}
.stale b{color:var(--gold);}
.hero{display:flex;gap:2rem;align-items:center;flex-wrap:wrap;background:var(--card);border:1px solid var(--line);
border-top:4px solid var(--band);border-radius:16px;padding:1.4rem 1.6rem;box-shadow:0 4px 20px rgba(0,0,0,.25);}
.hero-left{flex:0 1 280px;min-width:220px;}
.hero-num{font-family:var(--mono);font-size:clamp(3.4rem,7vw,5rem);font-weight:700;line-height:1;color:var(--text);margin:.35rem 0 .6rem;}
.hero-num small{font-size:1rem;color:var(--muted);font-weight:400;margin-left:.4rem;}
.hero-sum{margin:.75rem 0 0;font-size:.9rem;line-height:1.5;color:var(--muted);}
.hero-right{flex:1 1 420px;min-width:260px;}
.scale{position:relative;padding-top:2.1rem;}
.scale-bar{position:relative;display:flex;gap:3px;height:16px;}
.scale-bar .seg{border-radius:6px;}
.pointer{position:absolute;top:-6px;bottom:-6px;width:4px;margin-left:-2px;border-radius:4px;background:var(--text);
box-shadow:0 0 0 3px rgba(11,17,32,.9),0 0 14px 3px rgba(248,250,252,.55);}
.pointer span{position:absolute;bottom:calc(100% + 6px);left:50%;transform:translateX(-50%);font-family:var(--mono);
font-size:.75rem;font-weight:700;background:var(--text);color:#0B1120;padding:.1rem .45rem;border-radius:6px;white-space:nowrap;}
.scale-ticks{position:relative;height:1.2rem;margin-top:.45rem;font-family:var(--mono);font-size:.7rem;color:var(--muted);}
.scale-ticks span{position:absolute;transform:translateX(-50%);}
.scale-ticks span:first-child{transform:none;}
.scale-ticks span:last-child{transform:translateX(-100%);}
.scale-labels{display:flex;gap:3px;font-size:.68rem;color:var(--muted);}
.scale-labels div{text-align:center;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.fc-card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1rem 1.1rem;
box-shadow:0 4px 20px rgba(0,0,0,.25);transition:all .2s ease;border-bottom:3px solid var(--band);}
.fc-card:hover{background:var(--elev);transform:translateY(-2px);}
.fc-row{display:flex;align-items:baseline;gap:.6rem;margin:.5rem 0 .7rem;}
.fc-val{font-family:var(--mono);font-size:2rem;font-weight:700;color:var(--text);line-height:1;}
.delta{font-family:var(--mono);font-size:.75rem;font-weight:700;padding:.15rem .5rem;border-radius:999px;}
.delta.up{background:rgba(209,59,50,.16);color:#F87171;}
.delta.down{background:rgba(46,158,91,.16);color:#4ADE80;}
.delta.flat{background:rgba(148,163,184,.14);color:var(--muted);}
.kpi{background:var(--elev);border:1px solid var(--line);border-radius:14px;padding:.9rem 1rem;height:100%;}
.kpi-val{font-family:var(--mono);font-size:1.75rem;font-weight:700;color:var(--text);margin-top:.3rem;line-height:1.1;}
.kpi-sub{font-size:.78rem;color:var(--muted);margin-top:.35rem;}
.qhead{display:flex;align-items:center;gap:.65rem;margin-bottom:.15rem;}
.qnum{font-family:var(--mono);font-size:.72rem;font-weight:700;color:var(--cyan);background:rgba(56,189,248,.12);
border:1px solid rgba(56,189,248,.3);border-radius:8px;padding:.2rem .45rem;}
.qtext{font-weight:600;color:var(--text);font-size:.95rem;}
.verdict{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--v);border-radius:16px;
padding:1.4rem 1.5rem;box-shadow:0 4px 20px rgba(0,0,0,.25);}
.verdict h3{font-size:1.45rem;font-weight:800;margin:.35rem 0 .9rem;line-height:1.2;color:var(--text);}
.v-meta{display:flex;gap:.6rem;flex-wrap:wrap;align-items:center;margin-bottom:1.1rem;}
.aqi-pill{font-family:var(--mono);font-weight:700;font-size:.85rem;background:var(--elev);border:1px solid var(--line);
padding:.25rem .7rem;border-radius:999px;color:var(--text);}
.range-track{position:relative;height:10px;border-radius:999px;background:var(--grad);opacity:.95;margin:.6rem 0 .4rem;}
.range-track:before{content:"";position:absolute;inset:0;border-radius:999px;background:rgba(11,17,32,.62);}
.range-fill{position:absolute;top:-3px;bottom:-3px;border-radius:999px;border:2px solid var(--text);background:rgba(248,250,252,.14);}
.range-dot{position:absolute;top:50%;width:12px;height:12px;margin:-6px 0 0 -6px;border-radius:50%;background:var(--gold);
box-shadow:0 0 0 3px rgba(11,17,32,.9);}
.range-lbl{display:flex;justify-content:space-between;font-family:var(--mono);font-size:.72rem;color:var(--muted);}
.advice{margin-top:1.1rem;padding-top:1rem;border-top:1px solid var(--line);font-size:.92rem;line-height:1.6;color:#CBD5E1;}
.note{margin-top:.8rem;font-size:.8rem;color:var(--gold);}
.banner{display:flex;gap:.9rem;align-items:center;padding:.9rem 1.1rem;border-radius:14px;border:1px solid;font-size:.92rem;line-height:1.5;}
.banner b{font-family:var(--mono);font-size:1.15rem;}
.chip{display:inline-flex;font-size:.75rem;padding:.2rem .6rem;border-radius:999px;background:rgba(56,189,248,.12);color:var(--cyan);
border:1px solid rgba(56,189,248,.3);font-weight:600;}
.tbl-wrap{overflow-x:auto;border-radius:12px;border:1px solid var(--line);}
.tbl{width:100%;border-collapse:collapse;font-size:.84rem;}
.tbl th{background:var(--elev);color:var(--muted);font-weight:600;text-align:left;padding:.6rem .8rem;font-size:.72rem;
letter-spacing:.06em;text-transform:uppercase;white-space:nowrap;}
.tbl td{padding:.55rem .8rem;border-top:1px solid var(--line);color:var(--text);font-family:var(--mono);white-space:nowrap;}
.tbl tr:hover td{background:rgba(30,41,59,.6);}
.cm td,.cm th{text-align:center;}
.cm th.rowh{text-align:left;}
.info-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem;}
.info{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1.15rem 1.25rem;box-shadow:0 4px 20px rgba(0,0,0,.25);}
.info h4{display:flex;align-items:center;gap:.55rem;font-size:1rem;margin:0 0 .45rem;}
.info p{margin:0;font-size:.9rem;line-height:1.6;color:#CBD5E1;}
.brand{padding:1rem 1.05rem;border-radius:16px;background:linear-gradient(180deg,rgba(56,189,248,.1),rgba(56,189,248,0));border:1px solid rgba(56,189,248,.22);}
.brand h2{margin:0;font-size:1.2rem;font-weight:800;}
.brand p{margin:.2rem 0 0;font-size:.8rem;}
.status{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:.9rem 1rem;}
.status-row{display:flex;justify-content:space-between;gap:.5rem;padding:.42rem 0;border-top:1px solid var(--line);font-size:.82rem;}
.status-row:first-of-type{border-top:0;}
.status-row span{color:var(--muted);}
.status-row b{font-family:var(--mono);color:var(--text);font-weight:500;}
.helper{font-size:.78rem;color:var(--muted);line-height:1.55;}
.helper code{background:var(--elev);color:var(--cyan);padding:.05rem .35rem;border-radius:5px;font-size:.75rem;}
@media (max-width:640px){.hero{padding:1.1rem;gap:1.2rem}.verdict{padding:1.1rem}.scale-labels{font-size:.58rem}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(markup, target=None):
    (target or st).markdown(" ".join(line.strip() for line in markup.strip().splitlines()),
                            unsafe_allow_html=True)


def card(key):
    try:
        return st.container(key=f"card_{key}")
    except TypeError:
        return st.container(border=True)


def badge(i, label=None):
    c = COLORS[i]
    return (f'<span class="badge" style="background:{c}26;border-color:{c}80">'
            f'<i style="background:{c}"></i>{label or BANDS[i]}</span>')


def section(title, sub=None, target=None):
    html(f'<p class="sec-title">{title}</p>' + (f'<p class="sec-sub">{sub}</p>' if sub else ""), target)


def kpi(label, value, sub="", target=None):
    html(f'<div class="kpi"><div class="eyebrow">{label}</div><div class="kpi-val">{value}</div>'
         f'<div class="kpi-sub">{sub}</div></div>', target)


def pills(label, options, key):
    if hasattr(st, "segmented_control"):
        v = st.segmented_control(label, options, default=options[0], key=key, label_visibility="collapsed")
        return v if v is not None else options[0]
    return st.radio(label, options, horizontal=True, key=key, label_visibility="collapsed")


def _cell(v):
    if isinstance(v, (float, np.floating)):
        return "–" if np.isnan(v) else f"{v:,.2f}"
    if isinstance(v, pd.Timestamp):
        return f"{v:%a %d %b}"
    return str(v)


def html_table(df):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def style_fig(fig, height=380, title=None):
    if title is not None:
        fig.update_layout(title_text=title)
    has_title = bool(fig.layout.title.text)
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        margin=dict(l=10, r=10, t=78 if has_title else 44, b=10),
        title=dict(x=0, xanchor="left", y=0.98, yanchor="top",
                   font=dict(family="Inter, sans-serif", size=15, color="#F8FAFC")),
        legend=dict(orientation="h", title_text="", y=1.08, x=1, xanchor="right", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor=SLATE, font_color="#F8FAFC",
                        font_family="Inter, sans-serif"),
        hovermode="x unified" if fig.layout.hovermode is None and any(t.type == "scatter" for t in fig.data) else fig.layout.hovermode,
    )
    axis = dict(gridcolor="rgba(148, 163, 184, 0.1)", zeroline=False, linecolor="rgba(148,163,184,.2)",
                tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show(fig, h=380, title=None):
    st.plotly_chart(style_fig(fig, h, title), **STRETCH, config={"displayModeBar": False})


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
    html('<div class="brand"><h2>🌫️ Mumbai AQI</h2><p>CPCB &amp; Weather Intelligence</p></div>')
    status_slot = st.empty()
    with card("upload"):
        html('<div class="eyebrow">Update readings</div>')
        up = st.file_uploader("Newer CPCB readings (CSV with date, aqi)", type="csv")
        html('<div class="helper">Columns: <code>date</code>, <code>aqi</code> &nbsp;|&nbsp; Format: '
             '<code>YYYY-MM-DD</code><br>Weather inputs stay at the last bundled day.</div>')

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

today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
age = (today - origin).days
age_txt = f"{age} day{'' if age == 1 else 's'}"
cur_i = band(now)

html(f"""
<div class="status">
<div class="eyebrow" style="margin-bottom:.4rem">Dataset status</div>
<div class="status-row"><span>Latest reading</span><b>{origin:%d %b %Y}</b></div>
<div class="status-row"><span>Data age</span><b style="color:{GOLD if age > 1 else '#4ADE80'}">{age_txt}</b></div>
<div class="status-row"><span>Current AQI</span><b>{now:.0f} · {BANDS[cur_i]}</b></div>
<div class="status-row"><span>Active model</span><b style="color:{CYAN}">V2 Ridge</b></div>
</div>
""", status_slot)

# ---------- header ----------
html(f"""
<div class="topbar">
<div><h1>Mumbai Air Quality Forecast</h1>
<p>Historical data-based AQI prediction and forecasting platform</p></div>
<div class="live-pill"><span class="live-dot"></span>Last CPCB Reading: <b>{origin:%d %b %Y}</b></div>
</div>
""")

if age > 1:
    html(f"""
<div class="stale"><span>⏳</span><div>This reading is <b>{age} days old</b>, so forecasts count from
<b>{origin:%d %b}</b>, not from today. Upload newer readings in the sidebar to bring the forecast up to date.</div></div>
""")

marker = min(now, 500) / 5
segs = "".join(f'<div class="seg" style="flex:{w};background:{c}"></div>' for w, c in zip(SCALE_W, COLORS))
labels = "".join(f'<div style="flex:{w}">{b}</div>' for w, b in zip(SCALE_W, BANDS))
ticks = "".join(f'<span style="left:{v / 5}%">{v}</span>' for v in [0, 50, 100, 200, 300, 400, 500])
html(f"""
<div class="hero" style="--band:{COLORS[cur_i]}">
<div class="hero-left">
<div class="eyebrow">Current AQI · {origin:%a %d %b %Y}</div>
<div class="hero-num">{now:.0f}<small>/ 500</small></div>
{badge(cur_i)}
<p class="hero-sum">{ADVICE[cur_i][0]} {ADVICE[cur_i][1]}</p>
</div>
<div class="hero-right">
<div class="eyebrow">CPCB scale, 0 to 500</div>
<div class="scale">
<div class="scale-bar">{segs}<div class="pointer" style="left:{marker}%"><span>{now:.0f}</span></div></div>
<div class="scale-ticks">{ticks}</div>
<div class="scale-labels">{labels}</div>
</div>
</div>
</div>
""")

for col, r in zip(st.columns(len(H)), fc.itertuples()):
    i, d = band(r.aqi), r.aqi - now
    cls = "up" if round(d) > 0 else "down" if round(d) < 0 else "flat"
    html(f"""
<div class="fc-card" style="--band:{COLORS[i]}">
<div class="eyebrow">{r.date:%a %d %b} · +{r.h}d</div>
<div class="fc-row"><span class="fc-val">{r.aqi:.0f}</span><span class="delta {cls}">{d:+.0f}</span></div>
{badge(i)}
</div>
""", col)

t1, t2, t3, t4, t5 = st.tabs(["Forecast", "History", "Weather and what-if", "How accurate is it", "About"])

# ---------- tab 1: forecast ----------
with t1:
    with card("fc_chart"):
        section("Observed vs. forecast", "Last 45 days of CPCB readings with the next-days forecast and its typical 90% error range.")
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
            fillcolor="rgba(250, 204, 21, 0.13)", name="Typical 90% error range", hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=past.index, y=past, name="Observed",
            line=dict(color=CYAN, width=2.2), hovertemplate="%{y:.0f}<extra>Observed</extra>"
        ))
        fig.add_trace(go.Scatter(
            x=x, y=[now] + list(fc.aqi), name="Forecast",
            line=dict(color=GOLD, width=3, dash="dash"),
            mode="lines+markers", marker=dict(size=7, color=GOLD, line=dict(color="#0B1120", width=2)),
            hovertemplate="%{y:.0f}<extra>Forecast</extra>"
        ))
        for lvl, txt, c in [(100, "Moderate · 100", COLORS[2]), (200, "Poor · 200", COLORS[3])]:
            fig.add_hline(y=lvl, line=dict(color=c, width=1, dash="dot"), opacity=0.55,
                          annotation_text=txt, annotation_position="top left",
                          annotation_font=dict(color=MUTED, size=10))
        show(fig, 400)

    section("Plan your day", "Answer three quick questions — the verdict updates instantly.")
    days = {f"{d:%a %d %b}": n for n, d in enumerate(fc.date)}
    qcol, acol = st.columns([1.15, 1], gap="large")
    with qcol:
        with card("q1"):
            html('<div class="qhead"><span class="qnum">Q1</span><span class="qtext">Which day are you planning for?</span></div>')
            pick = pills("Which day?", list(days), "pick")
        with card("q2"):
            html('<div class="qhead"><span class="qnum">Q2</span><span class="qtext">Who is heading outdoors?</span></div>')
            who = pills("Who is going out?", ["Healthy adult", "Child, older person, or asthma/heart/lung patient"], "who")
        with card("q3"):
            html('<div class="qhead"><span class="qnum">Q3</span><span class="qtext">What is your activity level?</span></div>')
            what = pills("What will you do?", ["Walk or commute", "Run, sport or hard work"], "what")

    r = fc.iloc[days[pick]]
    i = band(r.aqi)
    sensitive, hard = who != "Healthy adult", what != "Walk or commute"
    table = {(False, False): [0, 0, 0, 1, 2, 2], (False, True): [0, 0, 1, 2, 2, 2],
             (True, False): [0, 0, 1, 2, 2, 2], (True, True): [0, 1, 2, 2, 2, 2]}
    level = table[(sensitive, hard)][i]
    verdict = ["Go ahead", "Go, but take it easy", "Better to postpone or stay indoors"][level]
    icon = ["✅", "⚠️", "🛑"][level]
    vcolor = ["#2E9E5B", "#E5B300", "#D13B32"][level]
    lo, hi = max(r.aqi - r.err, 0), min(r.aqi + r.err, 500)
    passed = r.date.date() < pd.Timestamp.now(tz="Asia/Kolkata").date()
    profile = ("Sensitive group" if sensitive else "Healthy adult") + " · " + ("Hard effort" if hard else "Light effort")
    with acol:
        html(f"""
<div class="verdict" style="--v:{vcolor}">
<div class="eyebrow">Health verdict · {r.date:%A %d %b}</div>
<h3>{icon} {verdict}</h3>
<div class="v-meta"><span class="aqi-pill">AQI {r.aqi:.0f}</span>{badge(i)}<span class="chip">{profile}</span></div>
<div class="eyebrow">Typical 90% range</div>
<div class="range-track" style="--grad:{CPCB_GRADIENT}">
<div class="range-fill" style="left:{lo / 5}%;width:{max(hi - lo, 1) / 5}%"></div>
<div class="range-dot" style="left:{r.aqi / 5}%"></div>
</div>
<div class="range-lbl"><span>0</span><span style="color:#F8FAFC">Usually between {lo:.0f} and {hi:.0f}</span><span>500</span></div>
<div class="advice">{ADVICE[i][1 if sensitive else 0]}</div>
{'<div class="note">This date has already passed. Upload newer readings to plan ahead.</div>' if passed else ''}
</div>
""")

    f1, f2 = st.columns([3, 1])
    f1.caption("A simple guide based on the forecast CPCB band, not medical advice.")
    out = fc[["date", "aqi", "band", "err"]].round(0)
    f2.download_button("Download Forecast CSV", out.to_csv(index=False), "mumbai_aqi_forecast.csv",
                       **STRETCH)

# ---------- tab 2: history ----------
with t2:
    years = sorted(aqi.index.year.unique(), reverse=True)
    with card("hist_controls"):
        c0, c1, c2, c3 = st.columns(4)
        y = c0.selectbox("Year", years)
        s = aqi[aqi.index.year == y]
        kpi("Average AQI", f"{s.mean():.0f}", BANDS[band(s.mean())] + " on average", c1)
        kpi("Days above 100", f"{int((s > 100).sum())}", f"of {len(s)} recorded days", c2)
        kpi("Worst day", f"{s.max():.0f}", f"{s.idxmax():%d %b %Y}", c3)

    with card("heatmap"):
        grid = pd.DataFrame({"m": s.index.month, "d": s.index.day, "v": s.values}).pivot(index="m", columns="d", values="v")
        scale = []
        for lo_e, hi_e, col in zip([0] + EDGES, EDGES + [500], COLORS):
            scale += [[lo_e/500, col], [hi_e/500, col]]
        names = grid.apply(lambda c: c.map(lambda v: BANDS[band(v)] if pd.notna(v) else "No reading"))
        fig = go.Figure(go.Heatmap(z=grid.values, x=grid.columns, y=[pd.Timestamp(2000, m, 1).strftime("%b") for m in grid.index],
                                   colorscale=scale, zmin=0, zmax=500, xgap=3, ygap=3, showscale=False,
                                   customdata=names.values,
                                   hovertemplate="%{y} %{x}<br>AQI <b>%{z:.0f}</b> · %{customdata}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, dtick=1, tickfont=dict(size=10))
        fig.update_layout(title=f"Daily AQI, {y} (colour = CPCB band)", hovermode="closest")
        show(fig, 400)

    allv = pd.DataFrame({"year": aqi.index.year, "Month": aqi.index.month, "AQI": aqi.values,
                         "Band": [BANDS[band(v)] for v in aqi]})
    l, rcol = st.columns(2)
    with l:
        with card("box"):
            fig = px.box(allv, x="Month", y="AQI", title="Which months are worst")
            fig.update_traces(marker_color=CYAN, line_color=CYAN, fillcolor="rgba(56,189,248,.16)", marker_size=3)
            fig.update_xaxes(tickvals=list(range(1, 13)),
                             ticktext=[pd.Timestamp(2000, m, 1).strftime("%b") for m in range(1, 13)])
            fig.update_layout(hovermode="closest")
            show(fig)
    with rcol:
        with card("share"):
            share = pd.crosstab(allv.year, allv.Band, normalize="index") * 100
            share = share[[b for b in BANDS if b in share]]
            fig = px.bar(share, title="Share of recorded days in each band (%)",
                         color_discrete_map=dict(zip(BANDS, COLORS)))
            fig.update_traces(marker_line_width=0, hovertemplate="%{x}: %{y:.1f}%<extra>%{fullData.name}</extra>")
            fig.update_layout(barmode="stack", bargap=0.25, hovermode="closest")
            fig.update_xaxes(type="category", title_text="")
            fig.update_yaxes(ticksuffix="%", title_text="", range=[0, 100])
            show(fig)
    st.caption("Years with missing days (such as 2015, which starts in August) are not directly comparable.")

# ---------- tab 3: weather & what-if ----------
PRESETS = {"��️ Heavy Monsoon (+30mm rain)": (0.0, 30.0, 0.0),
           "��️ Strong Sea Breeze (+6 km/h wind)": (6.0, 0.0, 0.0),
           "��️ Stagnant Air (-4 km/h wind)": (-4.0, 0.0, 0.0),
           "↺ Reset Baseline": (0.0, 0.0, 0.0)}
for _k in ("dw", "rain", "dh"):
    st.session_state.setdefault(_k, 0.0)


def apply_preset(vals):
    st.session_state.dw, st.session_state.rain, st.session_state.dh = vals


with t3:
    with card("lab"):
        section("Scenario lab",
                "Pick a preset or fine-tune the sliders. This shows how the model responds to changed inputs. "
                "It is not proof of physical cause.")
        for pc, (label, vals) in zip(st.columns(len(PRESETS)), PRESETS.items()):
            pc.button(label, on_click=apply_preset, args=(vals,), **STRETCH, key=f"preset_{label}")
        s1, s2, s3 = st.columns(3)
        dw = s1.slider("Wind change (km/h)", -5.0, 10.0, step=0.5, key="dw")
        rain = s2.slider("Extra rain (mm)", 0.0, 50.0, step=2.0, key="rain")
        dh = s3.slider("Humidity change (points)", -20.0, 20.0, step=2.0, key="dh")
        wx = dict(base_wx)
        for k in ["wind_speed_mean", "wind_speed_10m_max"]:
            wx[k] = max(0, wx[k] + dw)
        wx["precipitation_sum"] += rain
        wx["rain_3d_sum"] += rain
        wx["humidity_mean"] = float(np.clip(wx["humidity_mean"] + dh, 0, 100))
        scen = forecast(wx)
        cmp = pd.DataFrame({"Date": fc.date, "Baseline": fc.aqi, "Scenario": scen})
        shift = float(np.mean(np.array(scen) - np.array(fc.aqi)))
        active = next((lbl for lbl, v in PRESETS.items() if v == (dw, rain, dh)), "Custom scenario")
        if active == "↺ Reset Baseline":
            active = "Baseline"
        if shift < -0.5:
            bc, bg, msg = "#4ADE80", "rgba(46,158,91,.1)", "cleaner air"
        elif shift > 0.5:
            bc, bg, msg = "#F87171", "rgba(209,59,50,.1)", "worse air"
        else:
            bc, bg, msg = MUTED, "rgba(148,163,184,.08)", "no meaningful change"
        html(f"""
<div class="banner" style="border-color:{bc}55;background:{bg}">
<b style="color:{bc}">{shift:+.0f}</b>
<div>Scenario changes the {len(H)}-day average AQI by <b style="color:{bc};font-size:.95rem">{shift:+.0f} points</b>
— {msg}. <span class="chip" style="margin-left:.4rem">{active}</span></div>
</div>
""")
        fig = px.line(cmp, x="Date", y=["Baseline", "Scenario"], markers=True,
                      color_discrete_map={"Baseline": GOLD, "Scenario": CYAN})
        fig.update_traces(line_width=2.5, marker_size=8)
        fig.update_traces(selector=dict(name="Baseline"), line_dash="dash")
        fig.update_yaxes(title_text="AQI")
        fig.update_xaxes(title_text="")
        show(fig, 300)

    l, rcol = st.columns([1.1, 1])
    with l:
        with card("corr"):
            corr = art["corr_summary"].rename(columns={"Raw_Correlation": "Including season",
                                                       "Deseasonalized_Anomaly_r": "Season removed"})
            corr["Feature"] = corr.Feature.map(lambda k: NAMES.get(k, k))
            fig = px.bar(corr, y="Feature", x=["Including season", "Season removed"], barmode="group", orientation="h",
                         title="Weather and AQI correlation",
                         color_discrete_map={"Including season": CYAN, "Season removed": GOLD})
            fig.update_layout(hovermode="closest", bargap=0.3)
            fig.update_xaxes(title_text="Correlation (r)", zeroline=True, zerolinecolor="rgba(148,163,184,.35)")
            fig.update_yaxes(title_text="")
            show(fig, 440)
    with rcol:
        with card("weather"):
            section("Mumbai weather, next 7 days", "From Open-Meteo, for context only. It does not feed the AQI forecast.")
            live = live_weather()
            if live is None:
                st.info("The weather service did not respond. Reload to try again.")
            else:
                live.columns = ["Date", "Max °C", "Min °C", "Rain mm", "Peak wind km/h"]
                disp = live.copy()
                disp["Date"] = pd.to_datetime(disp["Date"])
                for c in ["Max °C", "Min °C", "Rain mm", "Peak wind km/h"]:
                    disp[c] = disp[c].map(lambda v: f"{v:.1f}" if pd.notna(v) else "–")
                html(html_table(disp))

# ---------- tab 4: accuracy ----------
with t4:
    lb = art["leaderboard"]
    with card("acc_controls"):
        c1, c2 = st.columns(2)
        h = c1.selectbox("Test horizon (days ahead)", H, format_func=lambda v: f"+{v} day{'' if v == 1 else 's'} ahead")
        e = art["test_explorer"][h]
        y_true = np.array(e["y_true"])
        model_names = list(e["preds"])
        lstm_idx = next((i for i, m in enumerate(model_names) if "lstm" in m.lower()), 0)
        name = c2.selectbox("Model", model_names, index=lstm_idx)
    p = np.array(e["preds"][name])
    bt = np.array([band(v) for v in y_true])
    bp = np.array([band(v) for v in p])
    bad, flag = y_true > 100, p > 100
    k = st.columns(4)
    kpi("Average Error (MAE)", f"{np.abs(y_true - p).mean():.1f}", "AQI points, lower is better", k[0])
    kpi("Correct Band", f"{(bt == bp).mean():.0%}", "Predicted CPCB band matched", k[1])
    kpi("Days >100 Caught", f"{(bad & flag).sum() / max(bad.sum(), 1):.0%}", f"{int(bad.sum())} unhealthy days in test", k[2])
    kpi("Alerts That Were Right", f"{(bad & flag).sum() / max(flag.sum(), 1):.0%}", f"{int(flag.sum())} alerts raised", k[3])

    l, rcol = st.columns([1.6, 1])
    with l:
        with card("ts"):
            ts = pd.DataFrame({"Date": pd.to_datetime(e["dates"]), "Actual": y_true, "Predicted": p})
            fig = px.line(ts, x="Date", y=["Actual", "Predicted"], title=f"Actual vs. predicted · {name}",
                          color_discrete_map={"Actual": CYAN, "Predicted": GOLD})
            fig.update_traces(line_width=1.8)
            fig.update_xaxes(title_text="")
            fig.update_yaxes(title_text="AQI")
            show(fig, 520)
    with rcol:
        with card("lb"):
            rank = lb[lb.Horizon == h].sort_values("MAE")
            fig = go.Figure(go.Bar(x=rank.MAE, y=rank.Model, orientation="h",
                                   marker=dict(color=[CYAN if m == name else SLATE for m in rank.Model]),
                                   text=[f"{v:.1f}" for v in rank.MAE], textposition="outside",
                                   textfont=dict(family="JetBrains Mono, monospace", color="#E2E8F0", size=11),
                                   hovertemplate="%{y}: MAE %{x:.2f}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="All models, average error (lower is better)", hovermode="closest")
            fig.update_xaxes(title_text="MAE")
            show(fig, 520)

    l, rcol = st.columns(2)
    with l:
        with card("cm"):
            section("Confusion matrix", "Rows are actual, columns are predicted. Diagonal = correct band.")
            cm = pd.crosstab(pd.Series([BANDS[i] for i in bt], name="Actual"),
                             pd.Series([BANDS[i] for i in bp], name="Predicted"))
            cm = cm.loc[[b for b in BANDS if b in cm.index], [b for b in BANDS if b in cm.columns]]
            peak = max(int(cm.values.max()), 1)
            head = "".join(f"<th>{c}</th>" for c in cm.columns)
            rows = ""
            for actual, row in cm.iterrows():
                cells = ""
                for pred_b, v in row.items():
                    alpha = 0.08 + 0.62 * v / peak if v else 0
                    tint = "56,189,248" if actual == pred_b else "209,59,50"
                    cells += f'<td style="background:rgba({tint},{alpha:.2f})">{v}</td>'
                dot = COLORS[BANDS.index(actual)]
                rows += f'<tr><th class="rowh"><span style="color:{dot}">●</span> {actual}</th>{cells}</tr>'
            html(f'<div class="tbl-wrap"><table class="tbl cm"><thead><tr><th class="rowh">Actual ↓ / Pred →</th>{head}</tr></thead>'
                 f'<tbody>{rows}</tbody></table></div>')
    with rcol:
        with card("boot"):
            section("Is the gain real?", "14-day block bootstrap, 95% interval.")
            b = art["bootstrap_df"]
            html(html_table(b[(b.Block == 14) & (b.Horizon == f"+{h}d")].drop(columns="Block")))

# ---------- tab 5: about ----------
with t5:
    html(f"""
<div class="info-grid">
<div class="info"><h4>🗂️ Data</h4><p>CPCB daily AQI, IMD Santacruz and Colaba weather, with ERA5 filling gaps and adding some variables.</p></div>
<div class="info"><h4>📈 Live forecast</h4><p>Ridge regression predicting the change in AQI. It is not the deep model that won validation.</p></div>
<div class="info"><h4>🧪 Test period</h4><p>{meta['test_period']}.</p></div>
<div class="info"><h4>📏 Error range</h4><p>90th percentile of V2 Ridge test errors. The live model is refit on all data, so treat it as a guide.</p></div>
<div class="info"><h4>⚠️ Limits</h4><p>One city-wide value, no station detail, no pollutant breakdown, and sudden spikes are hard to predict.</p></div>
<div class="info"><h4>🕒 Data freshness</h4><p>Latest CPCB reading is from {origin:%d %b %Y} ({age_txt} old). Forecasts count forward from that day.</p></div>
</div>
""")
    section("Frequently asked questions")
    with st.expander("How reliable is the 90% error range?"):
        st.markdown(f"It is the 90th percentile of absolute errors that V2 Ridge made during the held-out test period "
                    f"(**{meta['test_period']}**). In roughly 9 of 10 test days the true AQI landed inside the band. "
                    "Because the live model is refit on all data, treat it as a realistic guide rather than a guarantee.")
    with st.expander("Why does the live forecast use Ridge instead of LSTM?"):
        st.markdown("The LSTM scored best in validation, but Ridge is small, fast, transparent and stable when it is refit "
                    "on new readings. It predicts the *change* in AQI from today, which keeps it well-behaved. You can "
                    "compare every model side by side in **How accurate is it**.")
    with st.expander("How do I update the dashboard with today's CPCB data?"):
        st.markdown(f"Upload a CSV in the sidebar with two columns, `date` (YYYY-MM-DD) and `aqi`. New rows are merged "
                    f"over the bundled history and the forecast restarts from the newest date. Your data is currently "
                    f"**{age_txt} old** (latest reading {origin:%d %b %Y}).")
    with st.expander("Does the live weather forecast change the AQI prediction?"):
        st.markdown("No. The 7-day Open-Meteo table is context only. The model uses the last bundled weather day; use the "
                    "**Scenario lab** to see how different wind, rain or humidity would shift the forecast.")
