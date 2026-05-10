import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

# ─── Page Config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Accident Severity Predictor",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Global CSS ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root tokens ── */
:root {
    --accent: #FF5722;
    --accent-dim: rgba(255,87,34,0.12);
    --accent-glow: rgba(255,87,34,0.25);
    --bg-deep: #0D0D0F;
    --bg-card: #16161A;
    --bg-surface: #1E1E24;
    --border: rgba(255,255,255,0.07);
    --text-pri: #F0EEE8;
    --text-sec: #888880;
    --green: #22C55E;
    --yellow: #EAB308;
    --red: #EF4444;
    --radius: 14px;
}

/* ── Base reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    background-color: var(--bg-deep) !important;
    color: var(--text-pri) !important;
}

/* ── App background ── */
.stApp { background-color: var(--bg-deep) !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--bg-card) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stSlider > label,
[data-testid="stSidebar"] .stSelectbox > label,
[data-testid="stSidebar"] label {
    color: var(--text-sec) !important;
    font-size: 11px !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    font-weight: 500 !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stSidebar"] .stSlider [data-testid="stThumbValue"] {
    color: var(--accent) !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-pri) !important;
}
[data-testid="stSidebar"] [data-baseweb="slider"] [data-testid="stSlider"] {
    background: var(--accent) !important;
}

/* ── Sidebar button ── */
[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    letter-spacing: 0.05em !important;
    padding: 14px 0 !important;
    margin-top: 16px !important;
    transition: opacity 0.2s !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    opacity: 0.88 !important;
}

/* ── Main content headings ── */
h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* ── Matplotlib figure bg ── */
.stPlotly, .stPyplot { background: transparent !important; }

/* ── Hide default streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Load Model ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    return pickle.load(open("model.pkl", "rb"))

model = load_model()

# ─── MAPPINGS ─────────────────────────────────────────────
yes_no_map = {"No": 0, "Yes": 1}
smoke_map = {"No": 0, "Yes": 2}
bike_condition_map = {"Good": 0, "Average": 1, "Poor": 2}
road_type_map = {"Highway": 0, "City Road": 1, "Rural Road": 2, "Expressway": 3}
road_condition_map = {"Dry": 0, "Wet": 1, "Under Construction": 2, "Damaged": 3}
weather_map = {"Clear": 0, "Rainy": 1, "Foggy": 2, "Stormy": 3, "Night": 4}
time_map = {"Morning": 0, "Afternoon": 1, "Evening": 2, "Night": 3}

# ─── HEADER ──────────────────────────────────────────────────
st.markdown("""
<div style="padding: 2.5rem 0 1.5rem; border-bottom: 1px solid rgba(255,255,255,0.06); margin-bottom: 2rem;">
    <div style="display:flex; align-items:center; gap:14px; margin-bottom:6px;">
        <div style="width:42px;height:42px;border-radius:10px;background:rgba(255,87,34,0.15);
                    display:flex;align-items:center;justify-content:center;font-size:22px;">🏍️</div>
        <h1 style="margin:0;font-size:28px;font-weight:800;letter-spacing:-0.02em;color:#F0EEE8;">
            Accident Severity Predictor
        </h1>
    </div>
    <p style="margin:0 0 0 56px;font-size:13px;color:#888880;letter-spacing:0.02em;">
        XGBoost · SHAP Explainability · Real-time Risk Assessment
    </p>
</div>
""", unsafe_allow_html=True)

# ─── SIDEBAR ──────────────────────────────────────────────────
st.sidebar.markdown("""
<div style="padding:16px 0 12px;">
    <p style="font-family:'Syne',sans-serif;font-size:18px;font-weight:700;
               color:#F0EEE8;margin:0 0 2px;">Input Parameters</p>
    <p style="font-size:11px;color:#888880;margin:0;letter-spacing:0.04em;">
        CONFIGURE SCENARIO
    </p>
</div>
<hr style="border:none;border-top:1px solid rgba(255,255,255,0.07);margin:0 0 16px;">
""", unsafe_allow_html=True)

st.sidebar.markdown('<p style="font-size:10px;color:#888880;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:4px;">Rider Profile</p>', unsafe_allow_html=True)
biker_age = st.sidebar.slider("Biker Age", 16, 80, 25)
riding_experience = st.sidebar.slider("Riding Experience (yrs)", 0, 50, 5)

st.sidebar.markdown('<p style="font-size:10px;color:#888880;letter-spacing:0.1em;text-transform:uppercase;margin:14px 0 4px;">Rider Behavior</p>', unsafe_allow_html=True)
talk = yes_no_map[st.sidebar.selectbox("Talk While Riding", ["No", "Yes"])]
smoke = smoke_map[st.sidebar.selectbox("Smoke While Riding", ["No", "Yes"])]
helmet = yes_no_map[st.sidebar.selectbox("Wearing Helmet", ["Yes", "No"])]
license = yes_no_map[st.sidebar.selectbox("Valid License", ["Yes", "No"])]
alcohol = st.sidebar.slider("Alcohol Level (0–1)", 0.0, 1.0, 0.0, step=0.01)

st.sidebar.markdown('<p style="font-size:10px;color:#888880;letter-spacing:0.1em;text-transform:uppercase;margin:14px 0 4px;">Vehicle & Speed</p>', unsafe_allow_html=True)
bike_condition = bike_condition_map[st.sidebar.selectbox("Bike Condition", ["Good", "Average", "Poor"])]
speed_limit = st.sidebar.slider("Speed Limit (km/h)", 20, 120, 60)
bike_speed = st.sidebar.slider("Bike Speed (km/h)", 0, 180, 50)

st.sidebar.markdown('<p style="font-size:10px;color:#888880;letter-spacing:0.1em;text-transform:uppercase;margin:14px 0 4px;">Road & Environment</p>', unsafe_allow_html=True)
road_type = road_type_map[st.sidebar.selectbox("Road Type", ["Highway", "City Road", "Rural Road", "Expressway"])]
road_condition = road_condition_map[st.sidebar.selectbox("Road Condition", ["Dry", "Wet", "Under Construction", "Damaged"])]
weather = weather_map[st.sidebar.selectbox("Weather", ["Clear", "Rainy", "Foggy", "Stormy", "Night"])]
time = time_map[st.sidebar.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])]
traffic_density = st.sidebar.slider("Traffic Density (0–10)", 0.0, 10.0, 5.0, step=0.1)
vehicles = st.sidebar.slider("Vehicles Involved", 1, 10, 2)

predict = st.sidebar.button("⚡  Run Prediction")

# ─── IDLE STATE ───────────────────────────────────────────────
if not predict:
    st.markdown("""
    <div style="text-align:center;padding:80px 0 60px;">
        <div style="font-size:56px;margin-bottom:20px;opacity:0.4;">🏍️</div>
        <p style="font-size:22px;font-family:'Syne',sans-serif;font-weight:600;
                  color:rgba(240,238,232,0.35);margin:0 0 8px;">
            Configure inputs, then run prediction
        </p>
        <p style="font-size:13px;color:rgba(136,136,128,0.6);margin:0;">
            Set parameters in the sidebar and click <strong style="color:rgba(255,87,34,0.7);">Run Prediction</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

# ─── PREDICTION ───────────────────────────────────────────────
if predict:
    input_data = pd.DataFrame([{
        "Biker_Age": biker_age,
        "Riding_Experience": riding_experience,
        "Talk_While_Riding": talk,
        "Smoke_While_Riding": smoke,
        "Wearing_Helmet": helmet,
        "Valid_Driving_License": license,
        "Bike_Condition": bike_condition,
        "Road_Type": road_type,
        "Road_condition": road_condition,
        "Weather": weather,
        "Time_of_Day": time,
        "Traffic_Density": traffic_density,
        "Speed_Limit": speed_limit,
        "Bike_Speed": bike_speed,
        "Number_of_Vehicles": vehicles,
        "Biker_Alcohol": alcohol
    }])

    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0]
    labels = ["No Accident", "Moderate", "Severe"]

    # Colors per class
    risk_cfg = {
        0: {"color": "#22C55E", "bg": "rgba(34,197,94,0.10)", "border": "rgba(34,197,94,0.25)", "badge": "🟢 LOW RISK",    "icon": "✅"},
        1: {"color": "#EAB308", "bg": "rgba(234,179,8,0.10)",  "border": "rgba(234,179,8,0.25)",  "badge": "🟡 MEDIUM RISK", "icon": "⚠️"},
        2: {"color": "#EF4444", "bg": "rgba(239,68,68,0.10)",  "border": "rgba(239,68,68,0.25)",  "badge": "🔴 HIGH RISK",   "icon": "🚨"},
    }
    cfg = risk_cfg[pred]

    # ── TOP RESULT CARD ──────────────────────────────────────
    st.markdown(f"""
    <div style="background:{cfg['bg']};border:1px solid {cfg['border']};border-radius:16px;
                padding:28px 32px;margin-bottom:28px;display:flex;
                align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;">
        <div>
            <p style="font-size:11px;letter-spacing:0.12em;text-transform:uppercase;
                      color:{cfg['color']};margin:0 0 6px;font-weight:600;">{cfg['badge']}</p>
            <p style="font-family:'Syne',sans-serif;font-size:36px;font-weight:800;
                      margin:0 0 4px;color:#F0EEE8;">{labels[pred]}</p>
            <p style="font-size:13px;color:#888880;margin:0;">
                Model confidence: <span style="color:{cfg['color']};font-weight:600;">
                {prob[pred]*100:.1f}%</span>
            </p>
        </div>
        <div style="font-size:52px;">{cfg['icon']}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── PROBABILITY BARS ─────────────────────────────────────
    st.markdown("""
    <p style="font-family:'Syne',sans-serif;font-size:16px;font-weight:700;
               color:#F0EEE8;margin:0 0 16px;">Class Probabilities</p>
    """, unsafe_allow_html=True)

    prob_colors = ["#22C55E", "#EAB308", "#EF4444"]
    prob_labels = ["No Accident", "Moderate", "Severe"]

    for i, (lbl, p, col) in enumerate(zip(prob_labels, prob, prob_colors)):
        active = "font-weight:700;" if i == pred else ""
        st.markdown(f"""
        <div style="margin-bottom:14px;">
            <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
                <span style="font-size:13px;color:#F0EEE8;{active}">{lbl}</span>
                <span style="font-size:13px;color:{col};font-weight:600;">{p*100:.1f}%</span>
            </div>
            <div style="background:rgba(255,255,255,0.05);border-radius:4px;height:6px;overflow:hidden;">
                <div style="width:{p*100:.1f}%;height:100%;background:{col};
                             border-radius:4px;transition:width 0.5s;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border:none;border-top:1px solid rgba(255,255,255,0.06);margin:28px 0;'>", unsafe_allow_html=True)

    # ── SHAP WATERFALL ───────────────────────────────────────
    st.markdown("""
    <p style="font-family:'Syne',sans-serif;font-size:16px;font-weight:700;
               color:#F0EEE8;margin:0 0 4px;">Feature Impact (SHAP)</p>
    <p style="font-size:12px;color:#888880;margin:0 0 20px;">
        What pushed the model toward this prediction
    </p>
    """, unsafe_allow_html=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)
    shap_values = np.array(shap_values)

    if shap_values.ndim == 3:
        sv = shap_values[0, :, pred]
        base_val = explainer.expected_value[pred]
    elif isinstance(shap_values, list):
        sv = shap_values[pred][0]
        base_val = explainer.expected_value[pred]
    else:
        sv = shap_values[0]
        base_val = explainer.expected_value

    exp = shap.Explanation(
        values=sv,
        base_values=base_val,
        data=input_data.iloc[0],
        feature_names=input_data.columns.tolist()
    )

    # Style matplotlib for dark theme
    plt.rcParams.update({
        "figure.facecolor":  "#16161A",
        "axes.facecolor":    "#16161A",
        "axes.edgecolor":    "none",
        "text.color":        "#C8C6BE",
        "axes.labelcolor":   "#C8C6BE",
        "xtick.color":       "#888880",
        "ytick.color":       "#C8C6BE",
        "grid.color":        "#1E1E24",
        "font.family":       "sans-serif",
        "font.size":         11,
    })

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#16161A")
    shap.waterfall_plot(exp, show=False, max_display=12)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("<hr style='border:none;border-top:1px solid rgba(255,255,255,0.06);margin:28px 0;'>", unsafe_allow_html=True)

    # ── INPUT SUMMARY GRID ────────────────────────────────────
    st.markdown("""
    <p style="font-family:'Syne',sans-serif;font-size:16px;font-weight:700;
               color:#F0EEE8;margin:0 0 16px;">Input Summary</p>
    """, unsafe_allow_html=True)

    summary = {
        "🧑 Age": biker_age,
        "🏍 Experience": f"{riding_experience} yrs",
        "⛑ Helmet": "Yes" if helmet else "No",
        "📄 License": "Yes" if license else "No",
        "🍺 Alcohol": f"{alcohol:.2f}",
        "📍 Speed": f"{bike_speed} km/h",
        "🚦 Limit": f"{speed_limit} km/h",
        "🚗 Vehicles": vehicles,
        "🛣 Road": list(road_type_map.keys())[road_type],
        "☁️ Weather": list(weather_map.keys())[weather],
        "🕐 Time": list(time_map.keys())[time],
        "🌀 Traffic": f"{traffic_density:.1f}/10",
    }

    cols = st.columns(4)
    for i, (k, v) in enumerate(summary.items()):
        with cols[i % 4]:
            st.markdown(f"""
            <div style="background:#1E1E24;border:1px solid rgba(255,255,255,0.06);
                        border-radius:10px;padding:14px 16px;margin-bottom:12px;">
                <p style="font-size:11px;color:#888880;margin:0 0 4px;
                          text-transform:uppercase;letter-spacing:0.07em;">{k}</p>
                <p style="font-size:16px;font-weight:600;color:#F0EEE8;margin:0;">{v}</p>
            </div>
            """, unsafe_allow_html=True)