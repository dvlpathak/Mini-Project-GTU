# ============================================================
# Traffic Accident Severity Prediction — Dashboard
# File: app/dashboard.py
# Run: python -m streamlit run app/dashboard.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib, os, warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Accident Severity Predictor",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* ── Dark gradient background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0a1a 0%, #1a1a3e 100%) !important;
    border-right: 2px solid rgba(100,160,255,0.2);
}
[data-testid="stSidebar"] * { color: #e0e8ff !important; }
[data-testid="stSidebar"] .stRadio label {
    font-size: 1rem !important;
    padding: 8px 4px !important;
    letter-spacing: 0.3px;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(100,160,255,0.3) !important;
}

/* ── Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border: 1px solid rgba(100,160,255,0.4);
    border-radius: 24px;
    padding: 48px 36px 36px 36px;
    text-align: center;
    margin-bottom: 32px;
    box-shadow: 0 8px 40px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.05);
}
.hero-icon { font-size: 4.5rem; margin-bottom: 12px; display: block; }
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.2;
    margin-bottom: 10px;
    text-shadow: 0 2px 20px rgba(100,160,255,0.6);
    letter-spacing: -0.5px;
}
.hero-subtitle {
    font-size: 1.1rem;
    color: #90b8ff;
    font-weight: 500;
    margin-bottom: 20px;
    letter-spacing: 0.5px;
}
.hero-tags { display: flex; justify-content: center; gap: 12px; flex-wrap: wrap; margin-top: 16px; }
.hero-tag {
    background: rgba(100,160,255,0.15);
    border: 1px solid rgba(100,160,255,0.35);
    color: #a0c8ff;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}

/* ── Metric Cards ── */
.metric-row { display: flex; gap: 16px; margin-bottom: 28px; flex-wrap: wrap; }
.metric-card {
    flex: 1;
    min-width: 160px;
    border-radius: 16px;
    padding: 22px 20px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 16px 16px 0 0;
}
.mc-total  { background: linear-gradient(135deg, #1e3a5f, #2d5a8e); }
.mc-total::before  { background: #64a0ff; }
.mc-slight { background: linear-gradient(135deg, #1a3a1a, #2d6b2d); }
.mc-slight::before { background: #4caf50; }
.mc-serious{ background: linear-gradient(135deg, #3a2a00, #7a5500); }
.mc-serious::before{ background: #ffc107; }
.mc-fatal  { background: linear-gradient(135deg, #3a0f0f, #6b1a1a); }
.mc-fatal::before  { background: #f44336; }
.metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: rgba(255,255,255,0.65);
    margin-bottom: 8px;
}
.metric-value {
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1;
}
.metric-icon { font-size: 1.4rem; margin-bottom: 6px; display: block; }

/* ── Section titles ── */
.section-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 20px;
    padding-bottom: 10px;
    border-bottom: 2px solid rgba(100,160,255,0.3);
    letter-spacing: 0.3px;
}

/* ── Info box ── */
.info-box {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(100,160,255,0.2);
    border-radius: 16px;
    padding: 24px;
    color: #d0e4ff;
    font-size: 0.97rem;
    line-height: 1.8;
}
.info-box b { color: #a0c8ff; }

/* ── Prediction result ── */
.result-box {
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    margin-bottom: 20px;
}
.result-slight  { background: linear-gradient(135deg, #1a3a1a, #2d7a2d); border: 2px solid #4caf50; }
.result-serious { background: linear-gradient(135deg, #3a2a00, #8a6200); border: 2px solid #ffc107; }
.result-fatal   { background: linear-gradient(135deg, #3a0a0a, #8a1a1a); border: 2px solid #f44336; }
.result-icon  { font-size: 4rem; display: block; margin-bottom: 10px; }
.result-label { font-size: 2rem; font-weight: 800; color: #fff; margin-bottom: 6px; }
.result-conf  { font-size: 1rem; color: rgba(255,255,255,0.7); font-weight: 500; }

/* ── Plotly charts background ── */
.js-plotly-plot { border-radius: 16px !important; }

/* ── Streamlit overrides ── */
div[data-testid="stMetric"] { background: transparent !important; }
.stSelectbox label, .stSlider label, .stNumberInput label {
    color: #c0d8ff !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}
h1,h2,h3 { color: #ffffff !important; }
p { color: #c0d4f0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Load Data & Model ────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("data/RTA_Dataset.csv")

@st.cache_resource
def load_model():
    model         = joblib.load("outputs/best_model.pkl")
    encoders      = joblib.load("outputs/label_encoders.pkl")
    feature_names = joblib.load("outputs/feature_names.pkl")
    model_name    = joblib.load("outputs/best_model_name.pkl")
    return model, encoders, feature_names, model_name

df = load_data()
model, encoders, feature_names, model_name = load_model()

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 10px 0;">
        <div style="font-size:3.5rem; margin-bottom:6px;">🚦</div>
        <div style="font-size:1.1rem; font-weight:800; color:#ffffff; letter-spacing:1px;">TRAFFIC AI</div>
        <div style="font-size:0.72rem; color:#90b8ff; margin-top:4px; letter-spacing:2px;">SEVERITY PREDICTOR</div>
    </div>
    <hr style="border-color:rgba(100,160,255,0.25); margin: 12px 0 20px 0;">
    <div style="font-size:0.72rem; color:#7090c0; letter-spacing:2px; padding: 0 4px 10px 4px;">
        📌 NAVIGATE
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
    "",
    ["Home", "Data Analysis", "Predict Severity", "Model Performance"],
    label_visibility="collapsed"
)

    st.markdown("""
    <hr style="border-color:rgba(100,160,255,0.15); margin: 20px 0 16px 0;">
    <div style="font-size:0.72rem; color:#506090; text-align:center; line-height:1.8;">
        <b style="color:#7090c0;">GTU Mini Project</b><br>
        Data Science | 2025–26<br>
        DS02080041
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════
if "Home" in page:

    # Hero Banner
    st.markdown("""
    <div class="hero-banner">
        <span class="hero-icon">🚦</span>
        <div class="hero-title">Traffic Violation Severity<br>Prediction System</div>
       
    """, unsafe_allow_html=True)

     # Info Tags Row
    t1, t2, t3, t4, t5 = st.columns(5)
    with t1:
        st.markdown('<div style="background:rgba(100,160,255,0.15);border:1px solid rgba(100,160,255,0.35);border-radius:20px;padding:8px;text-align:center;color:#a0c8ff;font-size:0.82rem;font-weight:600;">🗂️ 12,316 Records</div>', unsafe_allow_html=True)
    with t2:
        st.markdown('<div style="background:rgba(100,160,255,0.15);border:1px solid rgba(100,160,255,0.35);border-radius:20px;padding:8px;text-align:center;color:#a0c8ff;font-size:0.82rem;font-weight:600;">🧠 Random Forest</div>', unsafe_allow_html=True)
    with t3:
        st.markdown('<div style="background:rgba(100,160,255,0.15);border:1px solid rgba(100,160,255,0.35);border-radius:20px;padding:8px;text-align:center;color:#a0c8ff;font-size:0.82rem;font-weight:600;">📊 74% Accuracy</div>', unsafe_allow_html=True)
    with t4:
        st.markdown('<div style="background:rgba(100,160,255,0.15);border:1px solid rgba(100,160,255,0.35);border-radius:20px;padding:8px;text-align:center;color:#a0c8ff;font-size:0.82rem;font-weight:600;">🔍 SHAP Explainability</div>', unsafe_allow_html=True)
    with t5:
        st.markdown('<div style="background:rgba(100,160,255,0.15);border:1px solid rgba(100,160,255,0.35);border-radius:20px;padding:8px;text-align:center;color:#a0c8ff;font-size:0.82rem;font-weight:600;">🇮🇳 RTA Dataset</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Metric Cards
    slight  = int((df['Accident_severity'] == 'Slight Injury').sum())
    serious = int((df['Accident_severity'] == 'Serious Injury').sum())
    fatal   = int((df['Accident_severity'] == 'Fatal injury').sum())

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card mc-total">
            <span class="metric-icon">📁</span>
            <div class="metric-label">Total Records</div>
            <div class="metric-value">{len(df):,}</div>
        </div>
        <div class="metric-card mc-slight">
            <span class="metric-icon">🟢</span>
            <div class="metric-label">Slight Injury</div>
            <div class="metric-value">{slight:,}</div>
        </div>
        <div class="metric-card mc-serious">
            <span class="metric-icon">🟡</span>
            <div class="metric-label">Serious Injury</div>
            <div class="metric-value">{serious:,}</div>
        </div>
        <div class="metric-card mc-fatal">
            <span class="metric-icon">🔴</span>
            <div class="metric-label">Fatal Injury</div>
            <div class="metric-value">{fatal:,}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # About + Chart
    col_a, col_b = st.columns([1, 1], gap="large")

    with col_a:
        st.markdown('<div class="section-title">📌 About This Project</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            This system predicts the <b>severity of road traffic accidents</b>
            using Machine Learning trained on the <b>RTA Dataset (12,316 records)</b>.<br><br>
            <b>Features used:</b><br>
            🕐 Time of day &amp; Day of week<br>
            👤 Driver age, gender, experience<br>
            🚗 Vehicle type &amp; movement<br>
            🌧️ Weather &amp; road surface conditions<br>
            💥 Type of collision &amp; cause<br><br>
            <b>Predicts one of three outcomes:</b><br>
            🟢 Slight Injury &nbsp;·&nbsp; 🟡 Serious Injury &nbsp;·&nbsp; 🔴 Fatal Injury
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-title">📊 Severity Distribution</div>', unsafe_allow_html=True)
        vc = df['Accident_severity'].value_counts()
        fig = px.pie(
            values=vc.values,
            names=vc.index,
            color_discrete_sequence=['#4caf50', '#ffc107', '#f44336'],
            hole=0.5
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', family='Poppins', size=13),
            height=320,
            margin=dict(t=10, b=10, l=10, r=10),
            legend=dict(font=dict(size=13, color='white'))
        )
        fig.update_traces(textfont=dict(size=14, color='white'))
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 2 — DATA ANALYSIS
# ══════════════════════════════════════════════════════════════
elif "Data Analysis" in page:

    st.markdown("""
    <div style="margin-bottom:24px;">
        <div class="hero-title" style="font-size:2rem; text-align:left;">📊 Data Analysis</div>
    </div>
    """, unsafe_allow_html=True)

    df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.hour

    CHART_STYLE = dict(
        paper_bgcolor='rgba(15,20,50,0.8)',
        plot_bgcolor='rgba(15,20,50,0.8)',
        font=dict(color='white', family='Poppins', size=12),
        margin=dict(t=50, b=40, l=40, r=20),
        title_font=dict(size=15, color='#a0c8ff'),
    )

    tab1, tab2, tab3 = st.tabs(["⏰  Time Analysis", "🌍  Conditions", "🚗  Vehicle & Driver"])

    with tab1:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            hc = df['Hour'].value_counts().sort_index().reset_index()
            hc.columns = ['Hour', 'Count']
            fig = px.bar(hc, x='Hour', y='Count', title="Accidents by Hour of Day",
                         color='Count', color_continuous_scale='Blues')
            fig.update_layout(**CHART_STYLE)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
            dc = df['Day_of_week'].value_counts().reindex(day_order).reset_index()
            dc.columns = ['Day','Count']
            fig = px.bar(dc, x='Day', y='Count', title="Accidents by Day of Week",
                         color='Count', color_continuous_scale='Purples')
            fig.update_layout(**CHART_STYLE, xaxis_tickangle=-30)
            st.plotly_chart(fig, use_container_width=True)

        dhs = df.groupby(['Hour','Accident_severity']).size().reset_index(name='Count')
        fig = px.bar(dhs, x='Hour', y='Count', color='Accident_severity',
                     title="Accident Severity by Hour of Day",
                     color_discrete_map={'Slight Injury':'#4caf50','Serious Injury':'#ffc107','Fatal injury':'#f44336'})
        fig.update_layout(**CHART_STYLE)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            wc = df.groupby(['Weather_conditions','Accident_severity']).size().reset_index(name='Count')
            fig = px.bar(wc, x='Weather_conditions', y='Count', color='Accident_severity',
                         title="Severity by Weather Conditions",
                         color_discrete_map={'Slight Injury':'#4caf50','Serious Injury':'#ffc107','Fatal injury':'#f44336'})
            fig.update_layout(**CHART_STYLE, xaxis_tickangle=-30)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            lc = df.groupby(['Light_conditions','Accident_severity']).size().reset_index(name='Count')
            fig = px.bar(lc, x='Light_conditions', y='Count', color='Accident_severity',
                         title="Severity by Light Conditions",
                         color_discrete_map={'Slight Injury':'#4caf50','Serious Injury':'#ffc107','Fatal injury':'#f44336'})
            fig.update_layout(**CHART_STYLE, xaxis_tickangle=-20)
            st.plotly_chart(fig, use_container_width=True)

        rc = df.groupby(['Road_surface_conditions','Accident_severity']).size().reset_index(name='Count')
        fig = px.bar(rc, x='Road_surface_conditions', y='Count', color='Accident_severity',
                     title="Severity by Road Surface Condition",
                     color_discrete_map={'Slight Injury':'#4caf50','Serious Injury':'#ffc107','Fatal injury':'#f44336'})
        fig.update_layout(**CHART_STYLE)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            ac = df.groupby(['Age_band_of_driver','Accident_severity']).size().reset_index(name='Count')
            fig = px.bar(ac, x='Age_band_of_driver', y='Count', color='Accident_severity',
                         title="Severity by Driver Age Group",
                         color_discrete_map={'Slight Injury':'#4caf50','Serious Injury':'#ffc107','Fatal injury':'#f44336'})
            fig.update_layout(**CHART_STYLE)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            tc = df['Cause_of_accident'].value_counts().head(8).reset_index()
            tc.columns = ['Cause','Count']
            fig = px.bar(tc, x='Count', y='Cause', orientation='h',
                         title="Top 8 Causes of Accidents",
                         color='Count', color_continuous_scale='Oranges')
            fig.update_layout(**CHART_STYLE)
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 3 — PREDICT SEVERITY
# ══════════════════════════════════════════════════════════════
elif "Predict" in page:

    st.markdown("""
    <div style="margin-bottom:8px;">
        <div class="hero-title" style="font-size:2rem; text-align:left;">🤖 Predict Accident Severity</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f'<p style="color:#90b8ff; margin-bottom:24px;">Model: <b style="color:#a0d8ff;">{model_name}</b> — Fill in the details below and click Predict.</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown('<div class="section-title" style="font-size:1rem;">🕐 Time & Location</div>', unsafe_allow_html=True)
        hour       = st.slider("Hour of Day", 0, 23, 8)
        day_num    = st.selectbox("Day of Week", list(range(7)),
                                   format_func=lambda x: ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'][x])
        is_peak    = 1 if (7 <= hour <= 10 or 16 <= hour <= 20) else 0
        is_night   = 1 if (hour >= 21 or hour <= 5) else 0
        is_weekend = 1 if day_num >= 5 else 0
        st.markdown(f"""
        <div style="background:rgba(100,160,255,0.1); border-radius:10px; padding:10px 14px; font-size:0.82rem; color:#a0c8ff; margin:8px 0;">
            {'🔴 Peak Hour' if is_peak else '🟢 Off Peak'} &nbsp;|&nbsp;
            {'🌙 Night' if is_night else '☀️ Day'} &nbsp;|&nbsp;
            {'📅 Weekend' if is_weekend else '💼 Weekday'}
        </div>
        """, unsafe_allow_html=True)
        n_vehicles = st.number_input("Vehicles Involved", 1, 10, 2)
        n_casualty = st.number_input("No. of Casualties", 0, 20, 1)

    with col2:
        st.markdown('<div class="section-title" style="font-size:1rem;">👤 Driver & Vehicle</div>', unsafe_allow_html=True)
        age_driver = st.selectbox("Driver Age Band",    df['Age_band_of_driver'].dropna().unique().tolist())
        sex_driver = st.selectbox("Driver Gender",      df['Sex_of_driver'].dropna().unique().tolist())
        drive_exp  = st.selectbox("Driving Experience", df['Driving_experience'].dropna().unique().tolist())
        veh_type   = st.selectbox("Type of Vehicle",    df['Type_of_vehicle'].dropna().unique().tolist())
        veh_move   = st.selectbox("Vehicle Movement",   df['Vehicle_movement'].dropna().unique().tolist())

    with col3:
        st.markdown('<div class="section-title" style="font-size:1rem;">🌍 Road & Environment</div>', unsafe_allow_html=True)
        area       = st.selectbox("Area",               df['Area_accident_occured'].dropna().unique().tolist())
        lanes      = st.selectbox("Lanes/Medians",      df['Lanes_or_Medians'].dropna().unique().tolist())
        road_align = st.selectbox("Road Alignment",     df['Road_allignment'].dropna().unique().tolist())
        junction   = st.selectbox("Junction Type",      df['Types_of_Junction'].dropna().unique().tolist())
        road_surf  = st.selectbox("Road Surface Type",  df['Road_surface_type'].dropna().unique().tolist())
        road_cond  = st.selectbox("Road Condition",     df['Road_surface_conditions'].dropna().unique().tolist())
        light      = st.selectbox("Light Conditions",   df['Light_conditions'].dropna().unique().tolist())
        weather    = st.selectbox("Weather",            df['Weather_conditions'].dropna().unique().tolist())
        collision  = st.selectbox("Type of Collision",  df['Type_of_collision'].dropna().unique().tolist())
        cause      = st.selectbox("Cause of Accident",  df['Cause_of_accident'].dropna().unique().tolist())

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔍  PREDICT ACCIDENT SEVERITY", use_container_width=True)

    if predict_btn:
        raw = {
            'Hour': hour, 'Day_num': day_num,
            'Is_peak_hour': is_peak, 'Is_night': is_night, 'Is_weekend': is_weekend,
            'Age_band_of_driver': age_driver, 'Sex_of_driver': sex_driver,
            'Driving_experience': drive_exp, 'Type_of_vehicle': veh_type,
            'Area_accident_occured': area, 'Lanes_or_Medians': lanes,
            'Road_allignment': road_align, 'Types_of_Junction': junction,
            'Road_surface_type': road_surf, 'Road_surface_conditions': road_cond,
            'Light_conditions': light, 'Weather_conditions': weather,
            'Type_of_collision': collision,
            'Number_of_vehicles_involved': n_vehicles,
            'Number_of_casualties': n_casualty,
            'Vehicle_movement': veh_move,
            'Cause_of_accident': cause,
        }
        input_df = pd.DataFrame([raw])

        for col, le in encoders.items():
            if col in input_df.columns:
                val = str(input_df[col].values[0])
                input_df[col] = le.transform([val])[0] if val in le.classes_ else 0

        input_df = input_df[feature_names].fillna(0)
        pred       = model.predict(input_df)[0]
        pred_proba = model.predict_proba(input_df)[0]

        labels     = {0: 'Slight Injury', 1: 'Serious Injury', 2: 'Fatal Injury'}
        icons      = {0: '🟢', 1: '🟡', 2: '🔴'}
        css_class  = {0: 'result-slight', 1: 'result-serious', 2: 'result-fatal'}
        label      = labels[pred]
        confidence = pred_proba[pred] * 100

        st.markdown("---")
        r1, r2 = st.columns([1, 2], gap="large")

        with r1:
            st.markdown(f"""
            <div class="result-box {css_class[pred]}">
                <span class="result-icon">{icons[pred]}</span>
                <div class="result-label">{label}</div>
                <div class="result-conf">Confidence: {confidence:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            prob_df = pd.DataFrame({
                'Severity': ['Slight Injury', 'Serious Injury', 'Fatal Injury'],
                'Probability': [p * 100 for p in pred_proba]
            })
            fig = px.bar(prob_df, x='Severity', y='Probability',
                         color='Severity',
                         color_discrete_map={
                             'Slight Injury': '#4caf50',
                             'Serious Injury': '#ffc107',
                             'Fatal Injury': '#f44336'
                         },
                         title="Prediction Probabilities (%)",
                         text=[f"{p:.1f}%" for p in prob_df['Probability']])
            fig.update_traces(textposition='outside', textfont=dict(color='white', size=13))
            fig.update_layout(
                paper_bgcolor='rgba(15,20,50,0.8)',
                plot_bgcolor='rgba(15,20,50,0.8)',
                font=dict(color='white', family='Poppins'),
                showlegend=False, height=320,
                margin=dict(t=50,b=20,l=20,r=20),
                title_font=dict(color='#a0c8ff', size=15),
                yaxis=dict(range=[0, 110])
            )
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
elif "Performance" in page:

    st.markdown("""
    <div style="margin-bottom:24px;">
        <div class="hero-title" style="font-size:2rem; text-align:left;">📈 Model Performance</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        if os.path.exists("outputs/model_comparison.png"):
            st.markdown('<div class="section-title" style="font-size:1rem;">📊 Model Comparison</div>', unsafe_allow_html=True)
            st.image("outputs/model_comparison.png", use_container_width=True)
        else:
            st.warning("Run step3_train.py first.")

    with c2:
        if os.path.exists("outputs/confusion_matrix.png"):
            st.markdown('<div class="section-title" style="font-size:1rem;">🔲 Confusion Matrix</div>', unsafe_allow_html=True)
            st.image("outputs/confusion_matrix.png", use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-title">🔍 SHAP Feature Importance</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        if os.path.exists("outputs/shap_bar.png"):
            st.image("outputs/shap_bar.png", use_container_width=True)
        else:
            st.warning("Run step4_shap.py first.")
    with c4:
        if os.path.exists("outputs/shap_beeswarm.png"):
            st.image("outputs/shap_beeswarm.png", use_container_width=True)

    if os.path.exists("outputs/shap_feature_importance.csv"):
        st.markdown("---")
        st.markdown('<div class="section-title">📋 Top Feature Importance (SHAP Values)</div>', unsafe_allow_html=True)
        fi = pd.read_csv("outputs/shap_feature_importance.csv")
        fi.columns = ['Feature','SHAP Value']
        fi = fi.sort_values('SHAP Value', ascending=False).head(15)
        fig = px.bar(fi, x='SHAP Value', y='Feature', orientation='h',
                     color='SHAP Value', color_continuous_scale='Blues',
                     title="Top 15 Features — Mean Absolute SHAP Value")
        fig.update_layout(
            paper_bgcolor='rgba(15,20,50,0.8)',
            plot_bgcolor='rgba(15,20,50,0.8)',
            font=dict(color='white', family='Poppins', size=12),
            height=500,
            margin=dict(t=50,b=20,l=20,r=20),
            title_font=dict(color='#a0c8ff', size=15),
        )
        st.plotly_chart(fig, use_container_width=True)