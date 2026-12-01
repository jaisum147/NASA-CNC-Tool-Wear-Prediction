
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Industrial AI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #08111f, #101c2d);
    color: #e5edf7;
}

[data-testid="stSidebar"] {
    background: #0b1625;
    border-right: 1px solid #26364c;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
}

p, label, .stMarkdown {
    color: #cbd5e1;
}

.hero {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(110deg, #102c46, #123b50, #14233b);
    border: 1px solid #24516b;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 30px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 8px;
}

.hero-subtitle {
    font-size: 14px;
    color: #a9c4d8;
}

.eyebrow {
    color: #38bdf8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.metric-card {
    background: #132238;
    border: 1px solid #263e58;
    padding: 20px;
    border-radius: 15px;
    min-height: 125px;
}

.metric-label {
    color: #9db1c9;
    font-size: 13px;
    margin-bottom: 12px;
}

.metric-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 800;
}

.metric-note {
    color: #7dd3fc;
    font-size: 12px;
    margin-top: 7px;
}

.section-card {
    background: #101e30;
    border: 1px solid #263a52;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
}

.status-safe {
    background: #10352f;
    border: 1px solid #167d64;
    border-radius: 14px;
    padding: 22px;
    color: #6ee7b7;
}

.status-danger {
    background: #421d27;
    border: 1px solid #b83b53;
    border-radius: 14px;
    padding: 22px;
    color: #fda4af;
}

.status-title {
    font-size: 22px;
    font-weight: 800;
    margin-bottom: 7px;
}

div[data-testid="stMetric"] {
    background: #132238;
    padding: 15px;
    border: 1px solid #263e58;
    border-radius: 12px;
}

.stButton > button {
    background: linear-gradient(90deg, #0284c7, #06b6d4);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
}

hr {
    border-color: #263a52;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("machine_failure_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("ai4i2020.csv")

try:
    model = load_model()
    data = load_data()

except FileNotFoundError:
    st.error(
        "Required file not found. Make sure machine_failure_model.pkl "
        "and ai4i2020.csv are in the project folder."
    )
    st.stop()

# ==========================================
# FEATURES
# ==========================================

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("## ⚙️ INDUSTRIAL AI")
st.sidebar.caption("PREDICTIVE MAINTENANCE SYSTEM")
st.sidebar.divider()

st.sidebar.markdown("### Machine Controls")
st.sidebar.caption("Adjust operating conditions")

air_temp = st.sidebar.slider(
    "Air Temperature (K)",
    float(data["Air temperature [K]"].min()),
    float(data["Air temperature [K]"].max()),
    295.0
)

process_temp = st.sidebar.slider(
    "Process Temperature (K)",
    float(data["Process temperature [K]"].min()),
    float(data["Process temperature [K]"].max()),
    305.0
)

rotational_speed = st.sidebar.slider(
    "Rotational Speed (RPM)",
    int(data["Rotational speed [rpm]"].min()),
    int(data["Rotational speed [rpm]"].max()),
    1500
)

torque = st.sidebar.slider(
    "Torque (Nm)",
    float(data["Torque [Nm]"].min()),
    float(data["Torque [Nm]"].max()),
    40.0
)

tool_wear = st.sidebar.slider(
    "Tool Wear (minutes)",
    int(data["Tool wear [min]"].min()),
    int(data["Tool wear [min]"].max()),
    100
)

st.sidebar.divider()
st.sidebar.caption("Model: Random Forest Classifier")
st.sidebar.caption("Dataset: AI4I 2020")
st.sidebar.caption("Mode: Simulation")

# ==========================================
# PREPARE INPUT
# ==========================================

input_data = pd.DataFrame([{
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}], columns=features)

prediction = int(model.predict(input_data)[0])

probabilities = model.predict_proba(input_data)[0]
failure_index = list(model.classes_).index(1)
probability = float(probabilities[failure_index])

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">INDUSTRY 4.0 • SMART FACTORY • MACHINE LEARNING</div>
    <div class="hero-title">⚙️ Industrial AI Command Center</div>
    <div class="hero-subtitle">
        Intelligent machine condition monitoring and predictive
        failure analysis
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# TOP METRICS
# ==========================================

st.markdown("### 📊 Machine Overview")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Air Temperature", f"{air_temp:.1f} K")

with c2:
    st.metric("Process Temperature", f"{process_temp:.1f} K")

with c3:
    st.metric("Rotational Speed", f"{rotational_speed} RPM")

with c4:
    st.metric("Tool Wear", f"{tool_wear} min")

st.divider()

# ==========================================
# PREDICTION RESULT
# ==========================================

st.markdown("### 🧠 AI Prediction Analysis")

left, right = st.columns([1.25, 1])

with left:

    if prediction == 1:

        st.markdown(f"""
        <div class="status-danger">
            <div class="status-title">⚠️ FAILURE PREDICTED</div>
            The model predicts a machine failure for these operating
            conditions.
            <h1 style="color:#fda4af;">{probability * 100:.2f}%</h1>
            Estimated failure probability
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(f"""
        <div class="status-safe">
            <div class="status-title">✓ NO FAILURE PREDICTED</div>
            The model predicts normal machine operation for these
            operating conditions.
            <h1 style="color:#6ee7b7;">{probability * 100:.2f}%</h1>
            Estimated failure probability
        </div>
        """, unsafe_allow_html=True)

    st.progress(probability, text="Estimated failure probability")

with right:

    st.markdown('<div class="section-card">', unsafe_allow_html=True)

    st.markdown("#### Prediction Details")

    st.metric(
        "Failure Probability",
        f"{probability * 100:.2f}%"
    )

    st.metric(
        "Normal Operation Probability",
        f"{(1 - probability) * 100:.2f}%"
    )

    st.write("**Raw model prediction:**", prediction)
    st.write("**Model:** Random Forest")

    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# MACHINE CONDITION CHART
# ==========================================

st.divider()
st.markdown("### 📈 Operating Condition Analysis")

chart_data = pd.DataFrame({
    "Parameter": [
        "Air Temperature",
        "Process Temperature",
        "Rotational Speed",
        "Torque",
        "Tool Wear"
    ],
    "Current Value": [
        air_temp,
        process_temp,
        rotational_speed,
        torque,
        tool_wear
    ]
})

st.bar_chart(
    chart_data,
    x="Parameter",
    y="Current Value"
)

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

st.divider()
st.markdown("### 🎯 Model Feature Importance")

if hasattr(model, "feature_importances_"):

    importance_data = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    st.bar_chart(
        importance_data.set_index("Feature")
    )

else:
    st.info("Feature importance is not available for this model.")

# ==========================================
# DATASET INFORMATION
# ==========================================

st.divider()
st.markdown("### 🗃️ Dataset Intelligence")

normal_count = int((data["Machine failure"] == 0).sum())
failure_count = int((data["Machine failure"] == 1).sum())

d1, d2, d3 = st.columns(3)

with d1:
    st.metric("Total Records", f"{len(data):,}")

with d2:
    st.metric("Normal Records", f"{normal_count:,}")

with d3:
    st.metric("Failure Records", f"{failure_count:,}")

with st.expander("Explore Dataset"):

    st.dataframe(data.head(20), width="stretch")

    st.write("Dataset dimensions:", data.shape)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px; color:#7f9bb5;">
    <b>INDUSTRIAL AI | PREDICTIVE MAINTENANCE</b><br>
    Machine Learning Demonstration • AI4I 2020 Dataset
</div>
""", unsafe_allow_html=True)

