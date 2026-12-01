
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="CNC Intelligence | Digital Twin",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "NASA_Milling_Data"
MODEL_DIR = DATA_DIR / "final_model"

DATA_PATH = DATA_DIR / "nasa_milling_modeling.csv"
MODEL_PATH = MODEL_DIR / "nasa_tool_wear_model.pkl"
PREDICTION_PATH = MODEL_DIR / "cross_validation_predictions.csv"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
COEFFICIENTS_PATH = MODEL_DIR / "model_coefficients.csv"


# ==========================================================
# 2. THEME
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 20% 0%, rgba(24,75,110,.28), transparent 38%),
        radial-gradient(ellipse at 90% 20%, rgba(20,110,120,.12), transparent 35%),
        #080e17;
    color: #e7edf5;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1550px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0b1420;
    border-right: 1px solid #203449;
}

[data-testid="stSidebar"] * {
    color: #d8e3ef;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3 {
    color: #f0f5fb !important;
    letter-spacing: -.5px;
}

p, label {
    color: #b4c3d3;
}

code, .mono {
    font-family: 'DM Mono', monospace;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #10283c, #102e43 55%, #10202f);
    border: 1px solid #28516b;
    border-radius: 15px;
    padding: 26px 30px;
    margin-bottom: 18px;
    animation: appear .7s ease-out;
}

.hero:after {
    content: "";
    position: absolute;
    right: -70px;
    top: -130px;
    width: 330px;
    height: 330px;
    border: 1px solid rgba(110,190,230,.15);
    border-radius: 50%;
    box-shadow:
        0 0 0 30px rgba(110,190,230,.025),
        0 0 0 65px rgba(110,190,230,.02),
        0 0 0 100px rgba(110,190,230,.015);
    animation: orbit 24s linear infinite;
    pointer-events: none;
}

@keyframes orbit {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

@keyframes appear {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.hero-kicker {
    color: #6bc9e8;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 2.5px;
}

.hero-title {
    font-size: clamp(25px, 3vw, 37px);
    color: #f4f8fc;
    font-weight: 800;
    margin: 10px 0 5px;
    letter-spacing: -1px;
}

.hero-sub {
    color: #a9bfd0;
    font-size: 13px;
}

.hero-meta {
    color: #75b6d2;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    margin-top: 18px;
    letter-spacing: 1px;
}

.status {
    display: flex;
    gap: 9px;
    align-items: center;
    background: #0e1c29;
    border: 1px solid #203a4c;
    border-radius: 8px;
    padding: 11px 15px;
    margin-bottom: 20px;
    color: #9db4c8;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
}

.status-dot {
    height: 7px;
    width: 7px;
    background: #4cce9b;
    border-radius: 50%;
    box-shadow: 0 0 10px #4cce9b;
    animation: pulse 1.8s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 8px #4cce9b; }
    50% { opacity: .45; box-shadow: 0 0 2px #4cce9b; }
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #122235, #0e1926);
    border: 1px solid #263e53;
    border-radius: 11px;
    padding: 16px 18px;
    transition: transform .2s ease, border-color .2s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: #4a9fc0;
}

div[data-testid="stMetricLabel"] {
    color: #91aabd !important;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

div[data-testid="stMetricValue"] {
    color: #f1f7fc !important;
    font-size: 27px;
    font-weight: 800;
}

.section {
    border-left: 3px solid #39a8cb;
    padding-left: 12px;
    margin: 28px 0 14px;
    font-size: 17px;
    font-weight: 700;
    color: #e3edf6;
}

.caption {
    font-size: 11px;
    color: #7993a9;
    margin-top: -8px;
    margin-bottom: 13px;
}

.panel {
    background: linear-gradient(145deg, #122235, #0d1926);
    border: 1px solid #253d52;
    border-radius: 12px;
    padding: 17px;
}

.panel-label {
    color: #87a7bd;
    font-size: 10px;
    letter-spacing: 1.5px;
    font-family: 'DM Mono', monospace;
}

.panel-value {
    color: #eaf5fc;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

.stButton > button {
    background: #176b8d;
    color: white;
    border: 1px solid #3286a7;
    border-radius: 7px;
    font-weight: 650;
}

.stButton > button:hover {
    background: #2189ae;
    border-color: #6cc8e6;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #294156;
    border-radius: 9px;
}

.stTabs [data-baseweb="tab"] {
    color: #a8bfd0;
}

hr {
    border-color: #24394b;
}

.footer {
    text-align: center;
    color: #607b91;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.2px;
    padding: 22px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. LOAD DATA
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_predictions():
    return pd.read_csv(PREDICTION_PATH)


@st.cache_data
def load_coefficients():
    return pd.read_csv(COEFFICIENTS_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r") as f:
        return json.load(f)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


required_files = [
    DATA_PATH,
    MODEL_PATH,
    PREDICTION_PATH,
    METRICS_PATH,
    COEFFICIENTS_PATH
]

missing = [str(f) for f in required_files if not f.exists()]

if missing:
    st.error("Required project files are missing.")
    st.write(missing)
    st.stop()

df = load_data()
predictions = load_predictions()
coefficients = load_coefficients()
metrics = load_metrics()
bundle = load_model()

model = bundle["model"]
features = bundle["features"]

if "run" in df.columns:
    df["run"] = pd.to_numeric(df["run"], errors="coerce")


# ==========================================================
# 4. PLOTLY THEME
# ==========================================================

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(
        family="Inter, sans-serif",
        color="#c5d5e4",
        size=11
    ),
    margin=dict(l=5, r=5, t=35, b=5),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        borderwidth=0
    )
)


def apply_layout(fig, title=None, height=390):
    fig.update_layout(
        **PLOT_LAYOUT,
        title=title,
        height=height
    )
    return fig


def section(title, subtitle=None):
    st.markdown(
        f'<div class="section">{title}</div>',
        unsafe_allow_html=True
    )
    if subtitle:
        st.markdown(
            f'<div class="caption">{subtitle}</div>',
            unsafe_allow_html=True
        )


def metrics_row(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


# ==========================================================
# 5. HEADER
# ==========================================================

st.markdown("""
<div class="hero">
    <div class="hero-kicker">INDUSTRIAL ANALYTICS / DIGITAL TWIN</div>
    <div class="hero-title">CNC TOOL WEAR INTELLIGENCE</div>
    <div class="hero-sub">
        Interactive multi-sensor monitoring and machine-learning
        estimation of CNC milling tool flank wear.
    </div>
    <div class="hero-meta">
        NASA MILLING DATA &nbsp; / &nbsp;
        RIDGE REGRESSION &nbsp; / &nbsp;
        SENSOR TELEMETRY
    </div>
</div>

<div class="status">
    <span class="status-dot"></span>
    SYSTEM READY
    &nbsp; / &nbsp; DATA LOADED
    &nbsp; / &nbsp; MODEL INITIALIZED
    &nbsp; / &nbsp; RESEARCH MODE
</div>
""", unsafe_allow_html=True)


# ==========================================================
# 6. NAVIGATION
# ==========================================================

st.sidebar.markdown("## CNC INTELLIGENCE")
st.sidebar.caption("DIGITAL TWIN INTERFACE")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "3D Sensor Lab",
        "Animated Wear Monitor",
        "Model Evaluation",
        "Prediction Lab",
        "Dataset Explorer"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### SYSTEM INFORMATION")
st.sidebar.caption("ALGORITHM")
st.sidebar.write("Ridge Regression")

st.sidebar.caption("SAMPLES")
st.sidebar.write("145 labelled runs")

st.sidebar.caption("SENSOR FEATURES")
st.sidebar.write("30 engineered features")

st.sidebar.caption("VALIDATION")
st.sidebar.write("Grouped 5-fold CV")

st.sidebar.divider()
st.sidebar.caption("NASA MILLING WEAR DATASET")
st.sidebar.caption("RESEARCH PROTOTYPE / 2026")


# ==========================================================
# 7. OVERVIEW
# ==========================================================

if page == "Overview":

    st.title("System Overview")
    st.caption("PROJECT STATUS / MODEL PERFORMANCE / SENSOR SUMMARY")

    clipped = metrics["nonnegative_predictions"]

    metrics_row([
        ("Labelled runs", str(len(df))),
        ("Machining cases", str(df["case"].nunique())),
        ("Sensor features", str(len(features))),
        ("Mean absolute error", f"{clipped['MAE_mm']:.4f} mm")
    ])

    section(
        "MODEL PERFORMANCE",
        "Five-fold grouped cross-validation; nonnegative predictions"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{clipped['MAE_mm']:.4f} mm")
    c2.metric("RMSE", f"{clipped['RMSE_mm']:.4f} mm")
    c3.metric("R²", f"{clipped['R2']:.4f}")

    left, right = st.columns([1.25, 1])

    with left:
        section("TOOL WEAR DISTRIBUTION")

        fig = px.histogram(
            df,
            x="VB",
            nbins=20,
            color_discrete_sequence=["#35a9cc"],
            labels={"VB": "Measured flank wear (mm)"}
        )

        fig.update_traces(
            marker_line_color="#8bd8ed",
            marker_line_width=0.5
        )

        st.plotly_chart(
            apply_layout(fig, height=330),
            use_container_width=True
        )

    with right:
        section("WEAR STATISTICS")

        stats = df["VB"].describe().rename("VB (mm)")

        st.dataframe(
            stats.round(4),
            use_container_width=True,
            height=330
        )

    section("SENSOR CHANNELS")

    sensor_cols = [
        "smcAC_rms",
        "smcDC_rms",
        "vib_table_rms",
        "vib_spindle_rms",
        "AE_table_rms",
        "AE_spindle_rms"
    ]

    sensor_corr = (
        df[sensor_cols + ["VB"]]
        .corr()["VB"]
        .drop("VB")
        .sort_values()
    )

    fig = px.bar(
        x=sensor_corr.values,
        y=sensor_corr.index,
        orientation="h",
        color=sensor_corr.values,
        color_continuous_scale="Teal",
        labels={
            "x": "Pearson correlation with VB",
            "y": "Sensor feature"
        }
    )

    st.plotly_chart(
        apply_layout(fig, height=340),
        use_container_width=True
    )

    st.info(
        "These are research-model results from grouped validation. "
        "They are not an independent external test-set result."
    )


# ==========================================================
# 8. INTERACTIVE 3D SENSOR LAB
# ==========================================================

elif page == "3D Sensor Lab":

    st.title("3D Sensor Laboratory")
    st.caption("ROTATABLE SENSOR SPACE / MULTI-DIMENSIONAL ANALYSIS")

    st.write(
        "Explore how spindle current, acoustic emission and "
        "vibration features relate to measured tool wear."
    )

    sensor_x = st.selectbox(
        "X AXIS",
        [
            "smcAC_rms",
            "smcDC_rms",
            "AE_table_rms",
            "AE_spindle_rms",
            "vib_table_rms",
            "vib_spindle_rms"
        ],
        index=0
    )

    sensor_y = st.selectbox(
        "Y AXIS",
        [
            "smcDC_rms",
            "smcAC_rms",
            "AE_table_rms",
            "AE_spindle_rms",
            "vib_table_rms",
            "vib_spindle_rms"
        ],
        index=0
    )

    sensor_z = st.selectbox(
        "Z AXIS",
        ["VB"],
        index=0
    )

    selected_cases = st.multiselect(
        "FILTER CASES",
        sorted(df["case"].unique()),
        default=sorted(df["case"].unique())
    )

    plot_df = df[df["case"].isin(selected_cases)].copy()

    if not plot_df.empty:

        section(
            "THREE-DIMENSIONAL SENSOR SPACE",
            "Drag to rotate / scroll to zoom / hover for individual readings"
        )

        hover_cols = ["case"]
        if "run" in plot_df.columns:
            hover_cols.append("run")

        fig = px.scatter_3d(
            plot_df,
            x=sensor_x,
            y=sensor_y,
            z=sensor_z,
            color="VB",
            symbol="case",
            hover_data=hover_cols,
            color_continuous_scale="Turbo",
            labels={
                sensor_x: sensor_x,
                sensor_y: sensor_y,
                "VB": "Flank wear (mm)"
            }
        )

        fig.update_traces(
            marker=dict(
                size=5,
                opacity=0.85,
                line=dict(width=0.3, color="#d8f4ff")
            )
        )

        fig.update_layout(
            **PLOT_LAYOUT,
            height=650,
            scene=dict(
                xaxis_title=sensor_x,
                yaxis_title=sensor_y,
                zaxis_title="Flank wear (mm)",
                bgcolor="rgba(8,18,30,0.5)",
                camera=dict(
                    eye=dict(x=1.6, y=1.6, z=1.15)
                ),
                aspectmode="cube"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "scrollZoom": True,
                "displaylogo": False,
                "toImageButtonOptions": {
                    "format": "png",
                    "filename": "cnc_3d_sensor_analysis"
                }
            }
        )

        section("SELECTED DATA SUMMARY")

        st.dataframe(
            plot_df[
                ["case", "run", sensor_x, sensor_y, "VB"]
            ].sort_values(["case", "run"]),
            use_container_width=True
        )

    else:
        st.warning("Select at least one machining case.")


# ==========================================================
# 9. ANIMATED WEAR MONITOR
# ==========================================================

elif page == "Animated Wear Monitor":

    st.title("Animated Wear Monitor")
    st.caption("RUN-BY-RUN PROGRESSION / MACHINING CASE SIMULATION")

    st.write(
        "Select a machining case. The animation progressively reveals "
        "the recorded sensor and tool-wear trajectory in run order."
    )

    available_cases = sorted(df["case"].unique())

    selected_case = st.selectbox(
        "SELECT MACHINING CASE",
        available_cases,
        index=0
    )

    case_df = df[df["case"] == selected_case].copy()

    if "run" not in case_df.columns:
        st.error("The run identifier is unavailable.")
        st.stop()

    case_df = case_df.dropna(subset=["run", "VB"])
    case_df = case_df.sort_values("run").reset_index(drop=True)

    if len(case_df) < 2:
        st.warning(
            "This case has fewer than two labelled runs. "
            "Choose another case to view progression."
        )
        st.stop()

    section(
        f"CASE {selected_case} / RUN PROGRESSION",
        "Animated cumulative trajectory; each frame adds the next measured run"
    )

    x_feature = st.selectbox(
        "X AXIS",
        ["run", "smcAC_rms", "smcDC_rms"],
        index=0
    )

    y_feature = st.selectbox(
        "Y AXIS",
        ["smcDC_rms", "smcAC_rms", "AE_table_rms"],
        index=0
    )

    z_feature = st.selectbox(
        "Z AXIS",
        ["VB", "smcAC_rms", "smcDC_rms"],
        index=0
    )

    def make_frame(data, end_index):

        visible = data.iloc[:end_index + 1]

        trace = go.Scatter3d(
            x=visible[x_feature],
            y=visible[y_feature],
            z=visible[z_feature],
            mode="lines+markers",
            line=dict(
                color="#39b9dc",
                width=5
            ),
            marker=dict(
                size=visible["VB"] * 9 + 4,
                color=visible["VB"],
                colorscale="Turbo",
                opacity=0.95,
                colorbar=dict(title="VB (mm)"),
                line=dict(color="#e0f7ff", width=1)
            ),
            text=[
                f"Case: {selected_case}<br>"
                f"Run: {int(row['run'])}<br>"
                f"Measured VB: {row['VB']:.3f} mm"
                for _, row in visible.iterrows()
            ],
            hovertemplate="%{text}<extra></extra>"
        )

        return trace

    frames = []

    for i in range(len(case_df)):
        frames.append(
            go.Frame(
                name=str(i),
                data=[make_frame(case_df, i)],
                traces=[0]
            )
        )

    fig = go.Figure(
        data=[make_frame(case_df, 0)],
        frames=frames
    )

    slider_steps = []

    for i, row in case_df.iterrows():
        slider_steps.append({
            "method": "animate",
            "label": str(int(row["run"])),
            "args": [
                [str(i)],
                {
                    "mode": "immediate",
                    "frame": {
                        "duration": 450,
                        "redraw": True
                    },
                    "transition": {
                        "duration": 250
                    }
                }
            ]
        })

    fig.update_layout(
        **PLOT_LAYOUT,
        height=650,
        scene=dict(
            xaxis_title=x_feature,
            yaxis_title=y_feature,
            zaxis_title=z_feature,
            bgcolor="rgba(8,18,30,0.5)",
            camera=dict(
                eye=dict(x=1.7, y=1.7, z=1.15)
            ),
            aspectmode="cube"
        ),
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 1.08,
                "buttons": [
                    {
                        "label": "▶ PLAY",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {
                                    "duration": 650,
                                    "redraw": True
                                },
                                "transition": {
                                    "duration": 300
                                },
                                "fromcurrent": True,
                                "mode": "immediate"
                            }
                        ]
                    },
                    {
                        "label": "Ⅱ PAUSE",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {
                                    "duration": 0,
                                    "redraw": False
                                },
                                "mode": "immediate"
                            }
                        ]
                    }
                ]
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {
                    "prefix": "RUN: ",
                    "font": {
                        "color": "#8fd8ed"
                    }
                },
                "steps": slider_steps
            }
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displaylogo": False
        }
    )

    section("CASE TELEMETRY")

    metrics_row([
        ("LABELLED RUNS", str(len(case_df))),
        ("INITIAL WEAR", f"{case_df['VB'].iloc[0]:.3f} mm"),
        ("FINAL WEAR", f"{case_df['VB'].iloc[-1]:.3f} mm"),
        ("WEAR CHANGE", f"{case_df['VB'].iloc[-1] - case_df['VB'].iloc[0]:.3f} mm")
    ])

    section("RUN HISTORY")

    history_fig = px.line(
        case_df,
        x="run",
        y="VB",
        markers=True,
        color_discrete_sequence=["#36b8d7"],
        labels={
            "run": "Run number",
            "VB": "Measured flank wear (mm)"
        }
    )

    st.plotly_chart(
        apply_layout(history_fig, height=320),
        use_container_width=True
    )

    st.caption(
        "This animation visualises recorded run progression. "
        "It is not a real-time machine feed or a physical simulation."
    )


# ==========================================================
# 10. MODEL EVALUATION
# ==========================================================

elif page == "Model Evaluation":

    st.title("Model Evaluation")
    st.caption("VALIDATION / ERROR ANALYSIS / MODEL DIAGNOSTICS")

    raw = metrics["raw_predictions"]
    clipped = metrics["nonnegative_predictions"]

    tab1, tab2, tab3 = st.tabs([
        "Performance",
        "Prediction Errors",
        "Feature Coefficients"
    ])

    with tab1:

        section("RAW OUT-OF-FOLD METRICS")

        metrics_row([
            ("MAE", f"{raw['MAE_mm']:.4f} mm"),
            ("RMSE", f"{raw['RMSE_mm']:.4f} mm"),
            ("R²", f"{raw['R2']:.4f}")
        ])

        section("NONNEGATIVE PREDICTION METRICS")

        metrics_row([
            ("MAE", f"{clipped['MAE_mm']:.4f} mm"),
            ("RMSE", f"{clipped['RMSE_mm']:.4f} mm"),
            ("R²", f"{clipped['R2']:.4f}")
        ])

        fig = px.scatter(
            predictions,
            x="actual_VB_mm",
            y="predicted_VB_clipped_mm",
            color="case",
            hover_data=["case"],
            labels={
                "actual_VB_mm": "Actual VB (mm)",
                "predicted_VB_clipped_mm": "Predicted VB (mm)"
            }
        )

        maximum = max(
            predictions["actual_VB_mm"].max(),
            predictions["predicted_VB_clipped_mm"].max()
        )

        fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=maximum,
            y1=maximum,
            line=dict(
                color="#e4a34a",
                dash="dash",
                width=2
            )
        )

        section("ACTUAL VS PREDICTED")

        st.plotly_chart(
            apply_layout(fig, height=480),
            use_container_width=True
        )

    with tab2:

        error_data = predictions.copy()

        error_data["absolute_error"] = (
            error_data["actual_VB_mm"]
            - error_data["predicted_VB_clipped_mm"]
        ).abs()

        section("ABSOLUTE ERROR BY CASE")

        error_by_case = (
            error_data.groupby("case")["absolute_error"]
            .mean()
            .reset_index()
        )

        fig = px.bar(
            error_by_case,
            x="case",
            y="absolute_error",
            color="absolute_error",
            color_continuous_scale="Teal",
            labels={
                "case": "Machining case",
                "absolute_error": "Mean absolute error (mm)"
            }
        )

        st.plotly_chart(
            apply_layout(fig, height=380),
            use_container_width=True
        )

        section("LARGEST PREDICTION ERRORS")

        st.dataframe(
            error_data.sort_values(
                "absolute_error",
                ascending=False
            ).head(15),
            use_container_width=True
        )

    with tab3:

        section("RIDGE COEFFICIENT ANALYSIS")

        coef = coefficients.sort_values(
            "absolute_coefficient",
            ascending=True
        ).tail(15)

        fig = px.bar(
            coef,
            x="standardized_coefficient",
            y="feature",
            orientation="h",
            color="standardized_coefficient",
            color_continuous_scale="Teal",
            labels={
                "standardized_coefficient": "Coefficient",
                "feature": "Feature"
            }
        )

        st.plotly_chart(
            apply_layout(fig, height=500),
            use_container_width=True
        )

        st.caption(
            "Coefficient values describe the fitted linear model. "
            "They should not be interpreted as causal effects."
        )

    st.download_button(
        "DOWNLOAD VALIDATION PREDICTIONS",
        predictions.to_csv(index=False),
        file_name="cross_validation_predictions.csv",
        mime="text/csv"
    )


# ==========================================================
# 11. PREDICTION LAB
# ==========================================================

elif page == "Prediction Lab":

    st.title("Prediction Laboratory")
    st.caption("MODEL INFERENCE / SENSOR FEATURE UPLOAD")

    st.info(
        "Upload a CSV containing the 30 engineered sensor features. "
        "Raw .mat recordings are not accepted by this prediction module."
    )

    uploaded = st.file_uploader(
        "UPLOAD SENSOR FEATURE CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:
            new_data = pd.read_csv(uploaded)

            missing_features = [
                f for f in features
                if f not in new_data.columns
            ]

            if missing_features:
                st.error(
                    "Missing columns: "
                    + ", ".join(missing_features)
                )

            else:

                X_new = new_data[features].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if not np.isfinite(X_new.to_numpy()).all():

                    st.error(
                        "Input contains missing or infinite feature values."
                    )

                else:

                    raw_pred = model.predict(X_new)
                    final_pred = np.maximum(raw_pred, 0)

                    results = new_data.copy()

                    results["predicted_VB_raw_mm"] = raw_pred
                    results["predicted_VB_mm"] = final_pred

                    st.success(
                        f"Generated {len(results)} predictions successfully."
                    )

                    metrics_row([
                        ("PREDICTED RUNS", str(len(results))),
                        ("AVERAGE WEAR", f"{final_pred.mean():.4f} mm"),
                        ("MAXIMUM WEAR", f"{final_pred.max():.4f} mm")
                    ])

                    section("PREDICTION RESULTS")

                    st.dataframe(
                        results[
                            [
                                "predicted_VB_raw_mm",
                                "predicted_VB_mm"
                            ]
                        ],
                        use_container_width=True
                    )

                    fig = px.line(
                        x=np.arange(1, len(final_pred) + 1),
                        y=final_pred,
                        markers=True,
                        labels={
                            "x": "Input row",
                            "y": "Predicted flank wear (mm)"
                        }
                    )

                    st.plotly_chart(
                        apply_layout(fig, height=330),
                        use_container_width=True
                    )

                    st.download_button(
                        "DOWNLOAD PREDICTIONS",
                        results.to_csv(index=False),
                        file_name="tool_wear_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    else:

        section("REQUIRED INPUT FEATURES")

        st.dataframe(
            pd.DataFrame({
                "Required feature": features
            }),
            use_container_width=True,
            height=400
        )


# ==========================================================
# 12. DATASET EXPLORER
# ==========================================================

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")
    st.caption("MACHINING RUNS / CASE FILTERS / SENSOR RECORDS")

    cases = sorted(df["case"].unique())

    selected = st.multiselect(
        "SELECT CASES",
        cases,
        default=cases
    )

    filtered = df[df["case"].isin(selected)]

    if filtered.empty:
        st.warning("No cases selected.")
        st.stop()

    metrics_row([
        ("RECORDS", str(len(filtered))),
        ("CASES", str(filtered["case"].nunique())),
        ("AVERAGE WEAR", f"{filtered['VB'].mean():.3f} mm")
    ])

    section("TOOL WEAR BY CASE")

    case_stats = (
        filtered.groupby("case")["VB"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=case_stats["case"],
        y=case_stats["mean"],
        name="Mean wear",
        marker_color="#36a9cb"
    ))

    fig.add_trace(go.Scatter(
        x=case_stats["case"],
        y=case_stats["max"],
        name="Maximum wear",
        mode="markers",
        marker=dict(
            color="#e9a34d",
            size=10,
            symbol="diamond"
        )
    ))

    st.plotly_chart(
        apply_layout(fig, height=370),
        use_container_width=True
    )

    section("DATA RECORDS")

    st.dataframe(
        filtered,
        use_container_width=True,
        height=430
    )

    st.download_button(
        "DOWNLOAD FILTERED DATA",
        filtered.to_csv(index=False),
        file_name="filtered_milling_data.csv",
        mime="text/csv"
    )


# ==========================================================
# 13. FOOTER
# ==========================================================

st.divider()

st.markdown("""
<div class="footer">
    CNC TOOL WEAR INTELLIGENCE
    <br><br>
    INTERACTIVE INDUSTRIAL ANALYTICS / MACHINE LEARNING RESEARCH
    <br>
    NASA MILLING WEAR DATASET / 2026
</div>
""", unsafe_allow_html=True)

