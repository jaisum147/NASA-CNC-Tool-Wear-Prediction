# CNC Tool Wear Prediction Using Machine Learning

**An intelligent CNC milling tool-condition monitoring and flank-wear prediction system using multi-sensor data and machine learning.**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Ridge%20Regression-orange)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Dataset](https://img.shields.io/badge/Dataset-NASA%20Milling-green)

## 1. Project Overview

Tool wear is an important factor affecting machining accuracy, surface quality, production efficiency, and manufacturing costs.

This project develops a machine-learning-based approach to estimate CNC milling tool flank wear using multi-sensor measurements.

The system analyses spindle motor current, vibration, and acoustic emission signals to extract meaningful statistical features and predict tool wear (VB) in millimetres.

An interactive Streamlit dashboard provides sensor visualisation, model evaluation, animated machining-run exploration, and tool-wear prediction.

## 2. Project Objectives

- Analyse multi-sensor CNC milling data.
- Investigate relationships between sensor measurements and tool wear.
- Extract statistical features from sensor signals.
- Develop a machine-learning regression model.
- Evaluate model performance using grouped cross-validation.
- Build an interactive dashboard for data exploration and prediction.

## 3. Dataset

**Dataset:** NASA Milling Dataset

**Source:** [NASA Prognostics Data Repository – Milling Dataset](https://phm-datasets.s3.amazonaws.com/NASA/3.+Milling.zip)

The dataset contains CNC milling experiments with measurements from six sensor channels.

| Sensor | Description |
|---|---|
| smcAC | Spindle motor AC current |
| smcDC | Spindle motor DC current |
| vib_table | Table vibration |
| vib_spindle | Spindle vibration |
| AE_table | Table acoustic emission |
| AE_spindle | Spindle acoustic emission |

**Target variable:** VB – measured flank wear in millimetres.

### Dataset preparation

- Investigated the original sensor recordings and dataset metadata.
- Identified missing tool-wear labels.
- Examined unusually large and corrupted sensor readings.
- Excluded a severely corrupted machining run from sensor-feature modelling.
- Handled isolated extreme sensor readings during feature extraction.
- Retained labelled observations for supervised learning.

**Final modelling dataset:**

| Property | Value |
|---|---:|
| Labelled observations | 145 |
| Machining cases | 16 |
| Sensor channels | 6 |
| Statistical features | 30 |
| Prediction target | VB (mm) |

The 145 observations represent labelled machining runs used in the final modelling dataset.

## 4. Feature Engineering

Five statistical features were extracted from each of the six sensor channels.

| Feature | Description |
|---|---|
| Mean | Average signal amplitude |
| Standard deviation | Signal variation |
| RMS | Root mean square amplitude |
| Minimum | Minimum recorded value |
| Maximum | Maximum recorded value |

This produced:

**6 sensor channels × 5 statistical features = 30 input features.**

These features provide a compact representation of sensor behaviour for machine-learning analysis.

## 5. Exploratory Data Analysis

The analysis included:

- Tool-wear distribution analysis.
- Sensor signal inspection.
- Sensor-to-wear correlation analysis.
- Case-wise sensor behaviour comparison.
- Investigation of abnormal and corrupted readings.
- Comparison of sensor feature groups.

### Important sensor correlations

Pearson correlation between sensor RMS features and measured flank wear:

| Sensor feature | Correlation with VB |
|---|---:|
| smcDC_rms | +0.6855 |
| smcAC_rms | +0.6538 |
| AE_table_rms | +0.5022 |
| AE_spindle_rms | +0.4399 |
| vib_table_rms | -0.2299 |
| vib_spindle_rms | -0.3122 |

Spindle current features showed relatively strong positive relationships with measured tool wear in the overall dataset.

These correlations are observational and do not establish causation.

## 6. Machine Learning Model

**Selected model: Ridge Regression**

The model was selected after comparing different regression approaches.

The final pipeline uses feature standardisation and Ridge Regression.

### Model evaluation

A five-fold grouped cross-validation strategy was used, grouping observations by machining case to reduce the risk of placing runs from the same case in both training and validation folds.

### Raw prediction results

| Metric | Result |
|---|---:|
| MAE | 0.1305 mm |
| RMSE | 0.1835 mm |
| R² | 0.5003 |

### Nonnegative prediction results

Since physical flank wear cannot be negative, negative predictions were clipped to zero for the following additional evaluation.

| Metric | Result |
|---|---:|
| MAE | 0.1224 mm |
| RMSE | 0.1735 mm |
| R² | 0.5537 |

**Note:** These are grouped cross-validation results, not results from an independent external test dataset. Both raw and nonnegative prediction metrics are reported for transparency.

## 7. Interactive Dashboard

The project includes an interactive dashboard developed using Streamlit and Plotly.

### Dashboard modules

**1. System Overview**
- Dataset summary.
- Tool-wear distribution.
- Sensor correlation analysis.
- Model performance indicators.

**2. 3D Sensor Lab**
- Interactive 3D sensor visualisation.
- Case-wise filtering.
- Rotatable and zoomable plots.
- Interactive sensor feature selection.

**3. Animated Wear Monitor**
- Machining case selection.
- Run-by-run animated progression.
- Interactive 3D sensor trajectory.
- Tool-wear progression visualisation.

**4. Model Evaluation**
- Actual versus predicted tool wear.
- Prediction error analysis.
- Case-wise error comparison.
- Ridge model coefficient analysis.

**5. Prediction Lab**
- Upload engineered sensor-feature CSV files.
- Generate tool-wear predictions.
- View and download prediction results.

**6. Dataset Explorer**
- Filter machining cases.
- Explore sensor records.
- Compare tool-wear statistics.
- Download filtered data.

## 8. Technologies Used

| Technology | Application |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Scikit-learn | Machine learning and evaluation |
| SciPy | Scientific data processing |
| Streamlit | Interactive dashboard |
| Plotly | Interactive 2D and 3D visualisation |
| Joblib | Model serialisation |

## 9. Project Structure

```text
CNC_Tool_Wear_Project/
│
├── NASA_Milling_Data/
│   │
│   ├── mill.mat
│   ├── Readme.pdf
│   ├── nasa_milling_features.csv
│   ├── nasa_milling_labeled.csv
│   ├── nasa_milling_cleaned_features.csv
│   ├── nasa_milling_modeling.csv
│   ├── tool_wear_correlations.csv
│   │
│   ├── plots/
│   │
│   └── final_model/
│       ├── nasa_tool_wear_model.pkl
│       ├── cross_validation_predictions.csv
│       ├── evaluation_metrics.json
│       └── model_coefficients.csv
│
├── nasa_dashboard.py
├── data_analysis.py
├── visualization.py
├── model.py
├── evaluation.py
├── main.py
│
└── README.md
```

*Additional data-processing and analysis scripts may also be present in the project directory.*

## 10. Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project directory

```bash
cd CNC_Tool_Wear_Project
```

### Step 3: Install dependencies

```bash
python -m pip install pandas numpy scikit-learn scipy matplotlib plotly streamlit joblib
```

### Step 4: Launch the dashboard

```bash
streamlit run nasa_dashboard.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

### Important

The dashboard expects the modelling CSV and saved model files to be available in the `NASA_Milling_Data` directory structure described above.

For prediction, upload a CSV containing the same 30 engineered feature columns used during model training. The prediction module does not directly process raw `.mat` sensor recordings.

## 11. Limitations and Future Improvements

The project is a research prototype and has several opportunities for further development:

- Validate performance on independent machining experiments.
- Investigate the effect of operating conditions on sensor behaviour.
- Explore additional machine-learning and ensemble models.
- Improve generalisation across different machining cases.
- Develop real-time sensor data acquisition and monitoring.
- Integrate the prediction model with an actual CNC monitoring system.

The current dashboard visualises historical experimental data; it is not connected to a live CNC machine.

## 12. Project Outcome

This project demonstrates an end-to-end workflow combining manufacturing engineering, sensor-data analysis, machine learning, model evaluation, and interactive visualisation.

It explores how multi-sensor information can support data-driven CNC tool-condition monitoring and tool-wear estimation.

---

**Developed as an engineering and machine-learning project.**

**Author:** Jaisum Brahma  
**Department:** Production Engineering  
**Institution:** National Institute of Technology Tiruchirappalli  
**Project Domain:** Smart Manufacturing | Predictive Maintenance | Machine Learning
## Prototype Preview

![CNC Tool Wear Monitoring Prototype](screenshots/CNC_Prototype.png)
