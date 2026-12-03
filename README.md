# CNC Tool Wear Prediction Using Machine Learning

A predictive maintenance project that uses the **NASA Milling Dataset** and Machine Learning to estimate CNC milling tool wear from machining sensor data.

The project combines sensor-data analysis, feature engineering, regression modelling, an interactive Streamlit dashboard, and an ESP32-based monitoring prototype simulation to explore how machine learning can support tool-condition monitoring in smart manufacturing.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dashboard Screenshots](#dashboard-screenshots)
   - [System Overview](#1-system-overview)
   - [3D Sensor Lab](#2-3d-sensor-lab)
   - [Animated Wear Monitor](#3-animated-wear-monitor)
3. [Hardware Prototype](#hardware-prototype)
4. [Dataset](#dataset)
5. [Feature Engineering](#feature-engineering)
6. [Exploratory Data Analysis](#exploratory-data-analysis)
7. [Machine Learning Model](#machine-learning-model)
8. [Interactive Dashboard](#interactive-dashboard)
9. [Technologies Used](#technologies-used)
10. [Project Structure](#project-structure)
11. [Installation and Setup](#installation-and-setup)
12. [Limitations](#limitations)
13. [Future Improvements](#future-improvements)
14. [Project Outcome](#project-outcome)
15. [Author](#author)

---

## Project Overview

Tool wear is an important factor affecting machining quality, production efficiency, and maintenance costs.

This project investigates the relationship between machining sensor signals and flank wear (VB) using the NASA Milling Dataset.

### Project workflow

- NASA milling dataset exploration and preprocessing
- Sensor-data cleaning and quality analysis
- Statistical feature extraction
- Correlation analysis and exploratory data analysis
- Machine learning model development
- Model evaluation using grouped cross-validation
- Interactive Streamlit dashboard development
- ESP32-based CNC monitoring prototype simulation

---

## Dashboard Screenshots

The interactive dashboard provides different views for exploring sensor behaviour, machining data, and tool-wear predictions.

### 1. System Overview

The main dashboard interface presents the project overview and key information.

![System Overview](screenshots/01_system_overview.png)

![System Overview - View 2](screenshots/01_system_overview1.png)

![System Overview - View 3](screenshots/01_system_overview2.png)

### 2. 3D Sensor Lab

Interactive 3D visualisation for exploring machining sensor data and sensor behaviour.

![3D Sensor Lab](screenshots/02_3d_sensor_lab.png)

![3D Sensor Lab - View 2](screenshots/02_3d_sensor_lab1.png)

![3D Sensor Lab - View 3](screenshots/02_3d_sensor_lab2.png)

### 3. Animated Wear Monitor

An animated dashboard view for demonstrating tool-wear monitoring concepts.

![Animated Wear Monitor](screenshots/03_animated_wear_monitor.png)

![Animated Wear Monitor - View 2](screenshots/03_animated_wear_monitor1.png)

![Animated Wear Monitor - View 3](screenshots/03_animated_wear_monitor2.png)

---

## Hardware Prototype

The prototype uses an ESP32 with simulated sensor inputs and monitoring components to demonstrate a possible CNC condition-monitoring system.

### Prototype components

- ESP32 development board
- MPU6050 accelerometer module
- OLED display
- Potentiometers for simulated sensor inputs
- LED and buzzer for alerts

### Prototype image

![CNC Monitoring Prototype](CNC_Prototype.png)

**Note:** The current prototype is a simulation. Its potentiometer inputs and accelerometer readings are not calibrated measurements from an actual CNC machine.

---

## Dataset

**Dataset:** NASA Milling Dataset

The dataset contains machining sensor measurements and corresponding flank-wear observations.

The project works with six sensor channels:

- `smcAC`
- `smcDC`
- `vib_table`
- `vib_spindle`
- `AE_table`
- `AE_spindle`

The target variable is **VB (flank wear)**, measured in millimetres.

### Dataset summary

| Parameter | Value |
|---|---:|
| Labelled observations | 145 |
| Machining cases | 16 |
| Sensor channels | 6 |
| Statistical features | 30 |

---

## Feature Engineering

Five statistical features were extracted from each sensor channel:

- Mean
- Standard deviation
- Root Mean Square (RMS)
- Minimum
- Maximum

With six sensor channels and five statistical features per channel, the modelling dataset contains **30 input features**.

---

## Exploratory Data Analysis

Correlation analysis was performed to investigate relationships between sensor features and tool wear.

### Selected RMS feature correlations with VB

| Sensor Feature | Pearson Correlation |
|---|---:|
| `smcDC_rms` | +0.6855 |
| `smcAC_rms` | +0.6538 |
| `AE_table_rms` | +0.5022 |
| `AE_spindle_rms` | +0.4399 |
| `vib_table_rms` | -0.2299 |
| `vib_spindle_rms` | -0.3122 |

These values describe linear associations in the analysed dataset; they do not establish causation.

---

## Machine Learning Model

**Selected model:** Ridge Regression

The project evaluates regression models to estimate CNC tool wear from the engineered sensor features.

Model evaluation uses **5-fold grouped cross-validation**, keeping machining groups separated between training and validation folds.

### Model performance

| Metric | Raw Predictions | Non-negative Predictions |
|---|---:|---:|
| MAE | 0.1305 mm | 0.1224 mm |
| RMSE | 0.1835 mm | 0.1735 mm |
| R² | 0.5003 | 0.5537 |

Non-negative predictions are obtained by clipping negative predicted wear values to zero.

**Evaluation note:** These are cross-validation results, not results from an independent external test dataset.

---

## Interactive Dashboard

The project includes a Streamlit dashboard for exploring the dataset and model results.

### Dashboard modules

- **System Overview** – Project summary and key information
- **3D Sensor Lab** – Interactive 3D sensor visualisation
- **Animated Wear Monitor** – Animated tool-wear monitoring demonstration
- **Model Evaluation** – Model performance and evaluation results
- **Prediction Lab** – Tool-wear prediction interface
- **Dataset Explorer** – Exploration of the machining dataset

The dashboard uses Plotly for interactive visualisation.

---

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Scientific Computing | SciPy |
| Machine Learning | Scikit-learn |
| Visualisation | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Hardware Simulation | ESP32, Wokwi |

---

## Project Structure

```text
NASA-CNC-Tool-Wear-Prediction/
│
├── NASA_Milling_Data/
│   ├── final_model/
│   ├── plots/
│   ├── Readme.pdf
│   ├── nasa_milling_cleaned_features.csv
│   ├── nasa_milling_features.csv
│   ├── nasa_milling_labeled.csv
│   ├── nasa_milling_modeling.csv
│   ├── regression_model_comparison.csv
│   ├── ridge_predictions.csv
│   └── tool_wear_correlations.csv
│
├── screenshots/
│   ├── 01_system_overview.png
│   ├── 01_system_overview1.png
│   ├── 01_system_overview2.png
│   ├── 02_3d_sensor_lab.png
│   ├── 02_3d_sensor_lab1.png
│   ├── 02_3d_sensor_lab2.png
│   ├── 03_animated_wear_monitor.png
│   ├── 03_animated_wear_monitor1.png
│   └── 03_animated_wear_monitor2.png
│
├── .gitignore
├── CNC_Prototype.png
├── README.md
│
├── all_case_correlation.py
├── case13_sensor_analysis.py
├── check_missing_data.py
├── check_sensor_quality.py
├── clean_nasa_data.py
├── clean_raw_sensor_data.py
├── compare_case_sensor_ranges.py
├── current_only_model.py
├── dashboard.py
├── data_analysis.py
├── evaluation.py
├── extract_nasa_features.py
├── feature_group_comparison.py
├── finalize_model.py
├── find_sensor_outliers.py
├── inspect_abnormal_run.py
├── inspect_case13.py
├── inspect_nasa.py
├── inspect_nasa_run.py
├── main.py
├── model.py
├── nasa_correlation_analysis.py
├── nasa_dashboard.py
├── nasa_visualization.py
├── prepare_modeling_data.py
├── regression_diagnostics.py
├── train_regression_models.py
├── validate_cleaned_data.py
└── visualization.py
```

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/jaisum147/NASA-CNC-Tool-Wear-Prediction.git
```

### 2. Open the project folder

```bash
cd NASA-CNC-Tool-Wear-Prediction
```

### 3. Install the required packages

```bash
pip install numpy pandas scipy matplotlib scikit-learn streamlit plotly joblib
```

### 4. Run the dashboard

```bash
streamlit run nasa_dashboard.py
```

The dashboard should open in your browser.

---

## Limitations

- The model is developed using a relatively small labelled dataset.
- Cross-validation performance may not represent performance on completely new machining conditions.
- The hardware prototype currently uses simulated sensor inputs.
- The prototype has not yet been validated on a physical CNC machine.
- The dashboard explores historical dataset information rather than receiving live CNC machine data.

---

## Future Improvements

- Connect real industrial sensors to the ESP32.
- Develop a reliable hardware-to-model communication pipeline.
- Test the prediction model using real machining measurements.
- Improve model generalisation with additional labelled data.
- Develop real-time tool-wear monitoring and alert functionality.

---

## Project Outcome

This project demonstrates an integrated approach to CNC tool-wear prediction by combining:

1. Industrial sensor-data analysis
2. Statistical feature engineering
3. Machine learning-based regression
4. Interactive data visualisation
5. An ESP32-based monitoring prototype simulation

It explores the potential of predictive maintenance and data-driven decision-making in smart manufacturing.

---

## Author

**Jaisum Brahma**  
B.Tech – Production Engineering  
National Institute of Technology Tiruchirappalli (NIT Trichy)

GitHub: [jaisum147](https://github.com/jaisum147)

---

*Developed as an academic and engineering project exploring Machine Learning, Predictive Maintenance, and Industry 4.0.*
