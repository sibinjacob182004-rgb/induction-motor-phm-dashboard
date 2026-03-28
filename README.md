# ⚙️ Physics-Informed Induction Motor PHM Dashboard

A GitHub-style **Prognostics & Health Management (PHM)** dashboard for **induction motors** that delivers:

- **Health scoring** (Electrical / Thermal / Mechanical / Context)
- **Early degradation detection**
- **Remaining Useful Life (RUL)** estimation
- **Probable fault diagnosis** with confidence
- **Cost impact estimator** (₹ downtime cost avoided)
- **SHAP explainability** (via surrogate ML model)
- **Real-time runtime simulation** (digital twin) + trends

Built with **Streamlit** for hackathon demos and industrial-style monitoring UX.

---

## 📌 Problem Statement

Unplanned induction motor failures cause costly downtime and safety risk. Traditional maintenance is often:
- Reactive (after failure),
- schedule-based (wasteful), or
- black-box ML (hard to trust).

This project provides a **physics-informed, explainable** monitoring system that detects degradation early and predicts failure windows.

---

## ✨ Key Features

### ✅ Physics-Informed Health Scoring
Health is computed from interpretable, physics-linked indicators such as:
- load stress & slip behavior
- thermal stress (winding/bearing vs ambient)
- vibration severity (bearing/misalignment indicators)
- electrical anomalies (voltage deviation, PF changes)

### ⏳ Remaining Useful Life (RUL)
Predicts remaining life in:
- **hours** and **days**
- with **risk windows** to plan maintenance

### 🧪 Real-Time Simulation (Digital Twin)
Live streaming input generation for demo/testing:
- Normal (stable)
- Overload scenario
- Bearing fault
- Cooling failure
- Voltage imbalance

**Normal (stable)** is mean-reverting to baseline, so it stays healthy and realistic.

### 🧠 Probable Fault Diagnosis (with confidence)
Auto-labels likely fault type, e.g.:
- Bearing Wear / Misalignment
- Insulation Thermal Aging
- Overload / Mechanical Stress
- Power Quality / Electrical Stress
- Rotor Degradation (Slip-related)

### 💰 Cost Impact Estimator
Translates technical condition into business value:
- failure risk probability
- **estimated downtime cost avoided (₹)**

### 🔍 SHAP Explainability (Surrogate ML)
SHAP is applied to a **surrogate RandomForest** trained to mimic the **physics engine outputs**:
- feature contribution ranking
- transparent “why” behind predictions  
Physics engine remains the ground truth.

### 📈 Live Trends + CSV Export
- continuous snapshots
- time-series charts for health and RUL
- export history to CSV

---

## 🏗️ System Architecture

```text
Sensor Inputs / Simulation
        |
        v
Physics-Informed Health Engine
        |
        +--> Domain Scores (Elec/Therm/Mech/Context)
        |
        +--> RUL Estimation (hours/days)
        |
        +--> Fault Diagnosis (confidence distribution)
        |
        +--> Business Impact (₹ cost avoided)
        |
        +--> SHAP Explainability (surrogate ML)
        |
        v
Streamlit Dashboard (UI + Trends)
