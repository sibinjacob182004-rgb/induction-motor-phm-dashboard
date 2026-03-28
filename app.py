import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime
from typing import Optional, Dict, Any

from model import predict_motor_health
from recommendations import get_recommendations

from sklearn.ensemble import RandomForestRegressor
import shap
import matplotlib.pyplot as plt


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Induction Motor PHM Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# STYLES
# =========================
st.markdown(
    """
    <style>
      .app-title { font-size: 30px; font-weight: 700; margin-bottom: 4px; }
      .app-subtitle { font-size: 14px; color: #8a8f98; margin-top: 0px; margin-bottom: 14px; }
      .kpi-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px; padding: 14px; height: 100%;
      }
      .kpi-label { font-size: 12px; color: #9aa0a6; margin-bottom: 6px; }
      .kpi-value { font-size: 22px; font-weight: 700; margin-bottom: 2px; }
      .kpi-sub { font-size: 12px; color: #9aa0a6; }
      .section-title { font-size: 18px; font-weight: 700; margin-top: 8px; margin-bottom: 10px; }
      .card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 12px;
      }
      .card-title {
        font-size: 13px;
        color: #9aa0a6;
        margin-bottom: 6px;
        text-transform: uppercase;
      }
      .badge {
        display:inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        border: 1px solid rgba(255,255,255,0.12);
      }
      .muted { color: #9aa0a6; font-size: 12px; }
      .hr { border-top: 1px solid rgba(255,255,255,0.08); margin: 12px 0; }
      .pill {
        display:inline-block;
        padding: 4px 8px;
        border-radius: 999px;
        font-size: 12px;
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255,255,255,0.03);
        color: #cbd5e1;
        margin-right: 6px;
        margin-bottom: 6px;
      }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# HELPERS
# =========================
def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def status_label(score: float) -> str:
    if score >= 80:
        return "Healthy"
    elif score >= 60:
        return "Early Degradation"
    elif score >= 40:
        return "High Risk"
    else:
        return "Critical"


def status_color_hex(score: float) -> str:
    if score >= 80:
        return "#2e7d32"
    elif score >= 60:
        return "#f9a825"
    elif score >= 40:
        return "#ef6c00"
    else:
        return "#c62828"


def badge_html(text: str, color_hex: str) -> str:
    return f"<span class='badge' style='color:{color_hex}; border-color:{color_hex}33; background:{color_hex}1a;'>{text}</span>"


def card_score(title: str, score: float, subtitle: str):
    color = status_color_hex(score)
    label = status_label(score)
    st.markdown(
        f"""
        <div class="card">
          <div class="card-title">{title}</div>
          <div style="display:flex; align-items:baseline; justify-content:space-between;">
            <div style="font-size:22px; font-weight:700; color:{color};">{score:.1f}</div>
            <div>{badge_html(label, color)}</div>
          </div>
          <div class="hr"></div>
          <div class="muted">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.progress(int(max(0, min(100, score))))


def severity_from_overall(overall: float) -> str:
    if overall >= 80:
        return "LOW"
    elif overall >= 60:
        return "MODERATE"
    elif overall >= 40:
        return "HIGH"
    else:
        return "CRITICAL"


def severity_color(sev: str) -> str:
    return {
        "LOW": "#2e7d32",
        "MODERATE": "#f9a825",
        "HIGH": "#ef6c00",
        "CRITICAL": "#c62828"
    }.get(sev, "#9aa0a6")


def add_to_history(inputs: dict, results: dict, max_rows: int = 300):
    if "history" not in st.session_state:
        st.session_state["history"] = []

    st.session_state["history"].append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "overall": float(results["overall"]),
        "electrical": float(results["electrical"]),
        "thermal": float(results["thermal"]),
        "mechanical": float(results["mechanical"]),
        "context": float(results["context"]),
        "early_fault": float(results["early_fault"]),
        "slip": float(results["slip"]),
        "rul_days": int(results["rul_days"]),
        **{f"in_{k}": float(v) for k, v in inputs.items()}
    })

    st.session_state["history"] = st.session_state["history"][-max_rows:]


def build_alerts(inputs: dict, results: dict) -> pd.DataFrame:
    alerts = []

    if results["overall"] < 60:
        alerts.append(("System", "Degradation detected",
                       "Overall health below threshold",
                       "Inspect domain root causes and plan maintenance window"))

    if results["slip"] > 3:
        alerts.append(("Electrical/Mechanical", "Slip anomaly",
                       "Elevated slip suggests overload or rotor stress",
                       "Check load profile, coupling, and rotor condition"))

    if inputs["winding_temp"] > 95:
        alerts.append(("Thermal", "Winding overheating",
                       "Thermal stress accelerates insulation aging",
                       "Inspect cooling/ventilation; consider derating"))

    if inputs["bearing_temp"] > 90:
        alerts.append(("Thermal/Mechanical", "Bearing overheating",
                       "High bearing temperature suggests lubrication/bearing issues",
                       "Inspect lubrication and bearing condition"))

    if inputs["vibration"] > 6:
        alerts.append(("Mechanical", "High vibration",
                       "Possible bearing wear / misalignment / imbalance",
                       "Inspect bearings, alignment, base condition"))

    if results["early_fault"] < 70:
        alerts.append(("Diagnostics", "Incipient degradation",
                       "Early degradation indicator suggests micro-fault patterns",
                       "Monitor closely; schedule targeted inspection"))

    if results["rul_days"] < 90:
        alerts.append(("Prognostics", "Reduced remaining life",
                       "Limited operating window based on physics-informed aging",
                       "Plan maintenance within recommended window"))

    if not alerts:
        alerts.append(("System", "No active alerts",
                       "Operating within expected physical regime",
                       "Continue monitoring"))

    return pd.DataFrame(alerts, columns=["Domain", "Alert", "Description", "Recommended Action"])


# =========================
# PROBABLE FAULT DIAGNOSIS
# =========================
def _scale(x, lo, hi):
    if hi == lo:
        return 0.0
    return float(clamp((x - lo) / (hi - lo), 0.0, 1.0))


def fault_diagnosis(inputs: dict, results: dict):
    vib = float(inputs["vibration"])
    bt = float(inputs["bearing_temp"])
    wt = float(inputs["winding_temp"])
    at = float(inputs["ambient_temp"])
    cur = float(inputs["current"])
    vd = float(inputs["voltage_dev"])
    pf = float(inputs["power_factor"])
    ld = float(inputs["load_pct"])
    slip = float(results["slip"])

    thermal_delta = wt - at

    bearing_wear = 1.2 * _scale(vib, 3.0, 10.0) + 1.0 * _scale(bt, 80.0, 120.0)
    insulation_aging = 1.3 * _scale(wt, 90.0, 120.0) + 0.9 * _scale(thermal_delta, 40.0, 80.0)
    power_quality = 1.2 * _scale(vd, 5.0, 15.0) + 1.0 * _scale(1.0 - pf, 0.05, 0.5)
    overload = 1.1 * _scale(cur, 35.0, 60.0) + 1.0 * _scale(ld, 75.0, 100.0) + 0.9 * _scale(slip, 2.0, 6.0)
    rotor_issue = 1.3 * _scale(slip, 3.0, 6.0) + 0.8 * _scale(cur, 35.0, 60.0)

    faults = {
        "Bearing Wear / Misalignment": bearing_wear,
        "Insulation Thermal Aging": insulation_aging,
        "Power Quality / Electrical Stress": power_quality,
        "Overload / Mechanical Stress": overload,
        "Rotor Degradation (Slip-related)": rotor_issue
    }

    names = list(faults.keys())
    scores = np.array([faults[n] for n in names], dtype=float)

    exp = np.exp(scores - scores.max())
    probs = exp / exp.sum()

    df = pd.DataFrame({
        "Fault Type": names,
        "Confidence (%)": np.round(probs * 100.0, 1),
        "Score (internal)": np.round(scores, 3)
    }).sort_values("Confidence (%)", ascending=False)

    return df.iloc[0]["Fault Type"], float(df.iloc[0]["Confidence (%)"]), df


# =========================
# COST IMPACT ESTIMATOR
# =========================
def estimate_failure_risk(overall: float, rul_days: int):
    r1 = 1.0 / (1.0 + np.exp((overall - 55.0) / 7.5))
    r2 = 1.0 / (1.0 + np.exp((rul_days - 90.0) / 15.0))
    risk = 0.5 * r1 + 0.5 * r2
    return float(clamp(risk, 0.0, 0.95))


# =========================
# OPERATIONS ROI SIMULATOR (FLUCTUATION-AWARE + MC)
# =========================
def expected_risk_from_health(health: float) -> float:
    r = 1.0 / (1.0 + np.exp((health - 60.0) / 8.0))
    return float(clamp(r, 0.0, 0.98))


def recommended_load_from_health(overall_health: float, current_load: float) -> float:
    if overall_health >= 80:
        return float(clamp(current_load, 60, 100))
    if overall_health >= 65:
        return float(clamp(min(current_load, 90), 60, 100))
    if overall_health >= 50:
        return float(clamp(min(current_load, 85), 60, 100))
    return float(clamp(min(current_load, 82), 60, 100))


def _estimate_health_volatility_from_history(window: int = 30) -> float:
    hist = st.session_state.get("history", [])
    if len(hist) < 6:
        return 0.18

    df = pd.DataFrame(hist)
    if "overall" not in df.columns:
        return 0.18

    series = df["overall"].tail(window).astype(float).values
    if len(series) < 6:
        return 0.18

    diffs = np.diff(series)
    vol = float(np.std(diffs))
    return float(clamp(vol, 0.08, 0.80))


def simulate_ops_scenario(
    start_health: float,
    start_rul_days: int,
    load_pct: float,
    days: int,
    revenue_per_day_at_100: float,
    gross_margin: float,
    downtime_cost_per_day: float,
    maintenance_cost_event: float,
    planned_maint_threshold: float = 45.0,
    health_decay_base: float = 0.013,
    load_exponent: float = 2.0,
    noise_std: float = 0.18,
    transient_prob: float = 0.07,
    transient_mag: tuple = (0.8, 2.4),
    transient_len: tuple = (1, 3),
    seed: Optional[int] = None
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    h = float(start_health)
    rul = int(start_rul_days)
    rows = []
    maintenance_done = False

    active_transient = None  # {"mag": float, "ticks": int}

    for d in range(days + 1):
        if active_transient is None and rng.random() < transient_prob:
            mag = float(rng.uniform(transient_mag[0], transient_mag[1]) * rng.choice([-1.0, 1.0]))
            ticks = int(rng.integers(transient_len[0], transient_len[1] + 1))
            active_transient = {"mag": mag, "ticks": ticks}

        transient_today = 0.0
        if active_transient is not None:
            transient_today = float(active_transient["mag"])
            active_transient["ticks"] -= 1
            if active_transient["ticks"] <= 0:
                active_transient = None

        risk = expected_risk_from_health(h)

        revenue = revenue_per_day_at_100 * (load_pct / 100.0)
        profit_gross = revenue * gross_margin
        expected_downtime_cost = risk * downtime_cost_per_day

        maint_cost_today = 0.0
        maint_event = 0
        if (not maintenance_done) and (h <= planned_maint_threshold):
            maint_cost_today = float(maintenance_cost_event)
            maintenance_done = True
            maint_event = 1
            h = min(95.0, h + 28.0)
            rul = min(3650, rul + 180)

        profit_net = profit_gross - expected_downtime_cost - maint_cost_today

        rows.append({
            "day": d,
            "load_pct": float(load_pct),
            "health": float(h),
            "risk": float(risk),
            "rul_days": int(rul),
            "revenue": float(revenue),
            "gross_profit": float(profit_gross),
            "expected_downtime_cost": float(expected_downtime_cost),
            "maintenance_cost": float(maint_cost_today),
            "maintenance_event": int(maint_event),
            "transient_health_shock": float(transient_today),
            "net_profit": float(profit_net),
        })

        decay_points = (health_decay_base * 100.0) * (load_pct / 100.0) ** load_exponent
        noise = float(rng.normal(0.0, noise_std))
        h = h - decay_points + noise + transient_today

        extra_rul_drop = int(max(0.0, (65.0 - h) / 25.0) * (load_pct / 100.0))
        rul = max(0, rul - (1 + extra_rul_drop))

        h = float(clamp(h, 0.0, 100.0))

    df = pd.DataFrame(rows)
    df["cum_net_profit"] = df["net_profit"].cumsum()
    df["cum_downtime_cost"] = df["expected_downtime_cost"].cumsum()
    df["cum_revenue"] = df["revenue"].cumsum()
    return df


def simulate_ops_monte_carlo(
    start_health: float,
    start_rul_days: int,
    load_pct: float,
    days: int,
    revenue_per_day_at_100: float,
    gross_margin: float,
    downtime_cost_per_day: float,
    maintenance_cost_event: float,
    planned_maint_threshold: float,
    health_decay_base: float,
    load_exponent: float,
    noise_std: float,
    n_sims: int = 60,
) -> Dict[str, Any]:
    paths = []
    maint_count = 0
    min_healths = []

    for i in range(int(n_sims)):
        df = simulate_ops_scenario(
            start_health=start_health,
            start_rul_days=start_rul_days,
            load_pct=load_pct,
            days=days,
            revenue_per_day_at_100=revenue_per_day_at_100,
            gross_margin=gross_margin,
            downtime_cost_per_day=downtime_cost_per_day,
            maintenance_cost_event=maintenance_cost_event,
            planned_maint_threshold=planned_maint_threshold,
            health_decay_base=health_decay_base,
            load_exponent=load_exponent,
            noise_std=noise_std,
            seed=1000 + i
        )
        paths.append(df)
        maint_count += int(df["maintenance_event"].sum() > 0)
        min_healths.append(float(df["health"].min()))

    end_profit = np.array([float(p["cum_net_profit"].iloc[-1]) for p in paths], dtype=float)
    end_down = np.array([float(p["cum_downtime_cost"].iloc[-1]) for p in paths], dtype=float)

    mat_profit = np.vstack([p["cum_net_profit"].values for p in paths])
    mat_down = np.vstack([p["cum_downtime_cost"].values for p in paths])
    mat_health = np.vstack([p["health"].values for p in paths])
    mat_risk = np.vstack([p["risk"].values for p in paths])

    def band(mat):
        return {
            "mean": mat.mean(axis=0),
            "p10": np.percentile(mat, 10, axis=0),
            "p90": np.percentile(mat, 90, axis=0),
        }

    return {
        "profit_end_mean": float(end_profit.mean()),
        "profit_end_p10": float(np.percentile(end_profit, 10)),
        "profit_end_p90": float(np.percentile(end_profit, 90)),
        "down_end_mean": float(end_down.mean()),
        "down_end_p10": float(np.percentile(end_down, 10)),
        "down_end_p90": float(np.percentile(end_down, 90)),
        "p_maintenance": float(maint_count / max(1, int(n_sims))),
        "min_health_mean": float(np.mean(min_healths)),
        "series_profit": band(mat_profit),
        "series_down": band(mat_down),
        "series_health": band(mat_health),
        "series_risk": band(mat_risk),
        "days": np.arange(0, days + 1),
    }


# =========================
# SHAP SURROGATE MODEL
# =========================
FEATURE_ORDER = [
    "current", "voltage_dev", "power_factor", "power_kw",
    "winding_temp", "bearing_temp", "ambient_temp",
    "vibration", "rpm", "load_pct", "runtime_hours"
]


def to_feature_row(inputs: dict) -> pd.DataFrame:
    return pd.DataFrame([[inputs[k] for k in FEATURE_ORDER]], columns=FEATURE_ORDER)


def train_surrogate_if_needed(n_samples: int = 900, random_state: int = 42):
    if "surrogate_model" in st.session_state and "surrogate_bg" in st.session_state:
        return

    rng = np.random.default_rng(random_state)
    X_list, y_list = [], []

    for _ in range(n_samples):
        x = {
            "current": int(rng.integers(10, 61)),
            "voltage_dev": int(rng.integers(0, 16)),
            "power_factor": float(rng.uniform(0.5, 1.0)),
            "power_kw": int(rng.integers(5, 51)),
            "winding_temp": int(rng.integers(40, 121)),
            "bearing_temp": int(rng.integers(40, 121)),
            "ambient_temp": int(rng.integers(20, 61)),
            "vibration": float(rng.uniform(0.5, 10.0)),
            "rpm": int(rng.integers(1300, 1601)),
            "load_pct": int(rng.integers(30, 101)),
            "runtime_hours": int(rng.integers(0, 5001)),
        }
        y = float(predict_motor_health(x)["overall"])
        X_list.append([x[k] for k in FEATURE_ORDER])
        y_list.append(y)

    X = pd.DataFrame(X_list, columns=FEATURE_ORDER)
    y = pd.Series(y_list, name="overall")

    model = RandomForestRegressor(
        n_estimators=250,
        random_state=random_state,
        max_depth=12,
        n_jobs=-1
    )
    model.fit(X, y)

    bg = X.sample(n=min(200, len(X)), random_state=random_state)
    st.session_state["surrogate_model"] = model
    st.session_state["surrogate_bg"] = bg


# =========================
# REAL-TIME SIMULATION (UPDATED: MODE TARGETS)
# =========================
BASELINE = {
    "current": 25.0,
    "voltage_dev": 2.0,
    "power_factor": 0.90,
    "power_kw": 18.0,
    "winding_temp": 75.0,
    "bearing_temp": 65.0,
    "ambient_temp": 30.0,
    "vibration": 2.0,
    "rpm": 1485.0,
    "load_pct": 60.0,
    "runtime_hours": 800.0
}

NOISE_PCT = 0.03  # ±3%
NOISY_KEYS = [
    "current", "voltage_dev", "power_factor", "power_kw",
    "winding_temp", "bearing_temp", "ambient_temp",
    "vibration", "rpm", "load_pct"
]

DRIFT_NORMAL = 0.0005
DRIFT_FAULT = 0.0030

TRANSIENT_PROB = 0.10
TRANSIENT_MAG = (0.08, 0.20)
TRANSIENT_LEN = (2, 4)
TRANSIENT_KEYS = ["current", "vibration", "winding_temp", "bearing_temp", "voltage_dev", "power_factor", "rpm"]


def _apply_noise(x: dict) -> dict:
    for k in NOISY_KEYS:
        jitter = np.random.uniform(-NOISE_PCT, NOISE_PCT)
        x[k] = float(x[k]) * (1.0 + jitter)
    return x


def _apply_drift(x: dict, mode: str) -> dict:
    drift = DRIFT_NORMAL if mode == "Normal (stable)" else DRIFT_FAULT
    x["vibration"] += BASELINE["vibration"] * drift
    x["winding_temp"] += 0.03 if mode == "Normal (stable)" else 0.12
    x["bearing_temp"] += 0.02 if mode == "Normal (stable)" else 0.08
    return x


def _start_transient() -> dict:
    return {
        "key": str(np.random.choice(TRANSIENT_KEYS)),
        "mag": float(np.random.uniform(*TRANSIENT_MAG) * np.random.choice([-1.0, 1.0])),
        "ticks_left": int(np.random.randint(TRANSIENT_LEN[0], TRANSIENT_LEN[1] + 1))
    }


def _apply_transient(x: dict) -> dict:
    if "sim_transient" not in st.session_state:
        st.session_state.sim_transient = None

    if st.session_state.sim_transient is None and np.random.rand() < TRANSIENT_PROB:
        st.session_state.sim_transient = _start_transient()

    tr = st.session_state.sim_transient
    if tr is not None:
        k = tr["key"]
        x[k] = float(BASELINE[k]) * (1.0 + float(tr["mag"]))
        tr["ticks_left"] -= 1
        st.session_state.sim_transient = tr if tr["ticks_left"] > 0 else None

    return x


def init_sim_state(force_reset: bool = False):
    if "sim_t" not in st.session_state:
        st.session_state.sim_t = 0
    if "sim_inputs" not in st.session_state or force_reset:
        st.session_state.sim_inputs = dict(BASELINE)
        st.session_state.sim_transient = None


def _mode_target(mode: str) -> dict:
    t = dict(BASELINE)

    if mode == "Overload scenario":
        t.update({
            "load_pct": 95.0,
            "current": 48.0,
            "power_kw": 42.0,
            "rpm": 1445.0,
            "winding_temp": 92.0,
            "bearing_temp": 78.0,
            "vibration": 3.2,
            "voltage_dev": 4.0,
            "power_factor": 0.86
        })

    elif mode == "Bearing fault":
        t.update({
            "load_pct": 70.0,
            "current": 30.0,
            "power_kw": 22.0,
            "rpm": 1475.0,
            "winding_temp": 78.0,
            "bearing_temp": 95.0,
            "vibration": 6.5,
            "voltage_dev": 2.5,
            "power_factor": 0.90
        })

    elif mode == "Cooling failure":
        t.update({
            "load_pct": 75.0,
            "current": 33.0,
            "power_kw": 24.0,
            "rpm": 1468.0,
            "winding_temp": 110.0,
            "bearing_temp": 98.0,
            "vibration": 2.6,
            "voltage_dev": 2.5,
            "power_factor": 0.88
        })

    elif mode == "Voltage imbalance":
        t.update({
            "load_pct": 75.0,
            "current": 36.0,
            "power_kw": 26.0,
            "rpm": 1472.0,
            "winding_temp": 85.0,
            "bearing_temp": 72.0,
            "vibration": 2.5,
            "voltage_dev": 10.0,
            "power_factor": 0.78
        })

    return t


def step_simulation(mode: str):
    x = st.session_state.sim_inputs
    x["runtime_hours"] = float(x["runtime_hours"]) + 1.0

    target = _mode_target(mode)

    # pull towards mode target (fixes: overload really stays overloaded)
    alpha = 0.30
    for k in target:
        if k == "runtime_hours":
            continue
        x[k] = float(x[k]) + alpha * (float(target[k]) - float(x[k]))

    # small random walk so it's "alive"
    x["load_pct"] += np.random.normal(0, 0.5)
    x["current"] += np.random.normal(0, 0.4)
    x["power_kw"] += np.random.normal(0, 0.3)
    x["rpm"] += np.random.normal(0, 1.0)
    x["winding_temp"] += np.random.normal(0, 0.25)
    x["bearing_temp"] += np.random.normal(0, 0.20)
    x["vibration"] += np.random.normal(0, 0.08)
    x["voltage_dev"] += np.random.normal(0, 0.15)
    x["power_factor"] += np.random.normal(0, 0.004)

    x = _apply_drift(x, mode)
    x = _apply_noise(x)
    x = _apply_transient(x)

    x["current"] = clamp(x["current"], 10, 60)
    x["voltage_dev"] = clamp(x["voltage_dev"], 0, 15)
    x["power_factor"] = clamp(x["power_factor"], 0.5, 1.0)
    x["power_kw"] = clamp(x["power_kw"], 5, 50)
    x["winding_temp"] = clamp(x["winding_temp"], 40, 120)
    x["bearing_temp"] = clamp(x["bearing_temp"], 40, 120)
    x["ambient_temp"] = clamp(x["ambient_temp"], 20, 60)
    x["vibration"] = clamp(x["vibration"], 0.5, 10.0)
    x["rpm"] = clamp(x["rpm"], 1300, 1600)
    x["load_pct"] = clamp(x["load_pct"], 30, 100)
    x["runtime_hours"] = clamp(x["runtime_hours"], 0, 5000)

    st.session_state.sim_inputs = x
    st.session_state.sim_t += 1


# =========================
# HEADER
# =========================
st.markdown("<div class='app-title'>Induction Motor PHM Dashboard</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='app-subtitle'>Physics-informed monitoring + real-time simulation, diagnostics, RUL and explainability.</div>",
    unsafe_allow_html=True
)

# =========================
# SIDEBAR
# =========================
st.sidebar.header("Controls")

st.sidebar.subheader("Real-time Simulation")
init_sim_state()

run_live = st.sidebar.toggle("Run live simulation", value=False, key="run_live_simulation_toggle")

sim_mode = st.sidebar.selectbox(
    "Simulation mode",
    ["Normal (stable)", "Overload scenario", "Bearing fault", "Cooling failure", "Voltage imbalance"],
    index=0,
    key="sim_mode_selectbox"
)

tick = st.sidebar.slider("Update interval (seconds)", 0.5, 3.0, 1.0, 0.5, key="tick_slider")

cA, cB = st.sidebar.columns(2)
with cA:
    reset_sim = st.sidebar.button("Reset sim", use_container_width=True, key="reset_sim_btn")
with cB:
    clear_trends = st.sidebar.button("Clear trends", use_container_width=True, key="clear_trends_btn")

st.sidebar.markdown("---")
st.sidebar.subheader("Cost Impact Estimator")
downtime_cost_per_hour = st.sidebar.number_input(
    "Downtime cost per hour (₹)", min_value=0, value=50000, step=5000, key="downtime_cost_input"
)
expected_downtime_hours = st.sidebar.number_input(
    "Expected downtime (hours)", min_value=0.0, value=8.0, step=1.0, key="expected_downtime_input"
)

st.sidebar.markdown("---")
enable_shap = st.sidebar.toggle("Enable SHAP (surrogate ML)", value=False, key="enable_shap_toggle")

if "prev_run_live" not in st.session_state:
    st.session_state.prev_run_live = False
if "prev_sim_mode" not in st.session_state:
    st.session_state.prev_sim_mode = sim_mode

if run_live and not st.session_state.prev_run_live:
    init_sim_state(force_reset=True)

if run_live and sim_mode == "Normal (stable)" and st.session_state.prev_sim_mode != sim_mode:
    init_sim_state(force_reset=True)

st.session_state.prev_run_live = run_live
st.session_state.prev_sim_mode = sim_mode

if reset_sim:
    init_sim_state(force_reset=True)
    st.session_state.sim_t = 0

if clear_trends:
    st.session_state["history"] = []

if run_live:
    st.sidebar.success("Simulation ACTIVE: Inputs are auto-generated")
else:
    st.sidebar.info("Simulation OFF: Using manual inputs (sliders)")

# =========================
# INPUTS
# =========================
if not run_live:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Manual Inputs")

    with st.sidebar.expander("Electrical", expanded=True):
        current = st.slider("Stator Current (A)", 10, 60, 25, key="in_current")
        voltage_dev = st.slider("Voltage Deviation (%)", 0, 15, 3, key="in_voltage_dev")
        power_factor = st.slider("Power Factor", 0.5, 1.0, 0.9, key="in_pf")
        power_kw = st.slider("Power Consumption (kW)", 5, 50, 20, key="in_power_kw")

    with st.sidebar.expander("Thermal", expanded=True):
        winding_temp = st.slider("Winding Temperature (°C)", 40, 120, 75, key="in_winding_temp")
        bearing_temp = st.slider("Bearing Temperature (°C)", 40, 120, 65, key="in_bearing_temp")
        ambient_temp = st.slider("Ambient Temperature (°C)", 20, 60, 30, key="in_ambient_temp")

    with st.sidebar.expander("Mechanical", expanded=True):
        vibration = st.slider("Vibration RMS (mm/s)", 0.5, 10.0, 2.0, key="in_vibration")
        rpm = st.slider("Rotor Speed (RPM)", 1300, 1600, 1480, key="in_rpm")

    with st.sidebar.expander("Operational", expanded=True):
        load_pct = st.slider("Load (%)", 30, 100, 65, key="in_load_pct")
        runtime_hours = st.slider("Runtime Since Maintenance (hours)", 0, 5000, 800, key="in_runtime")

    inputs = {
        "current": current,
        "voltage_dev": voltage_dev,
        "power_factor": power_factor,
        "power_kw": power_kw,
        "winding_temp": winding_temp,
        "bearing_temp": bearing_temp,
        "ambient_temp": ambient_temp,
        "vibration": vibration,
        "rpm": rpm,
        "load_pct": load_pct,
        "runtime_hours": runtime_hours
    }

else:
    step_simulation(sim_mode)
    inputs = dict(st.session_state.sim_inputs)

    st.sidebar.markdown("### Live Sensor Feed")
    st.sidebar.write({
        "current(A)": round(inputs["current"], 2),
        "vibration(mm/s)": round(inputs["vibration"], 2),
        "winding_temp(°C)": round(inputs["winding_temp"], 2),
        "bearing_temp(°C)": round(inputs["bearing_temp"], 2),
        "rpm": round(inputs["rpm"], 1),
        "load(%)": round(inputs["load_pct"], 1),
        "voltage_dev(%)": round(inputs["voltage_dev"], 2),
        "power_factor": round(inputs["power_factor"], 3),
    })

    if st.session_state.get("sim_transient") is not None:
        tr = st.session_state["sim_transient"]
        st.sidebar.warning(
            f"Transient event active: {tr['key']} ({tr['mag']*100:+.1f}%), {tr['ticks_left']} ticks left"
        )

# =========================
# MODEL PREDICTION
# =========================
results = predict_motor_health(inputs)
alerts_df = build_alerts(inputs, results)
add_to_history(inputs, results)

top_fault, top_conf, fault_table = fault_diagnosis(inputs, results)
risk_prob = estimate_failure_risk(float(results["overall"]), int(results["rul_days"]))
estimated_cost_avoided = risk_prob * float(downtime_cost_per_hour) * float(expected_downtime_hours)

# =========================
# KPI HEADER
# =========================
sev = severity_from_overall(results["overall"])
sev_color = severity_color(sev)

k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Overall Health</div>
          <div class="kpi-value" style="color:{status_color_hex(results['overall'])};">{results["overall"]:.1f}</div>
          <div class="kpi-sub">{status_label(results["overall"])}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Remaining Useful Life</div>
          <div class="kpi-value">{results["rul_days"]} days</div>
          <div class="kpi-sub">{results["rul_hours"]} hours</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Risk Severity</div>
          <div class="kpi-value" style="color:{sev_color};">{sev}</div>
          <div class="kpi-sub">Derived from overall health</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Probable Fault</div>
          <div class="kpi-value">{top_conf:.1f}%</div>
          <div class="kpi-sub">{top_fault}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k5:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Estimated Downtime Cost Avoided</div>
          <div class="kpi-value">₹{estimated_cost_avoided:,.0f}</div>
          <div class="kpi-sub">Risk × downtime × cost/hour</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================
# TABS
# =========================
tab_health, tab_trends, tab_actions, tab_ops, tab_shap = st.tabs(
    ["Health", "Prognostics (Trends)", "Diagnostics & Actions", "Operations ROI", "SHAP Explainability"]
)

with tab_health:
    st.markdown("<div class='section-title'>Domain Health</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        card_score("Electrical Health", results["electrical"],
                   "From current, voltage deviation, power factor, power, and slip coupling.")
    with c2:
        card_score("Thermal Health", results["thermal"],
                   "From winding/bearing temps and thermal stress relative to ambient.")
    with c3:
        card_score("Mechanical Health", results["mechanical"],
                   "From vibration, RPM-normalized mechanical stress, and slip coupling.")

    c4, c5 = st.columns(2)
    with c4:
        card_score("Operational Context", results["context"],
                   "From load, runtime since maintenance, and early degradation influence.")
    with c5:
        card_score("Early Degradation Indicator", results["early_fault"],
                   "Incipient degradation proxy from vibration, current, and winding temperature.")

    st.markdown("<div class='section-title'>Current Operating Tags</div>", unsafe_allow_html=True)
    tags = [
        f"Mode: {sim_mode}" if run_live else "Mode: Manual",
        f"Slip: {results['slip']:.2f}%",
        f"Load: {inputs['load_pct']:.0f}%",
        f"Runtime: {inputs['runtime_hours']:.0f} h",
        f"Vibration: {inputs['vibration']:.2f} mm/s",
        f"Winding: {inputs['winding_temp']:.0f}°C",
        f"Bearing: {inputs['bearing_temp']:.0f}°C",
        f"Voltage dev: {inputs['voltage_dev']:.0f}%",
        f"PF: {inputs['power_factor']:.2f}",
    ]
    st.markdown("".join([f"<span class='pill'>{t}</span>" for t in tags]), unsafe_allow_html=True)

with tab_trends:
    st.markdown("<div class='section-title'>Live Trends (Snapshots)</div>", unsafe_allow_html=True)
    hist = pd.DataFrame(st.session_state.get("history", []))

    if len(hist) >= 2:
        hist["timestamp"] = pd.to_datetime(hist["timestamp"])
        hist = hist.set_index("timestamp")
        st.line_chart(hist[["overall", "electrical", "thermal", "mechanical", "context"]])
        st.line_chart(hist[["rul_days"]])
    else:
        st.info("Not enough data points yet. Wait a few seconds to accumulate snapshots.")

    csv = pd.DataFrame(st.session_state.get("history", [])).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download snapshot history (CSV)",
        data=csv,
        file_name="motor_phm_snapshots.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_csv_btn"
    )

with tab_actions:
    st.markdown("<div class='section-title'>Active Alerts</div>", unsafe_allow_html=True)
    st.dataframe(alerts_df, use_container_width=True, hide_index=True)

    st.markdown("<div class='section-title'>Probable Fault Diagnosis</div>", unsafe_allow_html=True)
    st.info(f"Most probable fault: **{top_fault}** (confidence: **{top_conf:.1f}%**)")

    st.dataframe(
        fault_table.drop(columns=["Score (internal)"]),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("<div class='section-title'>Next Actions (Maintenance Plan)</div>", unsafe_allow_html=True)
    recs = get_recommendations(
        results["electrical"], results["thermal"], results["mechanical"],
        results["context"], results["overall"]
    )
    for r in recs:
        if r.startswith("[CRITICAL]"):
            st.error(r)
        elif r.startswith("[HIGH]"):
            st.warning(r)
        else:
            st.info(r)

    st.markdown("<div class='section-title'>Business Impact</div>", unsafe_allow_html=True)
    st.write(f"Estimated failure risk (near window): **{risk_prob*100:.1f}%**")
    st.write(f"Estimated downtime cost avoided (if maintained now): **₹{estimated_cost_avoided:,.0f}**")

with tab_ops:
    st.markdown("<div class='section-title'>Operations vs Maintenance: Long-run Business View</div>", unsafe_allow_html=True)

    auto_noise = _estimate_health_volatility_from_history(window=30)

    st.markdown("### Business assumptions (edit these to match your plant)")
    b1, b2, b3, b4 = st.columns(4)

    with b1:
        horizon_days = st.number_input(
            "Horizon (days)",
            min_value=30,
            max_value=1500,
            value=720,
            step=30,
            key="ops_horizon"
        )
    with b2:
        revenue_per_day_at_100 = st.number_input(
            "Revenue/day at 100% load (₹)",
            min_value=0.0,
            value=400000.0,
            step=50000.0,
            key="ops_rev_day"
        )
    with b3:
        gross_margin = st.slider("Gross margin (%)", 5, 80, 20, 1, key="ops_margin") / 100.0
    with b4:
        default_downtime_cost_day = float(downtime_cost_per_hour) * float(expected_downtime_hours)
        downtime_cost_per_day = st.number_input(
            "Downtime cost/day (₹)",
            min_value=0.0,
            value=float(default_downtime_cost_day),
            step=50000.0,
            key="ops_downtime_day"
        )

    b5, b6, b7, b8 = st.columns(4)
    with b5:
        maintenance_cost_event = st.number_input(
            "Planned maintenance cost (₹)",
            min_value=0.0,
            value=250000.0,
            step=25000.0,
            key="ops_maint_cost"
        )
    with b6:
        planned_threshold = st.slider("Schedule maintenance if health ≤", 10, 80, 45, 1, key="ops_threshold")
    with b7:
        target_load = st.slider("Reduced load for comparison (%)", 60, 100, 82, 1, key="ops_target_load")
    with b8:
        n_sims = st.slider("Monte Carlo runs (shows volatility)", 10, 200, 60, 10, key="ops_mc_runs")

    st.markdown("### Realism knobs (fluctuation-aware)")
    r1, r2, r3 = st.columns(3)
    with r1:
        health_decay_base = st.slider("Base degradation (per day)", 0.005, 0.03, 0.013, 0.001, key="ops_decay")
    with r2:
        load_exponent = st.slider("Load stress exponent", 1.2, 3.0, 2.0, 0.1, key="ops_exp")
    with r3:
        noise_std = st.slider(
            "Fluctuation strength (auto from live trends)",
            0.05, 0.90, float(auto_noise), 0.01, key="ops_noise"
        )

    current_load = float(inputs["load_pct"])
    start_health = float(results["overall"])
    start_rul = int(results["rul_days"])

    auto_rec = recommended_load_from_health(start_health, current_load)

    st.caption(
        f"Current load: {current_load:.0f}% | "
        f"Auto recommended load (from health): {auto_rec:.0f}% | "
        f"Auto volatility from recent data: {auto_noise:.2f}"
    )

    keep = simulate_ops_monte_carlo(
        start_health=start_health,
        start_rul_days=start_rul,
        load_pct=current_load,
        days=int(horizon_days),
        revenue_per_day_at_100=float(revenue_per_day_at_100),
        gross_margin=float(gross_margin),
        downtime_cost_per_day=float(downtime_cost_per_day),
        maintenance_cost_event=float(maintenance_cost_event),
        planned_maint_threshold=float(planned_threshold),
        health_decay_base=float(health_decay_base),
        load_exponent=float(load_exponent),
        noise_std=float(noise_std),
        n_sims=int(n_sims),
    )

    reduced = simulate_ops_monte_carlo(
        start_health=start_health,
        start_rul_days=start_rul,
        load_pct=float(target_load),
        days=int(horizon_days),
        revenue_per_day_at_100=float(revenue_per_day_at_100),
        gross_margin=float(gross_margin),
        downtime_cost_per_day=float(downtime_cost_per_day),
        maintenance_cost_event=float(maintenance_cost_event),
        planned_maint_threshold=float(planned_threshold),
        health_decay_base=float(health_decay_base),
        load_exponent=float(load_exponent),
        noise_std=float(noise_std),
        n_sims=int(n_sims),
    )

    keep_profit = float(keep["profit_end_mean"])
    reduce_profit = float(reduced["profit_end_mean"])
    delta_profit = reduce_profit - keep_profit

    keep_down = float(keep["down_end_mean"])
    reduce_down = float(reduced["down_end_mean"])
    delta_down = keep_down - reduce_down

    kA, kB, kC, kD = st.columns(4)
    with kA:
        st.metric("Expected net profit (keep load)", f"₹{keep_profit:,.0f}")
        st.caption(f"P10–P90: ₹{keep['profit_end_p10']:,.0f} to ₹{keep['profit_end_p90']:,.0f}")
    with kB:
        st.metric("Expected net profit (reduced load)", f"₹{reduce_profit:,.0f}", delta=f"₹{delta_profit:,.0f}")
        st.caption(f"P10–P90: ₹{reduced['profit_end_p10']:,.0f} to ₹{reduced['profit_end_p90']:,.0f}")
    with kC:
        st.metric("Expected downtime cost avoided", f"₹{delta_down:,.0f}")
        st.caption(f"Keep P(maint): {keep['p_maintenance']*100:.1f}% | Reduced P(maint): {reduced['p_maintenance']*100:.1f}%")
    with kD:
        st.metric("Min health (expected)", f"{keep['min_health_mean']:.1f} → {reduced['min_health_mean']:.1f}")
        st.caption("Lower min-health = higher breakdown chance")

    st.markdown("### Charts (Mean + P10/P90 bands)")
    days_idx = keep["days"]

    chart_profit = pd.DataFrame({
        "Keep profit (mean)": keep["series_profit"]["mean"],
        "Keep profit (P10)": keep["series_profit"]["p10"],
        "Keep profit (P90)": keep["series_profit"]["p90"],
        "Reduced profit (mean)": reduced["series_profit"]["mean"],
        "Reduced profit (P10)": reduced["series_profit"]["p10"],
        "Reduced profit (P90)": reduced["series_profit"]["p90"],
    }, index=days_idx)
    st.line_chart(chart_profit)

    chart_down = pd.DataFrame({
        "Keep downtime (mean)": keep["series_down"]["mean"],
        "Keep downtime (P10)": keep["series_down"]["p10"],
        "Keep downtime (P90)": keep["series_down"]["p90"],
        "Reduced downtime (mean)": reduced["series_down"]["mean"],
        "Reduced downtime (P10)": reduced["series_down"]["p10"],
        "Reduced downtime (P90)": reduced["series_down"]["p90"],
    }, index=days_idx)
    st.line_chart(chart_down)

    chart_health = pd.DataFrame({
        "Keep health (mean)": keep["series_health"]["mean"],
        "Keep health (P10)": keep["series_health"]["p10"],
        "Keep health (P90)": keep["series_health"]["p90"],
        "Reduced health (mean)": reduced["series_health"]["mean"],
        "Reduced health (P10)": reduced["series_health"]["p10"],
        "Reduced health (P90)": reduced["series_health"]["p90"],
    }, index=days_idx)
    st.line_chart(chart_health)

    chart_risk = pd.DataFrame({
        "Keep risk (mean)": keep["series_risk"]["mean"],
        "Keep risk (P10)": keep["series_risk"]["p10"],
        "Keep risk (P90)": keep["series_risk"]["p90"],
        "Reduced risk (mean)": reduced["series_risk"]["mean"],
        "Reduced risk (P10)": reduced["series_risk"]["p10"],
        "Reduced risk (P90)": reduced["series_risk"]["p90"],
    }, index=days_idx)
    st.line_chart(chart_risk)

    st.markdown("### Manager Summary (auto, fluctuation-aware)")
    if delta_profit > 0:
        st.success(
            f"With live volatility **{noise_std:.2f}**, reducing load to **{target_load:.0f}%** is projected to "
            f"**increase expected net profit by ₹{delta_profit:,.0f}** over **{horizon_days} days** "
            f"and avoid expected downtime cost of **₹{delta_down:,.0f}**. "
            f"Also, maintenance-trigger probability shifts **{keep['p_maintenance']*100:.1f}% → {reduced['p_maintenance']*100:.1f}%**."
        )
    else:
        st.warning(
            f"At these assumptions (and volatility **{noise_std:.2f}**), reduced load shows **₹{abs(delta_profit):,.0f}** lower expected profit. "
            f"Try: higher downtime cost/day, higher horizon, or higher base degradation to match your plant’s reality."
        )

    st.info(
        "Tip: This tab reacts to live fluctuations because it calibrates volatility from your recent health trend and runs Monte Carlo futures."
    )

with tab_shap:
    st.markdown("<div class='section-title'>SHAP Explainability</div>", unsafe_allow_html=True)

    if not enable_shap:
        st.info("Turn ON **Enable SHAP (surrogate ML)** in the sidebar to compute SHAP explanations.")
    else:
        st.write(
            "SHAP explains a **surrogate ML model** trained to mimic the outputs of the **physics engine**. "
            "Physics engine remains the ground truth."
        )

        train_surrogate_if_needed()
        model = st.session_state["surrogate_model"]
        bg = st.session_state["surrogate_bg"]
        x_row = to_feature_row(inputs)

        pred_surrogate = float(model.predict(x_row)[0])
        st.caption(
            f"Surrogate overall health: {pred_surrogate:.2f} | "
            f"Physics engine overall health: {float(results['overall']):.2f}"
        )

        explainer = shap.TreeExplainer(model, data=bg)
        shap_values = explainer(x_row)

        fig = plt.figure()
        shap.plots.bar(shap_values[0], max_display=11, show=False)
        st.pyplot(fig, clear_figure=True)

        contrib = pd.DataFrame({
            "feature": x_row.columns,
            "value": x_row.iloc[0].values,
            "shap_value": shap_values.values[0]
        }).sort_values("shap_value", key=lambda s: np.abs(s), ascending=False)

        st.dataframe(contrib, use_container_width=True, hide_index=True)

st.caption("Induction Motor PHM Prototype — Physics-informed monitoring + real-time simulation + diagnostics + RUL + SHAP (surrogate) + Operations ROI (business alignment).")

if run_live:
    time.sleep(tick)
    st.rerun()
