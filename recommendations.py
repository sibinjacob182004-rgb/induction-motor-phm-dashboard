# recommendations.py

from typing import List

def get_recommendations(electrical: float, thermal: float, mechanical: float, context: float, overall: float) -> List[str]:
    recs: List[str] = []

    # Severity buckets
    if overall < 40:
        sev = "CRITICAL"
    elif overall < 60:
        sev = "HIGH"
    elif overall < 80:
        sev = "MEDIUM"
    else:
        sev = "LOW"

    # --- Bearing / Mechanical dominant ---
    if mechanical < 65:
        if sev in ["CRITICAL", "HIGH"]:
            recs.append("[HIGH] Bearing/Vibration: Perform vibration spectrum check (BPFO/BPFI) within 24h.")
            recs.append("[HIGH] Bearing/Vibration: Inspect lubrication immediately (contamination / grease breakdown).")
            recs.append("[HIGH] Bearing/Vibration: Check alignment & coupling (misalignment/looseness) in the same shift.")
        else:
            recs.append("[MEDIUM] Bearing/Vibration: Trend vibration RMS + temperature every 30–60 min for the next 6 hours.")
            recs.append("[MEDIUM] Bearing/Vibration: Schedule alignment check in next maintenance slot (≤ 7 days).")

    # --- Thermal dominant ---
    if thermal < 65:
        if sev in ["CRITICAL", "HIGH"]:
            recs.append("[HIGH] Thermal: Inspect cooling airflow/fan + ventilation immediately.")
            recs.append("[HIGH] Thermal: Verify load and consider derating until temps stabilize.")
        else:
            recs.append("[MEDIUM] Thermal: Track winding & bearing temps for 6–12 hours; flag if rising trend continues.")

    # --- Electrical dominant ---
    if electrical < 65:
        if sev in ["CRITICAL", "HIGH"]:
            recs.append("[HIGH] Electrical: Check voltage imbalance/harmonics and tighten power connections.")
            recs.append("[HIGH] Electrical: Inspect current rise vs load (possible overload or rotor bar issue).")
        else:
            recs.append("[MEDIUM] Electrical: Run power-quality snapshot (imbalance, THD) and compare with baseline.")

    # --- Context / Operations ---
    if context < 65:
        recs.append("[MEDIUM] Operations: Review load profile + runtime since last maintenance; avoid sustained overload periods.")

    # --- Fallback: never vague ---
    if not recs:
        recs.append("[LOW] No immediate maintenance action required. Continue standard monitoring and periodic inspection.")

    # Upgrade generic "monitor closely" type messages into time-bound actions
    # (keeps your UI from ever outputting vague text)
    recs = [
        r.replace("Monitor closely", "Trend key signals every 30–60 min for the next 6 hours; escalate if slope increases")
        for r in recs
    ]

    return recs
