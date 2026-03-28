from health_logic import (
    electrical_health,
    thermal_health,
    mechanical_health,
    context_health,
    overall_health,
    slip_ratio,
    early_degradation_index,
    estimate_rul_hours
)

def _clamp(x, lo, hi):
    return max(lo, min(hi, x))

def _effective_rpm(rpm: float, load_pct: float) -> float:
    """
    Minimal realism patch:
    - In real induction motors, higher load -> slightly lower rotor speed -> higher slip.
    - If user changes load but keeps RPM slider constant, slip would otherwise look "stuck".
    - We do a small, bounded coupling WITHOUT touching health_logic.

    Tune k if needed:
      k = 0.45 means +10% load => -4.5 rpm (small, realistic effect)
    """
    k = 0.45
    baseline_load = 60.0
    rpm_eff = float(rpm) - k * (float(load_pct) - baseline_load)
    return float(_clamp(rpm_eff, 1300.0, 1600.0))

def _calibrate_rul_hours(rul_hours_raw: float, overall: float, early_index: float, runtime_hours: float) -> float:
    """
    Minimal RUL sanity calibration (post-processing):
    - Keeps estimate_rul_hours() as the base logic (unchanged).
    - Enforces monotonic behavior: lower health => lower max RUL.
    - Prevents multi-year RUL when overall health is in Early/High risk zones.
    """
    rul_raw = float(rul_hours_raw)

    # Health factor (0..1)
    h = float(_clamp(overall / 100.0, 0.0, 1.0))

    # Early degradation index is usually higher when worse.
    # Convert it to a (0..1) penalty weight.
    e = float(_clamp(early_index / 100.0, 0.0, 1.0))

    # Base scaling: strong penalty when health drops and early_index rises
    # (still gentle enough not to "disturb" the engine output completely)
    scale = (0.20 + 0.80 * (h ** 2)) * (1.00 - 0.35 * e)

    rul_scaled = rul_raw * scale

    # Dynamic max cap in DAYS based on health:
    # - overall ~100 => up to ~900 days (≈2.5 years)
    # - overall ~60  => up to ~540 days (≈1.5 years)
    # - overall ~40  => up to ~360 days (≈1 year)
    # - overall ~20  => up to ~180 days (≈6 months)
    max_days = 180.0 + 720.0 * h
    max_hours = max_days * 24.0

    # Minimum floor: if critical, still show some non-zero (unless your engine gives 0)
    min_hours = 12.0  # half-day minimum (safe display floor)

    # Additional runtime sanity: if runtime_hours is very high, nudge down a bit
    # (does NOT replace your health_logic runtime handling; just prevents runaway)
    runtime = float(runtime_hours)
    runtime_penalty = _clamp(1.0 - (runtime / 8000.0) * 0.15, 0.70, 1.0)
    rul_scaled *= runtime_penalty

    rul_final = _clamp(rul_scaled, min_hours, max_hours)
    return float(rul_final)

def predict_motor_health(inputs):
    # ---- Physics Features ----
    # Key update: couple load -> effective rpm so slip is not constant when load changes
    rpm_eff = _effective_rpm(inputs["rpm"], inputs.get("load_pct", 60.0))
    slip = slip_ratio(rpm_eff)

    early_index = early_degradation_index(
        inputs["vibration"],
        inputs["current"],
        inputs["winding_temp"]
    )

    # ---- Physics-Informed Health ----
    elec = electrical_health(
        inputs["current"],
        inputs["voltage_dev"],
        inputs["power_factor"],
        inputs["power_kw"],
        slip
    )

    therm = thermal_health(
        inputs["winding_temp"],
        inputs["bearing_temp"],
        inputs["ambient_temp"]
    )

    mech = mechanical_health(
        inputs["vibration"],
        rpm_eff,   # use effective rpm for realism, but logic stays in health_logic
        slip
    )

    context = context_health(
        inputs["load_pct"],
        inputs["runtime_hours"],
        early_index
    )

    overall = overall_health(elec, therm, mech, context, early_index)

    # ---- RUL / LIFE EXPECTANCY ----
    rul_hours_raw = estimate_rul_hours(
        elec, therm, mech, context, early_index, inputs["runtime_hours"]
    )

    # Key update: RUL sanity calibration (keeps your base logic intact)
    rul_hours = _calibrate_rul_hours(
        rul_hours_raw=rul_hours_raw,
        overall=overall,
        early_index=early_index,
        runtime_hours=inputs["runtime_hours"]
    )

    rul_days = int(rul_hours / 24)

    return {
        "electrical": float(elec),
        "thermal": float(therm),
        "mechanical": float(mech),
        "context": float(context),
        "early_fault": float(100 - early_index),
        "slip": float(slip),
        "overall": float(overall),
        "rul_hours": int(rul_hours),
        "rul_days": int(rul_days),

        # Optional debug values (safe; remove if you don't want them)
        "rpm_effective": float(rpm_eff),
        "rul_hours_raw": float(rul_hours_raw),
    }
