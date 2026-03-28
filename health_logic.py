def clamp(value, min_value=0, max_value=100):
    return max(min_value, min(max_value, value))


# -------- PHYSICS DERIVED FEATURES --------

def slip_ratio(rpm, sync_rpm=1500):
    return clamp(((sync_rpm - rpm) / sync_rpm) * 100, 0, 10)


def thermal_stress_index(winding_temp, ambient_temp):
    return clamp((winding_temp - ambient_temp) * 1.2, 0, 100)


def mechanical_stress_index(vibration, rpm):
    return clamp(vibration * (1500 / max(rpm, 1)), 0, 100)


def electrical_load_index(current, power_kw):
    return clamp((current * power_kw) / 10, 0, 100)


# -------- PHYSICS-INFORMED HEALTH --------

def electrical_health(current, voltage_dev, power_factor, power_kw, slip):
    score = 100
    score -= (current - 20) * 1.2
    score -= voltage_dev * 2
    score -= (1 - power_factor) * 35
    score -= slip * 3
    score -= electrical_load_index(current, power_kw) * 0.1
    return clamp(score)


def thermal_health(winding_temp, bearing_temp, ambient_temp):
    thermal_stress = thermal_stress_index(winding_temp, ambient_temp)
    score = 100
    score -= thermal_stress * 0.4
    score -= (bearing_temp - 60) * 1.2
    return clamp(score)


def mechanical_health(vibration, rpm, slip):
    mech_stress = mechanical_stress_index(vibration, rpm)
    score = 100
    score -= mech_stress * 0.6
    score -= vibration * 4
    score -= slip * 2
    return clamp(score)


# -------- EARLY FAULT (INCIPIENT) --------

def early_degradation_index(vibration, current, winding_temp):
    index = (vibration * 2) + (current * 0.5) + (winding_temp * 0.2)
    return clamp(index, 0, 100)


def context_health(load_pct, runtime_hours, early_index):
    score = 100
    score -= (load_pct - 60) * 0.5
    score -= runtime_hours * 0.008
    score -= early_index * 0.2
    return clamp(score)


def overall_health(elec, therm, mech, context, early_index):
    return clamp(
        0.28 * elec +
        0.28 * therm +
        0.24 * mech +
        0.10 * context +
        0.10 * (100 - early_index)
    )


# -------- RUL / LIFE EXPECTANCY (PROGNOSTICS) --------

def estimate_rul_hours(
    elec, therm, mech, context, early_index, runtime_hours
):
    BASE_LIFE_HOURS = 40000  # typical industrial motor design life

    degradation_factor = (
        (100 - elec) * 0.25 +
        (100 - therm) * 0.30 +
        (100 - mech) * 0.25 +
        (100 - context) * 0.10 +
        early_index * 0.10
    ) / 100

    aging_multiplier = 1 + degradation_factor
    effective_used_life = runtime_hours * aging_multiplier

    remaining_life = BASE_LIFE_HOURS - effective_used_life

    return max(0, int(remaining_life))
