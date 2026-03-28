# security.py
from __future__ import annotations

import os
import time
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import streamlit as st


# -----------------------------
# Secure secrets (no hardcoding)
# -----------------------------
def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """
    Fetch secrets securely:
      1) Streamlit secrets (st.secrets)
      2) Environment variables
      3) default
    """
    try:
        if hasattr(st, "secrets") and name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass

    return os.getenv(name, default)


# -----------------------------
# Rate limiting (session-based)
# -----------------------------
@dataclass(frozen=True)
class RateLimitConfig:
    max_calls: int = 30
    per_seconds: int = 60
    message: str = "Too many requests. Please slow down."
    cooldown_seconds: int = 5


def _now() -> float:
    return time.time()


def rate_limit(action: str, cfg: RateLimitConfig, user_key: Optional[str] = None) -> None:
    """
    Best-effort rate limiting for Streamlit UI:
    - Streamlit apps aren't classic REST endpoints; we limit expensive UI actions per session.
    - action: unique id for action, e.g. "csv_download", "shap_compute"
    """
    bucket_key = f"{action}:{user_key or 'session'}"
    store = st.session_state.setdefault("_rate_limit_store", {})
    entry = store.get(bucket_key)
    now = _now()

    if entry is None:
        store[bucket_key] = {"window_start": now, "count": 1, "cooldown_until": 0.0}
        return

    if now < float(entry.get("cooldown_until", 0.0)):
        retry = int(entry["cooldown_until"] - now)
        st.error(f"{cfg.message}\n\nRetry after ~{retry}s.")
        st.stop()

    window_start = float(entry.get("window_start", now))
    count = int(entry.get("count", 0))

    if now - window_start >= cfg.per_seconds:
        entry["window_start"] = now
        entry["count"] = 1
        entry["cooldown_until"] = 0.0
        store[bucket_key] = entry
        return

    count += 1
    entry["count"] = count

    if count > cfg.max_calls:
        entry["cooldown_until"] = now + cfg.cooldown_seconds
        store[bucket_key] = entry
        st.error(f"{cfg.message}\n\nRetry after ~{cfg.cooldown_seconds}s.")
        st.stop()

    store[bucket_key] = entry


# -----------------------------
# Input validation & sanitization
# -----------------------------
_SCHEMA: Dict[str, Tuple[type, Tuple[float, float]]] = {
    "current": (float, (10.0, 60.0)),
    "voltage_dev": (float, (0.0, 15.0)),
    "power_factor": (float, (0.5, 1.0)),
    "power_kw": (float, (5.0, 50.0)),
    "winding_temp": (float, (40.0, 120.0)),
    "bearing_temp": (float, (40.0, 120.0)),
    "ambient_temp": (float, (20.0, 60.0)),
    "vibration": (float, (0.5, 10.0)),
    "rpm": (float, (1300.0, 1600.0)),
    "load_pct": (float, (30.0, 100.0)),
    "runtime_hours": (float, (0.0, 5000.0)),
}


def validate_motor_inputs(inputs: Mapping[str, Any]) -> Dict[str, float]:
    """
    Strict validation:
    - Reject unexpected fields
    - Require all fields
    - Numeric type checks + finite checks
    - Bounds checks
    """
    if not isinstance(inputs, Mapping):
        raise ValueError("Inputs must be a dictionary-like mapping.")

    unexpected = set(inputs.keys()) - set(_SCHEMA.keys())
    if unexpected:
        raise ValueError(f"Unexpected fields: {sorted(list(unexpected))}")

    missing = set(_SCHEMA.keys()) - set(inputs.keys())
    if missing:
        raise ValueError(f"Missing required fields: {sorted(list(missing))}")

    out: Dict[str, float] = {}
    for k, (_, (mn, mx)) in _SCHEMA.items():
        v = inputs.get(k)
        try:
            fv = float(v)
        except Exception:
            raise ValueError(f"Invalid value for '{k}' (must be numeric). Got: {v!r}")

        if not math.isfinite(fv):
            raise ValueError(f"Invalid value for '{k}' (must be finite). Got: {fv!r}")

        if fv < mn or fv > mx:
            raise ValueError(f"Out of range '{k}': {fv} not in [{mn}, {mx}]")

        out[k] = fv

    return out
