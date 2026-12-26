"""Headline KPI extraction from CityLearn evaluate_v2() tables and per-step logs."""
from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd

# Headline metrics -> evaluate_v2 (CityLearn 3.9.3) district KPI names
KPI_NAMES: dict[str, str] = {
    "carbon_kg": "district_emissions_total_control_kgco2",
    "energy_kwh": "district_energy_grid_total_import_control_kwh",
    "discomfort_ratio": "district_thermal_service_audit_discomfort_ratio",
    "peak_daily_kw": "district_energy_grid_shape_quality_peak_daily_average_control_kw",
    "peak_all_time_kw": "district_energy_grid_shape_quality_peak_all_time_average_control_kw",
}

METRIC_LABELS: dict[str, str] = {
    "carbon_kg": "Carbon emissions",
    "energy_kwh": "Grid electricity import",
    "discomfort_ratio": "Thermal discomfort (share of occupied hours)",
    "peak_daily_kw": "Average daily peak demand",
    "peak_all_time_kw": "Peak demand (episode)",
    "discomfort_degc_h": "Discomfort degree-hours",
}

# Metrics shown relative to no-control in the main tables
RELATIVE_METRICS = ("carbon_kg", "energy_kwh", "discomfort_degc_h", "peak_daily_kw")


def headline_kpis(kpis: pd.DataFrame, steps: Optional[pd.DataFrame] = None) -> dict:
    """District headline values from an evaluate_v2 table (+ extras from the per-step log)."""
    district = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
    out = {k: float(district.get(v, np.nan)) for k, v in KPI_NAMES.items()}
    if steps is not None and len(steps):
        out["discomfort_degc_h"] = float(steps["discomfort_degc"].sum())
        out["carbon_kg_reward"] = float(steps["carbon_kg"].sum())
        out["mean_reward"] = float(steps["reward"].mean())
        out["total_reward"] = float(steps["reward"].sum())
        out["mean_action_change"] = float(steps["action_change"].mean())
        out["steps"] = int(len(steps))
    return out


def relative_to(summary: Mapping[str, float], reference: Mapping[str, float]) -> dict:
    """Ratios method / reference for every metric both have (NaN if the reference is 0)."""
    out = {}
    for k, v in summary.items():
        r = reference.get(k)
        if isinstance(v, (int, float)) and isinstance(r, (int, float)):
            out[k] = float(v) / float(r) if r not in (0, 0.0) and np.isfinite(r) else np.nan
    return out


def mean_std(values) -> tuple[float, float]:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0
