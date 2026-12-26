"""Collect evaluation summaries from results/ and aggregate them over seeds (mean +- std)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from utils.kpis import mean_std, relative_to

ABS_METRICS = ("carbon_kg", "energy_kwh", "discomfort_ratio", "discomfort_degc_h", "peak_daily_kw", "peak_all_time_kw",
               "mean_reward")
REL_METRICS = ("carbon_kg", "energy_kwh", "discomfort_degc_h", "peak_daily_kw", "peak_all_time_kw")


def load_summaries(results: Path, experiment: str, tag: str = "test") -> Dict[int, dict]:
    """{seed: summary} for results/<experiment>/<seed>/eval_<tag>/summary.json."""
    out = {}
    root = Path(results) / experiment
    if not root.exists():
        return out
    for d in root.iterdir():
        f = d / f"eval_{tag}" / "summary.json"
        if d.is_dir() and d.name.isdigit() and f.exists():
            out[int(d.name)] = json.loads(f.read_text())
    return dict(sorted(out.items()))


def aggregate(results: Path, methods: Dict[str, str], reference: str, tag: str = "test") -> pd.DataFrame:
    """One row per method label: mean/std of absolute metrics and of seed-matched ratios to `reference`.

    methods: {display label: experiment name}. Baselines are deterministic, so a reference with fewer seeds is
    reused for every seed of the method (first available reference seed).
    """
    ref = load_summaries(results, reference, tag)
    rows = []
    for label, exp in methods.items():
        summ = load_summaries(results, exp, tag)
        if not summ:
            continue
        row = {"method": label, "experiment": exp, "n_seeds": len(summ), "seeds": ",".join(map(str, summ))}
        for m in ABS_METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = mean_std([s.get(m) for s in summ.values()])
        if ref:
            fallback = next(iter(ref.values()))
            ratios = [relative_to(s, ref.get(seed, fallback)) for seed, s in summ.items()]
            for m in REL_METRICS:
                row[f"{m}_rel_mean"], row[f"{m}_rel_std"] = mean_std([r.get(m) for r in ratios])
            deltas = [s.get("discomfort_ratio", np.nan) - ref.get(seed, fallback).get("discomfort_ratio", np.nan)
                      for seed, s in summ.items()]
            row["discomfort_ratio_delta_pp_mean"], row["discomfort_ratio_delta_pp_std"] = mean_std(
                [100 * d for d in deltas])
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(mean: float, std: float, digits: int = 3) -> str:
    if mean is None or not np.isfinite(mean):
        return "n/a"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def learning_curves(results: Path, experiment: str) -> pd.DataFrame:
    """Concatenate learning_curve.csv of every seed (column `seed` added)."""
    frames = []
    root = Path(results) / experiment
    for d in sorted(root.glob("[0-9]*")):
        f = d / "learning_curve.csv"
        if f.exists():
            df = pd.read_csv(f)
            df["seed"] = int(d.name)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
