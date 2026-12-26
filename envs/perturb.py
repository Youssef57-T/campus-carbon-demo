"""Dataset perturbations for sensitivity tests.

A perturbed dataset is a copy of the original dataset folder (schema.json, CSVs, LSTM .pth files) with edited CSVs:
    temp_offset         add degC to outdoor_dry_bulb_temperature and its 1-3 h forecasts (weather.csv)
    load_scale          multiply non_shiftable_load in every building CSV
    constant_ci         replace carbon_intensity by one constant (the mean over `ci_window`, default whole file)

The RL agent keeps the normalisation of the *unperturbed* training data (see envs.make_env.pin_normalization).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

PERTURBATIONS: dict[str, dict] = {
    "temp_plus2": {"temp_offset": 2.0},
    "load_plus20": {"load_scale": 1.2},
    "load_minus20": {"load_scale": 0.8},
    "ci_constant": {"constant_ci": True},
}


def dataset_dir(schema: str) -> Path:
    """Folder of a dataset given its CityLearn name or a schema.json path."""
    if str(schema).endswith(".json"):
        return Path(schema).resolve().parent
    from citylearn.data import DataSet

    return Path(DataSet().get_dataset(str(schema))).parent


def make_perturbed_dataset(schema: str, out_dir: str | Path, temp_offset: float = 0.0, load_scale: float = 1.0,
                           constant_ci: bool = False, ci_window: Optional[Sequence[int]] = None) -> Path:
    """Write a perturbed copy of `schema`'s dataset to `out_dir`; returns the new schema.json path."""
    src, out = dataset_dir(schema), Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    schema_path = out / "schema.json"
    spec = json.loads(schema_path.read_text())
    spec["root_directory"] = None  # files are next to schema.json
    schema_path.write_text(json.dumps(spec, indent=2))

    buildings = spec["buildings"]
    weather_files = {b["weather"] for b in buildings.values() if b.get("weather")}
    ci_files = {b["carbon_intensity"] for b in buildings.values() if b.get("carbon_intensity")}
    energy_files = {b["energy_simulation"] for b in buildings.values() if b.get("energy_simulation")}

    if temp_offset:
        for f in weather_files:
            df = pd.read_csv(out / f)
            cols = [c for c in df.columns if c.startswith("outdoor_dry_bulb_temperature")]
            df[cols] = df[cols] + float(temp_offset)
            df.to_csv(out / f, index=False)
    if load_scale != 1.0:
        for f in energy_files:
            df = pd.read_csv(out / f)
            df["non_shiftable_load"] = df["non_shiftable_load"] * float(load_scale)
            df.to_csv(out / f, index=False)
    if constant_ci:
        for f in ci_files:
            df = pd.read_csv(out / f)
            window = df["carbon_intensity"] if ci_window is None else \
                df["carbon_intensity"].iloc[int(ci_window[0]): int(ci_window[1]) + 1]
            df["carbon_intensity"] = float(window.mean())
            df.to_csv(out / f, index=False)
    (out / "PERTURBATION.json").write_text(json.dumps(
        {"source": str(src), "temp_offset": temp_offset, "load_scale": load_scale, "constant_ci": constant_ci,
         "ci_window": list(ci_window) if ci_window is not None else None}, indent=2))
    return schema_path


def perturbation_kwargs(name: str, cfg: Mapping) -> dict:
    """Keyword arguments for a named perturbation (constant CI = mean over the evaluation window)."""
    kw = dict(PERTURBATIONS[name])
    if kw.get("constant_ci"):
        split = cfg["evaluation"].get("split", "test")
        kw["ci_window"] = list(cfg["periods"][split])
    return kw
