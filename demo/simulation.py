"""Run a controller and no-control side by side, hour by hour, under the same conditions (no Streamlit code here)."""
from __future__ import annotations

import copy
import json
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd

from agents.baselines import Controller, make_baseline
from envs.make_env import find_wrapper, make_env
from envs.perturb import dataset_dir, make_perturbed_dataset
from envs.wrappers import StepLoggerWrapper
from experiments.evaluate import env_flags, load_run_controller
from utils.config import ROOT, load_config, load_saved_config

RESULTS = ROOT / "results"
SEED = 0
AUGUST_START = 1464  # dataset row of August 1, 00:00 (start of the test period)
AUGUST_DAYS = 31
MAX_DAYS = 7
COMFORT_BAND = 2.0  # degC, evaluation.comfort_band in configs/base.yaml

BUILDINGS = [f"Building_{i}" for i in range(1, 7)]
CONTROLLERS: dict[str, str] = {
    "ppo": "PPO",
    "sac": "SAC",
    "ppo_lagrangian": "PPO-Lagrangian",
    "rule_based": "Rule-based",
}
# The file each reported result was produced with (PPO-Lagrangian is evaluated on its final model).
WEIGHTS = {"ppo": "best_model.zip", "sac": "best_model.zip", "ppo_lagrangian": "model.zip"}


class MissingWeights(FileNotFoundError):
    """The trained model file is not on this machine (weights are not in the repository)."""


def latest_start_day(days: int) -> int:
    """Last August day a run of `days` full days can start (a run needs one data row after its last hour)."""
    return AUGUST_DAYS - days


@dataclass(frozen=True)
class Scenario:
    controller: str
    start_day: int  # day of August
    days: int
    temp_offset: float = 0.0  # degC added to the outdoor temperature
    load_change: float = 0.0  # fraction, 0.2 = 20% more electricity use

    def __post_init__(self):
        if self.controller not in CONTROLLERS:
            raise ValueError(f"Unknown controller {self.controller!r}; choose from {sorted(CONTROLLERS)}")
        if not 1 <= self.days <= MAX_DAYS:
            raise ValueError(f"days must be 1 to {MAX_DAYS}, got {self.days}")
        if not 1 <= self.start_day <= latest_start_day(self.days):
            raise ValueError(f"a {self.days}-day run must start between August 1 and {latest_start_day(self.days)}")

    @property
    def window(self) -> tuple[int, int]:
        """Inclusive dataset rows; N rows give N - 1 control steps, so this is exactly 24 * days steps."""
        start = AUGUST_START + 24 * (self.start_day - 1)
        return start, start + 24 * self.days

    @property
    def changed(self) -> bool:
        return bool(self.temp_offset or self.load_change)


def load_controller(name: str) -> Controller:
    if name not in WEIGHTS:
        return make_baseline(name)
    run_dir = RESULTS / name / str(SEED)
    path = run_dir / WEIGHTS[name]
    if not path.exists():
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        raise MissingWeights(f"Trained model not found: {shown.as_posix()}. "
                             "Get trained_weights.zip from the project team and extract it in the project's root "
                             "folder. The Rule-based controller works without it.")
    return load_run_controller(run_dir)


def _config(name: str) -> dict:
    if name in WEIGHTS:
        return load_saved_config(RESULTS / name / str(SEED))
    return load_config("configs/base.yaml", "full")


@lru_cache(maxsize=None)
def _changed_dataset(schema: str, temp_offset: float, load_change: float) -> str:
    out = Path(tempfile.mkdtemp(prefix="campus-demo-")) / "dataset"
    return str(make_perturbed_dataset(schema, out, temp_offset=temp_offset, load_scale=1.0 + load_change))


class _Run:
    """One environment with its controller, advanced one hour at a time."""

    def __init__(self, scenario: Scenario, controller: Controller, schema_override: Optional[str], cfg: dict):
        cfg = copy.deepcopy(cfg)
        cfg["dataset"]["schema_override"] = schema_override
        self.controller = controller
        self.env = make_env(cfg, "test", SEED, log_steps=True, training_episodes=False, window=scenario.window,
                            **env_flags(controller))
        self.log = find_wrapper(self.env, StepLoggerWrapper)
        self.obs, _ = self.env.reset(seed=SEED)
        controller.reset(self.env)
        self.done = False

    def step(self) -> dict:
        action = self.controller.act(self.obs, self.env)
        self.obs, _, terminated, truncated, _ = self.env.step(action)
        self.done = terminated or truncated
        row = dict(self.log.rows[-1])
        for name, seen in zip(self.log.building_names, self.env.unwrapped.reward_function.last_observations):
            row[f"{name}/solar_generation"] = abs(float(seen["solar_generation"]))
        return row


def run_live(scenario: Scenario, controller: Controller) -> Iterator[tuple[dict, dict]]:
    """Yield (controlled hour, no-control hour). The controller decides each action as the simulation advances."""
    cfg = _config(scenario.controller)
    schema = None
    if scenario.changed:
        schema = _changed_dataset(str(cfg["dataset"]["schema"]), scenario.temp_offset, scenario.load_change)
    controlled = _Run(scenario, controller, schema, cfg)
    reference = _Run(scenario, make_baseline("no_control"), schema, cfg)
    while not controlled.done:
        yield controlled.step(), reference.step()


def equipment() -> dict[str, dict[str, float]]:
    """Installed equipment per building, from the dataset's schema."""
    schema = json.loads((dataset_dir(_config("rule_based")["dataset"]["schema"]) / "schema.json").read_text())
    size = lambda b, device, key: float(schema["buildings"][b][device]["attributes"][key])  # noqa: E731
    return {b: {"solar_kw": size(b, "pv", "nominal_power"), "battery_kwh": size(b, "electrical_storage", "capacity"),
                "tank_kwh": size(b, "dhw_storage", "capacity"), "cooling_kw": size(b, "cooling_device", "nominal_power")}
            for b in BUILDINGS}


def building_names(rows: pd.DataFrame) -> list[str]:
    return [c.split("/")[0] for c in rows.columns if c.endswith("/set_point")]


def hourly_co2(rows: pd.DataFrame) -> pd.Series:
    """kg CO2 per hour as the report counts it: on the district's net import, so buildings can share surplus power.

    The step log's `carbon_kg` column clips each building separately (the reward's definition) and reads higher.
    """
    return rows["carbon_intensity"] * rows["district_net_consumption"].clip(lower=0)


def summarise(rows: pd.DataFrame) -> dict:
    """Total CO2 and the share of occupied building-hours more than COMFORT_BAND from the set point."""
    names = building_names(rows)
    occupied = np.array([rows[f"{b}/occupant_count"] > 0 for b in names])
    outside = np.array([(rows[f"{b}/indoor_temperature"] - rows[f"{b}/set_point"]).abs() > COMFORT_BAND
                        for b in names])
    hours = int(occupied.sum())
    return {"co2_kg": float(hourly_co2(rows).sum()),
            "discomfort_share": float((occupied & outside).sum() / hours) if hours else 0.0}
