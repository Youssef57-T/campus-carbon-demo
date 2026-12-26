"""Ask a trained model what it would do in a situation typed by the user.

A question starts from a recorded hour. Typed values replace recorded ones, then all 87 inputs go through the same
scaling as in training, and the answer goes through the same action mapping as in a live run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
from gymnasium.wrappers import RescaleAction

from agents.baselines import Controller, no_control_action
from demo.simulation import AUGUST_START, BUILDINGS, SEED, _config
from envs.make_env import find_wrapper, make_env
from envs.wrappers import ResidualHVACWrapper

WARM_UP_HOURS = 24


@dataclass(frozen=True)
class Field:
    label: str
    source: str  # the simulator's name for this input
    shared: bool = False  # one value for the whole district


FIELDS: dict[str, Field] = {
    "outdoor_temperature": Field("Outdoor temperature", "outdoor_dry_bulb_temperature", shared=True),
    "carbon_intensity": Field("Grid CO₂", "carbon_intensity", shared=True),
    "indoor_temperature": Field("Indoor temperature", "indoor_dry_bulb_temperature"),
    "target_temperature": Field("Target temperature", "indoor_dry_bulb_temperature_cooling_set_point"),
    "people": Field("People home", "occupant_count"),
    "battery": Field("Battery level", "electrical_storage_soc"),
    "tank": Field("Hot-water tank level", "dhw_storage_soc"),
}


@dataclass(frozen=True)
class Decision:
    """Physical actions: cooling as a share of full power, storage as a share of capacity (+ in, - out)."""

    cooling: float
    usual_cooling: float
    battery: float
    tank: float


class Situation:
    """One recorded hour of August. Asking questions never changes it, so it can be shared."""

    def __init__(self, controller: str, day: int, hour: int):
        if not (1 <= day <= 30 and 0 <= hour <= 23):
            raise ValueError(f"choose August 1 to 30 and hour 0 to 23, got day {day}, hour {hour}")
        row = AUGUST_START + 24 * (day - 1) + hour
        # Simulate the day before with no control: in a simulation's first hour, weather and CO2 still read as 0.
        self.env = make_env(_config(controller), "test", SEED, log_steps=True, training_episodes=False,
                            window=(row - WARM_UP_HOURS, row + 24))
        self.env.reset(seed=SEED)
        self.district = self.env.unwrapped
        idle = np.zeros(self.env.action_space.shape, dtype=np.float32)  # residual control: 0 is no-control
        for _ in range(WARM_UP_HOURS):
            self.live_observation = self.env.step(idle)[0]
        self.raw = {b.name: dict(b.observations(include_all=False, normalize=False, periodic_normalization=False))
                    for b in self.district.buildings}

    def recorded(self, building: str) -> dict[str, float]:
        return {name: float(self.raw[building][field.source]) for name, field in FIELDS.items()}

    def observation(self, changes: Mapping[str, float], building: Optional[str] = None) -> np.ndarray:
        """The model's input, in the order it was trained on: shared values once, then each building's own."""
        values, shared = [], set()
        for i, b in enumerate(self.district.buildings):
            raw = dict(self.raw[b.name])
            for name, value in changes.items():
                if FIELDS[name].shared or b.name == building:
                    raw[FIELDS[name].source] = value
            scaled = b.transform_observations(raw, normalize=True, periodic_normalization=True)
            if i == 0:
                own = b.transform_observations({k: v for k, v in raw.items()
                                                if k not in self.district.shared_observations},
                                               normalize=True, periodic_normalization=True)
                shared = set(scaled) - set(own)
            values += [v for k, v in scaled.items() if i == 0 or k not in shared]
        return np.asarray(values, dtype=np.float32)

    def decide(self, controller: Controller, changes: Optional[Mapping[str, float]] = None,
               building: Optional[str] = None) -> dict[str, Decision]:
        action = controller.act(self.observation(changes or {}, building), self.env)
        physical = find_wrapper(self.env, ResidualHVACWrapper).action(find_wrapper(self.env, RescaleAction).action(action))
        usual, start, decisions = no_control_action(self.district), 0, {}
        for b in self.district.buildings:
            at = {device: start + i for i, device in enumerate(b.active_actions)}
            start += len(at)
            decisions[b.name] = Decision(float(physical[at["cooling_device"]]), float(usual[at["cooling_device"]]),
                                         float(physical[at["electrical_storage"]]), float(physical[at["dhw_storage"]]))
        return decisions

    def beyond_training(self, changes: Mapping[str, float], building: str) -> list[str]:
        """Labels of typed values outside the range the model saw in training."""
        b = next(b for b in self.district.buildings if b.name == building)
        low, high = b.periodic_normalized_observation_space_limits
        return [FIELDS[n].label for n, v in changes.items()
                if not low[FIELDS[n].source] <= v <= high[FIELDS[n].source]]

    def battery_floor(self, building: str) -> float:
        b = next(b for b in self.district.buildings if b.name == building)
        return 1.0 - float(b.electrical_storage.depth_of_discharge)


def cooling_text(cooling: float, usual: float) -> str:
    if cooling < 0.0005:
        return "Off" if usual >= 0.0005 else "Off, as usual"
    if usual < 0.0005:
        return "On, unlike usual"
    change = 100 * (cooling / usual - 1)
    return "Same as usual" if abs(change) < 0.5 else f"{abs(change):.0f}% {'more' if change > 0 else 'less'} than usual"


def storage_text(action: float, level: float, floor: float, fill: str, draw: str) -> str:
    if abs(action) < 0.005:
        return "Hold"
    if action > 0:
        return "Hold (already full)" if level >= 0.999 else f"{fill} {action:.0%}"
    return "Hold (already at its minimum)" if level <= floor + 0.001 else f"{draw} {-action:.0%}"
