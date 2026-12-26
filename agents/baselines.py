"""Baseline controllers and alpha computation.

no-control
    Storage idle (battery and DHW tank action 0). The cooling device delivers the dataset's own cooling demand
    (CityLearn's ``dataset_demand`` HVAC action, the same thermostat its business-as-usual reference uses).
    NOTE: in this dataset the cooling action is the heat pump's power fraction in [0, 1], so the literal
    "all actions 0" would switch air-conditioning off (67% occupied discomfort in a 1-week test). We therefore
    interpret "no control" as "no storage control + conventional thermostat".

rule-based (carbon-aware storage RBC)
    Each step, compare the current grid carbon intensity with the median of the last 24 hours of carbon intensity
    (including the current hour; fewer hours at the start of an episode):
        CI < median -> charge   battery and DHW tank at +0.5
        CI > median -> discharge battery and DHW tank at -0.5
        CI = median -> idle (0)
    Cooling follows the dataset demand exactly as in no-control ("cool normally").

CLI
    python -m agents.baselines --config configs/base.yaml --compute-alpha
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from typing import Any, Callable, List, Optional

import numpy as np

HVAC_ACTIONS = ("cooling_device", "heating_device", "cooling_or_heating_device")
STORAGE_ACTIONS = ("electrical_storage", "dhw_storage", "cooling_storage", "heating_storage")


def _hvac_action(building, name: str) -> float:
    from citylearn.agents.baseline import _RuleBaselineAgent

    return float(_RuleBaselineAgent.dataset_demand_hvac_action(building, name))


def no_control_action(env) -> np.ndarray:
    """Flat physical action vector: storage 0, HVAC meets the dataset demand (clipped to the action bounds)."""
    u = env.unwrapped
    values: List[float] = []
    for b in u.buildings:
        low, high = b.action_space.low, b.action_space.high
        for i, name in enumerate(b.active_actions):
            v = _hvac_action(b, name) if name in HVAC_ACTIONS else 0.0
            values.append(float(np.clip(v, low[i], high[i])))
    return np.asarray(values, dtype=np.float32)


class Controller:
    """Minimal controller interface used by the evaluation loop (acts in the physical action space)."""

    name = "controller"
    physical_actions = True  # False -> acts in the normalised [-1, 1] space with normalised observations

    def reset(self, env) -> None:
        pass

    def act(self, observation: Any, env) -> np.ndarray:
        raise NotImplementedError


class NoControl(Controller):
    name = "no_control"

    def act(self, observation, env) -> np.ndarray:
        return no_control_action(env)


class CarbonRuleBased(Controller):
    """Charge storage when carbon intensity is below its rolling 24 h median, discharge when above."""

    name = "rule_based"

    def __init__(self, window_hours: int = 24, magnitude: float = 0.5):
        self.window_hours = int(window_hours)
        self.magnitude = float(magnitude)
        self.history: deque = deque(maxlen=self.window_hours)

    def reset(self, env) -> None:
        self.history = deque(maxlen=self.window_hours)

    @staticmethod
    def current_carbon_intensity(env) -> float:
        u = env.unwrapped
        b = u.buildings[0]
        return float(b.carbon_intensity.carbon_intensity[b.time_step])

    def storage_signal(self, ci: float) -> float:
        """+magnitude (charge), -magnitude (discharge) or 0, given the current CI and the stored history."""
        self.history.append(ci)
        median = float(np.median(self.history))
        if ci < median:
            return self.magnitude
        if ci > median:
            return -self.magnitude
        return 0.0

    def act(self, observation, env) -> np.ndarray:
        signal = self.storage_signal(self.current_carbon_intensity(env))
        action = no_control_action(env)
        u = env.unwrapped
        i = 0
        for b in u.buildings:
            low, high = b.action_space.low, b.action_space.high
            for j, name in enumerate(b.active_actions):
                if name in ("electrical_storage", "dhw_storage"):
                    action[i] = float(np.clip(signal, low[j], high[j]))
                i += 1
        return action


BASELINES: dict[str, Callable[[], Controller]] = {
    "no_control": NoControl,
    "rule_based": CarbonRuleBased,
}


def make_baseline(name: str) -> Controller:
    if name not in BASELINES:
        raise KeyError(f"Unknown baseline {name!r}; choose from {sorted(BASELINES)}")
    return BASELINES[name]()


def rollout(env, controller: Controller, max_steps: Optional[int] = None) -> float:
    """Run one episode with `controller` on a physical-action env; return the summed reward."""
    obs, _ = env.reset()
    controller.reset(env)
    total, steps, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, _ = env.step(controller.act(obs, env))
        total += float(reward)
        steps += 1
        done = terminated or truncated or (max_steps is not None and steps >= max_steps)
    return total


def compute_alpha(cfg: dict) -> dict:
    """alpha = 1 / mean(C_t) of no-control over the full training window; saved to results/alpha/<key>.json."""
    from envs.make_env import alpha_path, find_wrapper, make_env
    from envs.wrappers import StepLoggerWrapper

    env = make_env(cfg, "train", seed=0, normalize_obs=False, rescale_actions=False, log_steps=True,
                   alpha=1.0, training_episodes=False)
    rollout(env, NoControl())
    log = find_wrapper(env, StepLoggerWrapper).to_dataframe()
    mean_c = float(log["carbon_kg"].mean())
    out = {
        "alpha": 1.0 / mean_c,
        "mean_carbon_kg_per_step": mean_c,
        "mean_discomfort_degc_per_step": float(log["discomfort_degc"].mean()),
        "steps": int(len(log)),
        "window": list(cfg["periods"]["train"]),
        "dataset": str(cfg["dataset"]["schema"]),
        "buildings": cfg["dataset"].get("buildings"),
        "controller": "no_control",
    }
    path = alpha_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def main(argv: Optional[List[str]] = None) -> None:
    from utils.config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--mode", default=None, choices=["smoke", "full"])
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    p.add_argument("--compute-alpha", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.mode, args.set)
    if args.compute_alpha:
        out = compute_alpha(cfg)
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
