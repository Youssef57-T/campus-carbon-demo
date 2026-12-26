"""Gymnasium wrappers used on top of CityLearnEnv.

Stack built by :func:`envs.make_env.make_env` (innermost first)::

    CityLearnEnv -> RewardBridgeWrapper -> [StepLoggerWrapper] -> [NormalizedObservationWrapper]
                 -> StableBaselines3Wrapper -> [SingleBuildingWrapper] -> [RescaleAction to [-1, 1]]
                 -> [DiscreteActionWrapper]
"""
from __future__ import annotations

import datetime as dt
import itertools
from typing import Any, List, Optional, Sequence

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

DEFAULT_LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def _flatten_action(action: Any) -> np.ndarray:
    """CityLearn takes a list with one action list per agent; flatten to one vector."""
    if isinstance(action, (list, tuple)) and len(action) > 0 and isinstance(action[0], (list, tuple, np.ndarray)):
        return np.concatenate([np.asarray(a, dtype=float).ravel() for a in action])
    return np.asarray(action, dtype=float).ravel()


class RewardBridgeWrapper(gym.Wrapper):
    """Gives the executed action to the reward function and exposes reward components in `info`.

    Must wrap the raw CityLearnEnv directly so it sees actions in the physical action space.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.last_action: Optional[np.ndarray] = None

    @property
    def reward_function(self):
        return self.env.unwrapped.reward_function

    def reset(self, **kwargs):
        rf = self.reward_function
        if hasattr(rf, "reset"):
            rf.reset()
        self.last_action = None
        return self.env.reset(**kwargs)

    def step(self, action):
        flat = _flatten_action(action)
        rf = self.reward_function
        if hasattr(rf, "set_action"):
            rf.set_action(flat)
        self.last_action = flat
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info or {})
        comps = getattr(rf, "last_components", None)
        if comps is not None:
            info["reward_components"] = comps.as_dict()
        return obs, reward, terminated, truncated, info


class StepLoggerWrapper(gym.Wrapper):
    """Records one row per control step: time, carbon, consumption, reward components, actions, SoC, temperatures.

    Wraps a RewardBridgeWrapper (needs the reward function's last raw observations and components).
    """

    def __init__(self, env: gym.Env, start_date: Optional[str] = None):
        super().__init__(env)
        self.start = pd.Timestamp(start_date) if start_date else None
        self.rows: List[dict] = []
        self.action_names = [n for names in self.env.unwrapped.action_names for n in names]
        self.building_names = [b.name for b in self.env.unwrapped.buildings]
        # action names repeat per building: make them unique as <building>/<action>
        self._qualified_action_names = self._qualify_action_names()

    def _qualify_action_names(self) -> List[str]:
        names = []
        for b in self.env.unwrapped.buildings:
            for a in b.active_actions:
                names.append(f"{b.name}/{a}")
        if len(names) != len(self.action_names):  # fall back to positional names
            names = [f"a{i}_{n}" for i, n in enumerate(self.action_names)]
        return names

    def reset(self, **kwargs):
        self.rows = []
        return self.env.reset(**kwargs)

    def _absolute_time_step(self) -> int:
        u = self.env.unwrapped
        return int(u.episode_tracker.episode_start_time_step) + int(u.time_step)

    def step(self, action):
        t_abs = self._absolute_time_step()
        obs, reward, terminated, truncated, info = self.env.step(action)
        rf = self.env.unwrapped.reward_function
        raw = getattr(rf, "last_observations", None) or []
        comps = info.get("reward_components", {})
        row = {"time_step": t_abs}
        if self.start is not None:
            row["timestamp"] = self.start + dt.timedelta(hours=t_abs)
        if raw:
            row["month"] = raw[0].get("month")
            row["hour"] = raw[0].get("hour")
            row["day_type"] = raw[0].get("day_type")
            row["carbon_intensity"] = raw[0].get("carbon_intensity")
            row["outdoor_temperature"] = raw[0].get("outdoor_dry_bulb_temperature")
        net_total = 0.0
        for name, o in zip(self.building_names, raw):
            n = float(o.get("net_electricity_consumption", np.nan))
            net_total += n
            row[f"{name}/net_consumption"] = n
            row[f"{name}/indoor_temperature"] = o.get("indoor_dry_bulb_temperature")
            row[f"{name}/set_point"] = o.get("indoor_dry_bulb_temperature_cooling_set_point")
            row[f"{name}/occupant_count"] = o.get("occupant_count")
            row[f"{name}/electrical_storage_soc"] = o.get("electrical_storage_soc")
            row[f"{name}/dhw_storage_soc"] = o.get("dhw_storage_soc")
        row["district_net_consumption"] = net_total
        row["district_grid_import"] = sum(max(float(o.get("net_electricity_consumption", 0.0)), 0.0) for o in raw)
        row.update({k: v for k, v in comps.items()})
        last_action = getattr(self.env, "last_action", None)
        if last_action is not None:
            for name, value in zip(self._qualified_action_names, last_action):
                row[f"action/{name}"] = float(value)
        self.rows.append(row)
        return obs, reward, terminated, truncated, info

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class DiscreteActionWrapper(gym.ActionWrapper):
    """Maps a Discrete index to a continuous action vector: every device gets one of `levels`.

    The wrapped env must have a Box action space (normally already rescaled to [-1, 1]). The combinations are
    the cartesian product of `levels` over the action dimensions (itertools.product).
    """

    def __init__(self, env: gym.Env, levels: Sequence[float] = DEFAULT_LEVELS, max_actions: int = 125):
        super().__init__(env)
        box = env.action_space
        assert isinstance(box, spaces.Box), "DiscreteActionWrapper needs a Box action space"
        n_dims = int(np.prod(box.shape))
        self.levels = tuple(float(x) for x in levels)
        n_actions = len(self.levels) ** n_dims
        assert n_actions <= max_actions, (
            f"{len(self.levels)} levels over {n_dims} devices = {n_actions} actions > {max_actions}; "
            "control fewer devices (e.g. one building) or use fewer levels.")
        self.table = np.array(list(itertools.product(self.levels, repeat=n_dims)), dtype=np.float32)
        self.table = np.clip(self.table, box.low, box.high)
        self.action_space = spaces.Discrete(len(self.table))

    def action(self, action) -> np.ndarray:
        return self.table[int(np.asarray(action).reshape(-1)[0])]


class SingleBuildingWrapper(gym.ActionWrapper):
    """Restricts control to one building of a multi-building env; the others follow the no-control policy.

    Wraps the flat (StableBaselines3Wrapper) env in the *physical* action space. The project's single-building
    experiments use a single-building schema instead (``dataset.buildings: [Building_X]``, which CityLearn 3.9.3
    supports directly and is ~6x faster); this wrapper is the alternative when the other buildings must remain
    in the district (``single_building.mode: wrapper``).
    """

    def __init__(self, env: gym.Env, building: str | int):
        super().__init__(env)
        u = env.unwrapped
        names = [b.name for b in u.buildings]
        self.building_index = names.index(building) if isinstance(building, str) else int(building)
        sizes = [len(b.active_actions) for b in u.buildings]
        start = sum(sizes[: self.building_index])
        self.slice = slice(start, start + sizes[self.building_index])
        box = env.action_space
        self.action_space = spaces.Box(low=box.low[self.slice], high=box.high[self.slice], dtype=np.float32)

    def action(self, action) -> np.ndarray:
        from agents.baselines import no_control_action  # local import avoids a package cycle

        full = np.asarray(no_control_action(self.env.unwrapped), dtype=np.float32)
        full[self.slice] = np.asarray(action, dtype=np.float32).ravel()
        return full


class ResidualHVACWrapper(gym.ActionWrapper):
    """HVAC actions become offsets from the business-as-usual thermostat (residual control).

    The physical HVAC action is ``clip(u_bau * (1 + a), low, high)`` with ``a`` in [-1, 1], where ``u_bau`` is
    CityLearn's dataset-demand action for the current step (what the no-control baseline sends): the agent can
    switch cooling off (a = -1), keep the thermostat (a = 0) or up to double it (a = 1, e.g. pre-cooling).
    Storage actions pass through (over a symmetric range, clipped to the physical bounds).
    With all actions 0 the agent reproduces no-control exactly, so a freshly initialised policy starts from a
    sensible thermostat instead of having to learn cooling from scratch. Wraps the flat physical action space
    (directly above ``StableBaselines3Wrapper``).

    Why multiplicative: an additive offset ``clip(u_bau + a, 0, 1)`` is clipped at 0 for most exploration
    noise (``u_bau`` is typically 0.1-0.3), so noise over-cools on average and PPO learns a negative mean offset
    that under-cools at deterministic evaluation (tuning run T7-T9 in PROGRESS.md). Scaling keeps the noise
    symmetric around the thermostat.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        from agents.baselines import HVAC_ACTIONS  # local import avoids a package cycle

        names = [n for b in env.unwrapped.buildings for n in b.active_actions]
        self.hvac_index = np.array([i for i, n in enumerate(names) if n in HVAC_ACTIONS], dtype=int)
        box = env.action_space
        self.phys_low, self.phys_high = box.low.astype(np.float32), box.high.astype(np.float32)
        # storage: symmetric range clipped to the physical bounds, so action 0 is always "idle" (some DHW tanks
        # have asymmetric bounds, e.g. [-0.65, 1], where the midpoint would mean "charge a little")
        half = np.maximum(np.abs(self.phys_low), np.abs(self.phys_high))
        low, high = -half, half
        low[self.hvac_index], high[self.hvac_index] = -1.0, 1.0
        self.action_space = spaces.Box(low=low.astype(np.float32), high=high.astype(np.float32), dtype=np.float32)

    def action(self, action) -> np.ndarray:
        from agents.baselines import no_control_action

        a = np.asarray(action, dtype=np.float32).ravel().copy()
        base = no_control_action(self.env.unwrapped)
        h = self.hvac_index
        a[h] = base[h] * (1.0 + np.clip(a[h], -1.0, 1.0))
        return np.clip(a, self.phys_low, self.phys_high)
