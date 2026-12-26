"""Build CityLearn environments from config (central agent, flat interface, wrappers).

Key design points (see CLAUDE.md, "CityLearn API notes"):
* every split (train / validation / test) is a separate CityLearnEnv restricted to that split's time window
  via ``simulation_start_time_step`` / ``simulation_end_time_step``;
* CityLearn 3.9.3 derives observation min-max limits from the env's own simulation window, so we copy the limits
  of a reference env built on ``periods.normalization`` (the training window) into every env -> all splits share
  one normalisation and nothing is learned from test data;
* training episodes start at random points of the training window (``rolling_episode_split`` +
  ``random_episode_split``) and last ``env.episode_time_steps`` steps.
"""
from __future__ import annotations

import json
import logging
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import gymnasium as gym
from gymnasium.wrappers import RescaleAction

from utils.config import ROOT, get_by_dotted_key, results_root

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "validation", "test")


def quiet_citylearn() -> None:
    """CityLearn logs a lot at INFO/WARNING level on construction; keep the console readable."""
    for name in ("citylearn", "citylearn.data", "citylearn.citylearn", "citylearn.building"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module="citylearn")
    warnings.filterwarnings("ignore", message=".*precision lowered by casting to float32.*")
    warnings.filterwarnings("ignore", category=FutureWarning)


def resolve_schema(cfg: Mapping[str, Any]) -> str:
    """Dataset name or absolute schema path from config (`dataset.schema`, or `dataset.schema_override`)."""
    schema = get_by_dotted_key(cfg, "dataset.schema_override") or cfg["dataset"]["schema"]
    schema = str(schema)
    if schema.endswith(".json"):
        p = Path(schema)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Schema not found: {p}")
        return str(p)
    return schema


def alpha_key(cfg: Mapping[str, Any]) -> str:
    """Name of the alpha file: dataset key plus the building subset (alpha depends on both)."""
    key = cfg["dataset"].get("key", "dataset")
    buildings = cfg["dataset"].get("buildings")
    if buildings:
        key += "_" + "-".join(str(b) for b in buildings)
    return key


def alpha_path(cfg: Mapping[str, Any]) -> Path:
    return results_root(cfg) / "alpha" / f"{alpha_key(cfg)}.json"


def load_alpha(cfg: Mapping[str, Any]) -> float:
    """alpha from config (number) or from results/alpha/<key>.json when `reward.alpha: auto`."""
    value = cfg["reward"].get("alpha", "auto")
    if value != "auto":
        return float(value)
    path = alpha_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Compute alpha first: python -m agents.baselines --config <cfg> --compute-alpha")
    return float(json.loads(path.read_text())["alpha"])


def reward_kwargs(cfg: Mapping[str, Any], alpha: Optional[float] = None) -> dict:
    r = cfg["reward"]
    return {
        "alpha": load_alpha(cfg) if alpha is None else float(alpha),
        "lam": float(r.get("lam", 1.0)),
        "beta": float(r.get("beta", 2.0)),
        "mu": float(r.get("mu", 0.01)),
        "scale": float(r.get("scale", 1.0)),
    }


def build_citylearn_env(cfg: Mapping[str, Any], split: str = "train", seed: int = 0,
                        alpha: Optional[float] = None, window: Optional[Tuple[int, int]] = None,
                        training_episodes: Optional[bool] = None):
    """Raw CityLearnEnv for a split, with the CarbonComfortReward installed."""
    from citylearn.citylearn import CityLearnEnv
    from envs.rewards import CarbonComfortReward

    quiet_citylearn()
    if window is None:
        key = "validation" if split in ("val", "validation") else split
        window = tuple(cfg["periods"][key])
    start, end = int(window[0]), int(window[1])
    if training_episodes is None:
        training_episodes = split == "train"
    env_cfg = cfg.get("env", {})
    kwargs = dict(
        central_agent=bool(env_cfg.get("central_agent", True)),
        simulation_start_time_step=start,
        simulation_end_time_step=end,
        simulate_power_outage=bool(cfg["dataset"].get("simulate_power_outage", False)),
        random_seed=int(seed),
        reward_function=CarbonComfortReward,
        reward_function_kwargs=reward_kwargs(cfg, alpha),
        energy_provenance=bool(env_cfg.get("energy_provenance", False)),
    )
    if cfg["dataset"].get("buildings"):
        kwargs["buildings"] = list(cfg["dataset"]["buildings"])
    episode_steps = env_cfg.get("episode_time_steps")
    if training_episodes and episode_steps:
        kwargs.update(
            episode_time_steps=int(episode_steps),
            rolling_episode_split=bool(env_cfg.get("rolling_episode_split", True)),
            random_episode_split=bool(env_cfg.get("random_episode_split", True)),
        )
    else:  # one deterministic episode covering the whole window
        kwargs.update(episode_time_steps=end - start + 1, rolling_episode_split=False, random_episode_split=False)
    return CityLearnEnv(resolve_schema(cfg), **kwargs)


@lru_cache(maxsize=8)
def _reference_limits(schema: str, buildings: Tuple[str, ...], start: int, end: int, outage: bool):
    from citylearn.citylearn import CityLearnEnv

    quiet_citylearn()
    kwargs = dict(central_agent=True, simulation_start_time_step=start, simulation_end_time_step=end,
                  simulate_power_outage=outage, energy_provenance=False)
    if buildings:
        kwargs["buildings"] = list(buildings)
    ref = CityLearnEnv(schema, **kwargs)
    return {b.name: (b.non_periodic_normalized_observation_space_limits,
                     b.periodic_normalized_observation_space_limits) for b in ref.buildings}


def pin_normalization(env, cfg: Mapping[str, Any]) -> None:
    """Copy observation min-max limits from the normalisation window (training period) into `env`'s buildings.

    For perturbed datasets (`dataset.schema_override`) the limits still come from the *unperturbed* training data,
    exactly what a deployed agent would have.
    """
    window = cfg["periods"].get("normalization", cfg["periods"]["train"])
    schema = str(cfg["dataset"]["schema"])
    if schema.endswith(".json") and not Path(schema).is_absolute():
        schema = str(ROOT / schema)
    buildings = tuple(cfg["dataset"].get("buildings") or ())
    limits = _reference_limits(schema, buildings, int(window[0]), int(window[1]),
                               bool(cfg["dataset"].get("simulate_power_outage", False)))
    for b in env.unwrapped.buildings:
        non_periodic, periodic = limits[b.name]
        b.non_periodic_normalized_observation_space_limits = non_periodic
        b.periodic_normalized_observation_space_limits = periodic


def make_env(cfg: Mapping[str, Any], split: str = "train", seed: int = 0, *, normalize_obs: bool = True,
             rescale_actions: bool = True, discrete: bool = False, log_steps: bool = False,
             alpha: Optional[float] = None, window: Optional[Tuple[int, int]] = None,
             training_episodes: Optional[bool] = None) -> gym.Env:
    """Fully wrapped env.

    normalize_obs:   CityLearn NormalizedObservationWrapper (periodic sin/cos + min-max to [0, 1]).
    rescale_actions: expose actions in [-1, 1]^n (mapped linearly onto each device's physical bounds; e.g. the
                     cooling device's [0, 1] power fraction). Baselines act in physical units -> False.
    discrete:        DiscreteActionWrapper on top (levels from `discrete.levels`).
    log_steps:       StepLoggerWrapper (access it with `find_wrapper(env, StepLoggerWrapper)`).
    """
    from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
    from envs.wrappers import (DiscreteActionWrapper, ResidualHVACWrapper, RewardBridgeWrapper,
                               SingleBuildingWrapper, StepLoggerWrapper)

    citylearn_env = build_citylearn_env(cfg, split, seed, alpha=alpha, window=window,
                                        training_episodes=training_episodes)
    pin_normalization(citylearn_env, cfg)
    env: gym.Env = RewardBridgeWrapper(citylearn_env)
    if log_steps:
        env = StepLoggerWrapper(env, start_date=cfg["dataset"].get("start_date"))
    if normalize_obs:
        env = NormalizedObservationWrapper(env)
    env = StableBaselines3Wrapper(env)
    single = cfg.get("single_building") or {}
    hvac_mode = (cfg.get("env") or {}).get("hvac_action", "absolute")
    if hvac_mode == "residual" and rescale_actions:  # only for learning agents (baselines act physically)
        if single.get("mode") == "wrapper":
            raise ValueError("env.hvac_action=residual cannot be combined with single_building.mode=wrapper")
        env = ResidualHVACWrapper(env)
    elif hvac_mode not in ("absolute", "residual"):
        raise ValueError(f"env.hvac_action must be 'absolute' or 'residual', got {hvac_mode!r}")
    if single.get("mode") == "wrapper":
        env = SingleBuildingWrapper(env, single["building"])
    if rescale_actions:
        env = RescaleAction(env, min_action=-1.0, max_action=1.0)
    if discrete:
        d = cfg.get("discrete", {})
        env = DiscreteActionWrapper(env, levels=d.get("levels", (-1.0, -0.5, 0.0, 0.5, 1.0)),
                                    max_actions=int(d.get("max_actions", 125)))
    return env


def find_wrapper(env: gym.Env, cls) -> Optional[gym.Env]:
    """Walk the wrapper chain and return the first instance of `cls` (or None)."""
    e = env
    while e is not None:
        if isinstance(e, cls):
            return e
        e = getattr(e, "env", None)
    return None
