"""CarbonComfortReward: carbon emissions + occupied thermal discomfort + action smoothness.

    r_t = scale * ( -alpha * C_t  -  lam * sum_b 1[occupied_b,t] * d_b,t  -  mu * ||a_t - a_{t-1}||_1 )

    C_t   = carbon_intensity_t * sum_b max(net_electricity_consumption_b,t, 0)          [kg CO2]
    d_b,t = max(0, T_in - (T_set + beta)) + max(0, (T_set - beta) - T_in)               [degC]

CityLearn (3.9.3) calls ``calculate(observations)`` once per step with one *unnormalised* observation dict per
building (``include_all=True``). Actions are not part of those dicts, so the env wrapper
:class:`envs.wrappers.RewardBridgeWrapper` hands the executed action to the reward via :meth:`set_action` before
each step. The three components of the last step are exposed in :attr:`CarbonComfortReward.last_components`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Any, List, Mapping, Optional, Sequence

import numpy as np
from citylearn.reward_function import RewardFunction

LOGGER = logging.getLogger(__name__)

COMFORT_KEYS = ("indoor_dry_bulb_temperature", "indoor_dry_bulb_temperature_cooling_set_point", "occupant_count")


@dataclass
class RewardComponents:
    """Per-step reward breakdown (all components are reported as positive costs, the reward is negative)."""

    carbon_kg: float          # C_t [kg CO2]
    carbon_term: float        # alpha * C_t
    discomfort_degc: float    # sum_b 1[occ] d_b,t [degC]
    comfort_term: float       # lam * discomfort
    action_change: float      # ||a_t - a_{t-1}||_1
    smoothness_term: float    # mu * action_change
    reward: float

    def as_dict(self) -> dict:
        return asdict(self)


def band_violation(t_in: float, t_set: float, beta: float) -> float:
    """Degrees outside [t_set - beta, t_set + beta] (0 inside the band)."""
    return max(0.0, t_in - (t_set + beta)) + max(0.0, (t_set - beta) - t_in)


def compute_reward_components(
    carbon_intensity: float,
    net_consumptions: Sequence[float],
    indoor_temperatures: Optional[Sequence[float]],
    set_points: Optional[Sequence[float]],
    occupied: Optional[Sequence[bool]],
    action: Optional[Sequence[float]],
    previous_action: Optional[Sequence[float]],
    alpha: float,
    lam: float,
    beta: float,
    mu: float,
    scale: float = 1.0,
) -> RewardComponents:
    """Pure reward computation (no CityLearn objects) so it can be unit-tested by hand.

    `indoor_temperatures`, `set_points` or `occupied` may be None, which disables the comfort term.
    `previous_action` None (first step of an episode) disables the smoothness term.
    """
    carbon_kg = float(carbon_intensity) * float(sum(max(float(n), 0.0) for n in net_consumptions))

    discomfort = 0.0
    if indoor_temperatures is not None and set_points is not None and occupied is not None:
        for t_in, t_set, occ in zip(indoor_temperatures, set_points, occupied):
            if occ:
                discomfort += band_violation(float(t_in), float(t_set), beta)

    change = 0.0
    if action is not None and previous_action is not None:
        change = float(np.abs(np.asarray(action, dtype=float) - np.asarray(previous_action, dtype=float)).sum())

    carbon_term = alpha * carbon_kg
    comfort_term = lam * discomfort
    smoothness_term = mu * change
    reward = -scale * (carbon_term + comfort_term + smoothness_term)
    return RewardComponents(carbon_kg, carbon_term, discomfort, comfort_term, change, smoothness_term, reward)


class CarbonComfortReward(RewardFunction):
    """Custom CityLearn reward implementing the project's carbon + comfort + smoothness objective.

    Parameters
    ----------
    env_metadata: CityLearn environment metadata (set by the environment; None at construction).
    alpha: carbon weight, 1 / mean(C_t) of no-control on the training period.
    lam: comfort weight (lambda).
    beta: comfort band half-width [degC].
    mu: action-smoothness weight.
    scale: global multiplier on the reward (tuning knob; 1.0 = definition above).
    """

    def __init__(self, env_metadata: Mapping[str, Any] = None, alpha: float = 1.0, lam: float = 1.0,
                 beta: float = 2.0, mu: float = 0.01, scale: float = 1.0, **kwargs: Any):
        super().__init__(env_metadata, **kwargs)
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.beta = float(beta)
        self.mu = float(mu)
        self.scale = float(scale)
        self._action: Optional[np.ndarray] = None
        self._previous_action: Optional[np.ndarray] = None
        self._comfort_warning_logged = False
        self.last_components: Optional[RewardComponents] = None
        self.last_observations: Optional[List[Mapping[str, Any]]] = None

    # --- action hook -------------------------------------------------------------------------------------------
    def set_action(self, action: Sequence[float]) -> None:
        """Record the action about to be executed (called by RewardBridgeWrapper before env.step)."""
        self._previous_action = self._action
        self._action = np.asarray(action, dtype=float).ravel()

    def reset(self) -> None:
        self._action = None
        self._previous_action = None
        self.last_components = None
        self.last_observations = None

    def get_required_observation_names(self):  # all observations, unrestricted
        return None

    # --- CityLearn interface -----------------------------------------------------------------------------------
    def _comfort_inputs(self, observations: List[Mapping[str, Any]]):
        if not all(all(k in o and o[k] is not None for k in COMFORT_KEYS) for o in observations):
            if not self._comfort_warning_logged:
                LOGGER.warning(
                    "CarbonComfortReward: dataset lacks one of %s; the comfort term is set to 0.", COMFORT_KEYS)
                self._comfort_warning_logged = True
            return None, None, None
        temps = [o["indoor_dry_bulb_temperature"] for o in observations]
        set_points = [o["indoor_dry_bulb_temperature_cooling_set_point"] for o in observations]
        occupied = [float(o["occupant_count"]) > 0 for o in observations]
        return temps, set_points, occupied

    def calculate(self, observations: List[Mapping[str, Any]]) -> List[float]:
        self.last_observations = observations
        carbon_intensity = float(observations[0].get("carbon_intensity", 0.0) or 0.0)
        temps, set_points, occupied = self._comfort_inputs(observations)
        components = compute_reward_components(
            carbon_intensity=carbon_intensity,
            net_consumptions=[o["net_electricity_consumption"] for o in observations],
            indoor_temperatures=temps, set_points=set_points, occupied=occupied,
            action=self._action, previous_action=self._previous_action,
            alpha=self.alpha, lam=self.lam, beta=self.beta, mu=self.mu, scale=self.scale,
        )
        self.last_components = components
        if self.central_agent:
            return [components.reward]
        # Decentralised fallback (not used in this project): equal share of the district reward per building.
        n = max(len(observations), 1)
        return [components.reward / n] * n
