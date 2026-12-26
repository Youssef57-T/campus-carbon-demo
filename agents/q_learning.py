"""Tabular Q-learning (written from scratch) on a coarse discretised state, single building, discrete actions.

State = hour block x carbon-intensity tercile x battery SoC bin x (indoor - set point) bin (all configurable).
Action = index into DiscreteActionWrapper's table (levels per device, e.g. 5^3 = 125 for 3 devices).
Update:  Q[s,a] <- Q[s,a] + alpha_Q * (r + gamma * max_a' Q[s',a'] * (1 - terminal) - Q[s,a])
Exploration: epsilon-greedy, epsilon decays linearly from eps_start to eps_end over the first `eps_decay_fraction`
of the training steps.

CLI
    python -m agents.q_learning --config configs/qlearning_single.yaml --mode smoke --seeds 0
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from agents.baselines import Controller


@dataclass
class StateDiscretizer:
    """Maps raw (unnormalised) observations of ONE building to a discrete state index."""

    observation_names: List[str]
    hour_blocks: int = 6
    ci_edges: Sequence[float] = (0.41, 0.46)          # tercile edges, set from training data
    soc_edges: Sequence[float] = (1 / 3, 2 / 3)
    temp_edges: Sequence[float] = (-0.5, 1.0, 2.0)     # indoor - set point [degC]
    index: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.index = {n: i for i, n in enumerate(self.observation_names)}
        for key in ("hour", "carbon_intensity", "electrical_storage_soc"):
            if key not in self.index:
                raise KeyError(f"Q-learning state needs observation {key!r}")
        self.use_temp = (len(self.temp_edges) > 0 and "indoor_dry_bulb_temperature" in self.index
                         and "indoor_dry_bulb_temperature_cooling_set_point" in self.index)
        self.sizes = [self.hour_blocks, len(self.ci_edges) + 1, len(self.soc_edges) + 1]
        if self.use_temp:
            self.sizes.append(len(self.temp_edges) + 1)

    @property
    def n_states(self) -> int:
        return int(np.prod(self.sizes))

    def features(self, obs: Sequence[float]) -> List[int]:
        o = np.asarray(obs, dtype=float)
        hour = int(round(o[self.index["hour"]]))                 # CityLearn hour is 1..24
        f = [min(((hour - 1) % 24) * self.hour_blocks // 24, self.hour_blocks - 1),
             int(np.digitize(o[self.index["carbon_intensity"]], self.ci_edges)),
             int(np.digitize(o[self.index["electrical_storage_soc"]], self.soc_edges))]
        if self.use_temp:
            dev = o[self.index["indoor_dry_bulb_temperature"]] - o[self.index["indoor_dry_bulb_temperature_cooling_set_point"]]
            f.append(int(np.digitize(dev, self.temp_edges)))
        return f

    def __call__(self, obs: Sequence[float]) -> int:
        return int(np.ravel_multi_index(self.features(obs), self.sizes))

    def to_dict(self) -> dict:
        return {"observation_names": self.observation_names, "hour_blocks": self.hour_blocks,
                "ci_edges": list(self.ci_edges), "soc_edges": list(self.soc_edges), "temp_edges": list(self.temp_edges)}


class QLearningAgent:
    """Epsilon-greedy tabular Q-learning."""

    def __init__(self, n_states: int, n_actions: int, lr: float = 0.1, gamma: float = 0.99,
                 default_action: int = 0, seed: int = 0):
        self.q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.visits = np.zeros((n_states, n_actions), dtype=np.int64)
        self.lr, self.gamma = float(lr), float(gamma)
        self.default_action = int(default_action)
        self.rng = np.random.default_rng(seed)

    def greedy(self, s: int) -> int:
        row = self.q[s]
        if self.visits[s].sum() == 0:      # unseen state -> neutral default action, not index 0 (= all devices -1)
            return self.default_action
        best = np.flatnonzero(row == row.max())
        return int(best[0]) if len(best) == 1 else int(self.rng.choice(best))

    def act(self, s: int, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.q.shape[1]))
        return self.greedy(s)

    def update(self, s: int, a: int, r: float, s_next: int, terminal: bool) -> float:
        target = r if terminal else r + self.gamma * self.q[s_next].max()
        td = target - self.q[s, a]
        self.q[s, a] += self.lr * td
        self.visits[s, a] += 1
        return float(td)


def linear_epsilon(step: int, total: int, start: float, end: float, fraction: float) -> float:
    horizon = max(int(total * fraction), 1)
    return end if step >= horizon else start + (end - start) * step / horizon


class QTableController(Controller):
    """Greedy policy from a saved Q-table (acts on raw observations with discrete actions)."""

    physical_actions = False
    tabular = True
    name = "qlearning"

    def __init__(self, q: np.ndarray, visits: np.ndarray, discretizer: StateDiscretizer, default_action: int):
        self.agent = QLearningAgent(q.shape[0], q.shape[1], default_action=default_action)
        self.agent.q, self.agent.visits = q, visits
        self.disc = discretizer

    @classmethod
    def load(cls, path: str | Path) -> "QTableController":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        return cls(data["q"], data["visits"], StateDiscretizer(**meta["discretizer"]), meta["default_action"])

    def act(self, observation, env) -> int:
        return self.agent.greedy(self.disc(observation))


def neutral_action_index(table: np.ndarray) -> int:
    """Action whose levels are all closest to 0 (storage idle, cooling at mid power)."""
    return int(np.argmin(np.abs(table).sum(axis=1)))


def training_ci_edges(cfg: Mapping, n_bins: int = 3) -> List[float]:
    """Quantile edges of carbon intensity over the training window (terciles by default)."""
    from envs.make_env import build_citylearn_env

    env = build_citylearn_env(cfg, "train", alpha=1.0, training_episodes=False)
    ci = np.asarray(env.unwrapped.buildings[0].carbon_intensity.carbon_intensity, dtype=float)
    return [float(np.quantile(ci, q)) for q in np.linspace(0, 1, n_bins + 1)[1:-1]]


def evaluate_greedy(env, agent: QLearningAgent, disc: StateDiscretizer) -> dict:
    """Deterministic episode -> total reward and component sums."""
    obs, _ = env.reset()
    total, carbon, discomfort, n, done = 0.0, 0.0, 0.0, 0, False
    while not done:
        obs, r, term, trunc, info = env.step(agent.greedy(disc(obs)))
        comps = info.get("reward_components", {})
        total += r
        carbon += comps.get("carbon_kg", 0.0)
        discomfort += comps.get("discomfort_degc", 0.0)
        n += 1
        done = term or trunc
    return {"val_reward": total, "val_reward_per_step": total / max(n, 1), "val_carbon_kg": carbon,
            "val_discomfort_degc_h": discomfort}


def train(cfg: dict, seed: int) -> Path:
    from envs.make_env import make_env
    from envs.wrappers import DiscreteActionWrapper
    from envs.make_env import find_wrapper
    from utils.config import run_dir, save_config

    qc = cfg["qlearning"]
    out = run_dir(cfg, seed)
    save_config(cfg, out)
    (out / "run_info.json").write_text(json.dumps({"algo": "qlearning", "seed": seed}, indent=2))
    flags = dict(normalize_obs=False, rescale_actions=True, discrete=True)
    env = make_env(cfg, "train", seed, **flags)
    val_env = make_env(cfg, "validation", seed, training_episodes=False, **flags)
    names = list(env.unwrapped.observation_names[0])
    disc = StateDiscretizer(names, hour_blocks=int(qc.get("hour_blocks", 6)),
                            ci_edges=qc.get("ci_edges") or training_ci_edges(cfg, int(qc.get("ci_bins", 3))),
                            soc_edges=qc.get("soc_edges", [1 / 3, 2 / 3]),
                            temp_edges=qc.get("temp_edges", [-0.5, 1.0, 2.0]))
    table = find_wrapper(env, DiscreteActionWrapper).table
    agent = QLearningAgent(disc.n_states, env.action_space.n, lr=float(qc.get("lr", 0.1)),
                           gamma=float(cfg.get("gamma", 0.99)), default_action=neutral_action_index(table), seed=seed)

    total_steps = int(cfg["train"]["total_timesteps"])
    eval_freq = int(cfg["train"].get("eval_freq", 10_000))
    writer = _tb_writer(out)
    curve: List[dict] = [{"timesteps": 0, **evaluate_greedy(val_env, agent, disc)}]
    step, episode, best = 0, 0, -np.inf
    t0 = time.time()
    env.reset(seed=seed)
    while step < total_steps:
        obs, _ = env.reset()
        s, done, ep_reward = disc(obs), False, 0.0
        while not done and step < total_steps:
            eps = linear_epsilon(step, total_steps, float(qc.get("eps_start", 1.0)), float(qc.get("eps_end", 0.05)),
                                 float(qc.get("eps_decay_fraction", 0.25)))
            a = agent.act(s, eps)
            obs, r, term, trunc, info = env.step(a)
            s2 = disc(obs)
            agent.update(s, a, float(r), s2, bool(term))
            s, ep_reward, step = s2, ep_reward + float(r), step + 1
            done = term or trunc
            if step % eval_freq == 0:
                row = {"timesteps": step, **evaluate_greedy(val_env, agent, disc)}
                curve.append(row)
                if writer:
                    for k, v in row.items():
                        if k != "timesteps":
                            writer.add_scalar(f"val/{k}", v, step)
                    writer.add_scalar("train/epsilon", eps, step)
                if row["val_reward"] > best:
                    best = row["val_reward"]
                    _save_q(out / "q_table_best.npz", agent, disc)
        episode += 1
        if writer:
            writer.add_scalar("train/episode_reward", ep_reward, step)
    _save_q(out / "q_table.npz", agent, disc)
    pd.DataFrame(curve).to_csv(out / "learning_curve.csv", index=False)
    coverage = float((agent.visits.sum(axis=1) > 0).mean())
    (out / "train_summary.json").write_text(json.dumps(
        {"timesteps": step, "episodes": episode, "minutes": (time.time() - t0) / 60, "n_states": disc.n_states,
         "n_actions": int(env.action_space.n), "state_coverage": coverage, "best_val_reward": best}, indent=2))
    if writer:
        writer.close()
    return out


def _save_q(path: Path, agent: QLearningAgent, disc: StateDiscretizer) -> None:
    meta = json.dumps({"discretizer": disc.to_dict(), "default_action": agent.default_action})
    np.savez_compressed(path, q=agent.q, visits=agent.visits, meta=np.array(meta))


def _tb_writer(out: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=str(out / "tb"))
    except Exception:  # tensorboard optional
        return None


def main(argv: Optional[List[str]] = None) -> None:
    from utils.config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--mode", default=None, choices=["smoke", "full"])
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--no-eval", action="store_true", help="skip the test-period evaluation after training")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.mode, args.set)
    for seed in (args.seeds if args.seeds is not None else cfg["seeds"]):
        out = train(cfg, seed)
        print(f"trained Q-learning seed {seed} -> {out}")
        if not args.no_eval:
            from experiments.evaluate import evaluate_controller, load_run_controller

            ctrl = load_run_controller(out, "best")
            s = evaluate_controller(cfg, ctrl, out, cfg["evaluation"].get("split", "test"), seed)
            print(f"  test carbon {s['carbon_kg']:.1f} kg, discomfort ratio {s['discomfort_ratio']:.3f}")


if __name__ == "__main__":
    main()
