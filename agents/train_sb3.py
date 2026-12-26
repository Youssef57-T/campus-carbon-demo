"""One entry point for DQN / PPO / SAC (Stable-Baselines3) driven by config.

Per seed it writes results/<experiment>/<seed>/:
    config.yaml, run_info.json      exact config and algorithm
    model.zip, best_model.zip       final model and best-on-validation model
    monitor.csv                     training episode rewards
    learning_curve.csv              periodic deterministic validation episodes (reward, carbon, discomfort)
    tb/                             TensorBoard: SB3 losses, reward components, validation KPIs
    eval_test/                      test-period evaluation (kpis.csv, steps.csv, summary.json)

CLI
    python -m agents.train_sb3 --config configs/ppo.yaml --mode smoke --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

ALGOS = ("PPO", "SAC", "DQN")


# ---------------------------------------------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------------------------------------------
class RewardComponentsCallback(BaseCallback):
    """Logs running means of the reward components (carbon, comfort, smoothness) to TensorBoard."""

    def __init__(self, record_every: int = 1000):
        super().__init__()
        self.record_every = int(record_every)
        self.sums: dict = defaultdict(float)
        self.count = 0
        self.next_record = self.record_every

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            comps = info.get("reward_components")
            if comps:
                for k, v in comps.items():
                    self.sums[k] += float(v)
                self.count += 1
        if self.count and self.num_timesteps >= self.next_record:
            self.next_record = self.num_timesteps + self.record_every
            for k, v in self.sums.items():
                self.logger.record(f"components/{k}", v / self.count)
            self.sums, self.count = defaultdict(float), 0
        return True


def run_validation_episode(model, env, deterministic: bool = True) -> dict:
    """One episode on the validation window -> reward and component totals (deterministic by default)."""
    obs, _ = env.reset()
    total, carbon, discomfort, n, done = 0.0, 0.0, 0.0, 0, False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(action)
        comps = info.get("reward_components", {})
        total += float(r)
        carbon += comps.get("carbon_kg", 0.0)
        discomfort += comps.get("discomfort_degc", 0.0)
        n += 1
        done = term or trunc
    return {"val_reward": total, "val_reward_per_step": total / max(n, 1), "val_carbon_kg": carbon,
            "val_discomfort_degc_h": discomfort}


class ValidationCallback(BaseCallback):
    """Every `eval_freq` steps: deterministic validation episode, TensorBoard logging, keep the best model."""

    def __init__(self, val_env, eval_freq: int, out_dir: Path):
        super().__init__()
        self.val_env, self.eval_freq, self.out_dir = val_env, int(eval_freq), Path(out_dir)
        self.rows: List[dict] = []
        self.best = -np.inf

    def _evaluate(self) -> None:
        row = {"timesteps": int(self.num_timesteps), **run_validation_episode(self.model, self.val_env)}
        # diagnostic only (model selection stays deterministic): gap between the sampled and the mean policy
        stoch = run_validation_episode(self.model, self.val_env, deterministic=False)
        row["val_reward_per_step_stochastic"] = stoch["val_reward_per_step"]
        self.rows.append(row)
        for k, v in row.items():
            if k != "timesteps":
                self.logger.record(f"val/{k}", v)
        if row["val_reward"] > self.best:
            self.best = row["val_reward"]
            self.model.save(self.out_dir / "best_model.zip")
        pd.DataFrame(self.rows).to_csv(self.out_dir / "learning_curve.csv", index=False)

    def _on_training_start(self) -> None:
        self.next_eval = self.eval_freq
        self._evaluate()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_freq
            self._evaluate()
        return True


# ---------------------------------------------------------------------------------------------------------------
# Model / env construction
# ---------------------------------------------------------------------------------------------------------------
def make_vec_env(cfg: dict, seed: int, out: Path, discrete: bool):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from envs.make_env import make_env

    n_envs = int(cfg["train"].get("n_envs", 1))

    def factory(i: int):
        def _init():
            env = make_env(cfg, "train", seed + 1000 * i, discrete=discrete)
            return Monitor(env, filename=str(out / "monitor.csv") if i == 0 else None,
                           info_keywords=())
        return _init

    fns = [factory(i) for i in range(n_envs)]
    if n_envs > 1 and cfg["train"].get("subproc", False):
        return SubprocVecEnv(fns)
    return DummyVecEnv(fns)


def build_policy_kwargs(cfg: dict) -> dict:
    pk = dict(cfg.get("policy_kwargs") or {})
    if "activation_fn" in pk and isinstance(pk["activation_fn"], str):
        import torch.nn as nn

        pk["activation_fn"] = getattr(nn, pk["activation_fn"])
    return pk


def build_model(cfg: dict, env, seed: int, out: Path):
    import stable_baselines3 as sb3

    algo = cfg["algo"].upper()
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {ALGOS}, got {algo}")
    hp = dict(cfg.get("hyperparams") or {})
    return getattr(sb3, algo)("MlpPolicy", env, gamma=float(cfg.get("gamma", 0.99)), seed=seed,
                              policy_kwargs=build_policy_kwargs(cfg), tensorboard_log=str(out / "tb"),
                              device="cpu", verbose=0, **hp)


def train(cfg: dict, seed: int, extra_callbacks: Optional[list] = None) -> Path:
    import torch

    from envs.make_env import make_env
    from utils.config import run_dir, save_config

    torch.set_num_threads(int(cfg["train"].get("torch_threads", 1)))
    algo = cfg["algo"].upper()
    discrete = algo == "DQN"
    out = run_dir(cfg, seed)
    save_config(cfg, out)
    (out / "run_info.json").write_text(json.dumps({"algo": algo, "seed": seed}, indent=2))

    env = make_vec_env(cfg, seed, out, discrete)
    val_env = make_env(cfg, "validation", seed, training_episodes=False, discrete=discrete)
    model = build_model(cfg, env, seed, out)
    val_cb = ValidationCallback(val_env, int(cfg["train"].get("eval_freq", 10_000)), out)
    callbacks = [RewardComponentsCallback(int(cfg["train"].get("record_every", 1000))), val_cb]
    callbacks += list(extra_callbacks or [])
    t0 = time.time()
    model.learn(total_timesteps=int(cfg["train"]["total_timesteps"]), callback=CallbackList(callbacks),
                tb_log_name=algo.lower(), progress_bar=False)
    if not val_cb.rows or val_cb.rows[-1]["timesteps"] != int(model.num_timesteps):
        val_cb._evaluate()  # final point of the learning curve
    model.save(out / "model.zip")
    (out / "train_summary.json").write_text(json.dumps(
        {"algo": algo, "timesteps": int(model.num_timesteps), "minutes": (time.time() - t0) / 60,
         "best_val_reward": val_cb.best, "n_envs": int(cfg["train"].get("n_envs", 1))}, indent=2))
    env.close()
    return out


def main(argv: Optional[List[str]] = None) -> None:
    from experiments.evaluate import evaluate_controller, load_run_controller
    from utils.config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--mode", default=None, choices=["smoke", "full"])
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    p.add_argument("--no-eval", action="store_true", help="skip the test-period evaluation after training")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.mode, args.set)
    for seed in (args.seeds if args.seeds is not None else cfg["seeds"]):
        out = train(cfg, seed)
        summary = json.loads((out / "train_summary.json").read_text())
        print(f"trained {cfg['algo']} seed {seed} in {summary['minutes']:.1f} min -> {out}")
        if not args.no_eval:
            s = evaluate_controller(cfg, load_run_controller(out, "best"), out,
                                    cfg["evaluation"].get("split", "test"), seed)
            print(f"  test carbon {s['carbon_kg']:.1f} kg, discomfort ratio {s['discomfort_ratio']:.3f}")


if __name__ == "__main__":
    main()
