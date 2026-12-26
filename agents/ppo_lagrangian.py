"""PPO-Lagrangian (stretch goal): comfort as a constraint instead of a fixed penalty weight.

    maximise  E[ sum_t -(alpha C_t + mu |a_t - a_{t-1}|) ]   s.t.   J_D = E[ discomfort per step ] <= budget

The comfort weight lambda in CarbonComfortReward becomes a Lagrange multiplier, updated after every PPO rollout:

    lambda <- max(0, lambda + eta_lambda * (J_D - budget))

where J_D is the mean occupied discomfort per step [degC] measured over that rollout. `budget: auto` uses the
no-control discomfort per step on the training window (stored next to alpha), times `budget_factor`.

    python -m agents.ppo_lagrangian --config configs/ppo_lagrangian.yaml --mode smoke --seeds 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from agents import train_sb3


def resolve_budget(cfg: dict) -> float:
    lag = cfg["lagrangian"]
    if lag.get("budget", "auto") != "auto":
        return float(lag["budget"])
    from envs.make_env import alpha_path

    stats = json.loads(alpha_path(cfg).read_text())
    return float(stats["mean_discomfort_degc_per_step"]) * float(lag.get("budget_factor", 1.0))


class LagrangeMultiplierCallback(BaseCallback):
    """Dual ascent on lambda after each rollout; writes lambda to every training env's reward function."""

    def __init__(self, budget: float, lam_init: float, eta: float, lam_max: float, out_dir: Path):
        super().__init__()
        self.budget, self.lam, self.eta, self.lam_max = float(budget), float(lam_init), float(eta), float(lam_max)
        self.out_dir = Path(out_dir)
        self.rollout_discomfort, self.rollout_steps = 0.0, 0
        self.history: List[dict] = []

    def _set_lambda(self) -> None:
        for env in self.training_env.envs:  # DummyVecEnv
            env.unwrapped.reward_function.lam = self.lam

    def _on_training_start(self) -> None:
        self._set_lambda()

    def _on_rollout_start(self) -> None:
        self.rollout_discomfort, self.rollout_steps = 0.0, 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            comps = info.get("reward_components")
            if comps:
                self.rollout_discomfort += comps["discomfort_degc"]
                self.rollout_steps += 1
        return True

    def _on_rollout_end(self) -> None:
        j_d = self.rollout_discomfort / max(self.rollout_steps, 1)
        self.lam = min(max(0.0, self.lam + self.eta * (j_d - self.budget)), self.lam_max)
        self._set_lambda()
        self.logger.record("lagrangian/lambda", self.lam)
        self.logger.record("lagrangian/J_D", j_d)
        self.logger.record("lagrangian/budget", self.budget)
        self.history.append({"timesteps": int(self.num_timesteps), "J_D": j_d, "lambda": self.lam})
        pd.DataFrame(self.history).to_csv(self.out_dir / "lambda_history.csv", index=False)


def main(argv: Optional[List[str]] = None) -> None:
    from experiments.evaluate import evaluate_controller, load_run_controller
    from utils.config import load_config, run_dir

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/ppo_lagrangian.yaml")
    p.add_argument("--mode", default=None, choices=["smoke", "full"])
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--no-eval", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.mode, args.set)
    if cfg["algo"].upper() != "PPO" or int(cfg["train"].get("n_envs", 1)) != 1 or cfg["train"].get("subproc"):
        raise ValueError("PPO-Lagrangian expects PPO with one DummyVecEnv")
    lag = cfg["lagrangian"]
    budget = resolve_budget(cfg)
    for seed in (args.seeds if args.seeds is not None else cfg["seeds"]):
        out = run_dir(cfg, seed)
        cb = LagrangeMultiplierCallback(budget, float(lag.get("lambda_init", cfg["reward"]["lam"])),
                                        float(lag.get("eta", 0.05)), float(lag.get("lambda_max", 100.0)), out)
        out = train_sb3.train(cfg, seed, extra_callbacks=[cb])
        info = json.loads((out / "train_summary.json").read_text())
        info.update({"budget_degc_per_step": budget, "final_lambda": cb.lam})
        (out / "train_summary.json").write_text(json.dumps(info, indent=2))
        # validation-based "best" model selection uses a fixed lambda -> always evaluate the final policy
        (out / "run_info.json").write_text(json.dumps({"algo": "PPO", "seed": seed, "prefer_model": "final",
                                                       "variant": "lagrangian"}, indent=2))
        print(f"trained PPO-Lagrangian seed {seed}: budget {budget:.3f} degC/step, final lambda {cb.lam:.3f}")
        if not args.no_eval:
            # evaluation reward uses the final multiplier; KPIs (carbon, discomfort) do not depend on lambda
            cfg_eval = dict(cfg, reward=dict(cfg["reward"], lam=cb.lam))
            s = evaluate_controller(cfg_eval, load_run_controller(out, "final"), out,
                                    cfg["evaluation"].get("split", "test"), seed)
            print(f"  test carbon {s['carbon_kg']:.1f} kg, discomfort ratio {s['discomfort_ratio']:.3f}")


if __name__ == "__main__":
    main()
