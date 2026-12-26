"""Evaluate a baseline or a trained model on a time window (default: the test period) for N seeds.

Writes, per seed, to results/<experiment>/<seed>/eval_<tag>/:
    kpis.csv      full CityLearn evaluate_v2() table
    steps.csv     per-step log (timestamp, carbon intensity, net consumption, C_t, reward components,
                  actions, SoC, indoor temperatures)
    summary.json  headline KPIs (+ ratios to the no-control reference)
and prints a comparison table relative to no-control.

Examples
    python -m experiments.evaluate --config configs/base.yaml --baseline no_control rule_based
    python -m experiments.evaluate --run-dir results/ppo            # every seed sub-folder of a training run
    python -m experiments.evaluate --run-dir results/ppo --split validation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from agents.baselines import Controller, make_baseline
from utils.config import load_config, load_saved_config, parse_overrides, results_root, set_by_dotted_key
from utils.kpis import RELATIVE_METRICS, headline_kpis, mean_std, relative_to


# ---------------------------------------------------------------------------------------------------------------
# Controllers wrapping trained models
# ---------------------------------------------------------------------------------------------------------------
class SB3Controller(Controller):
    """Deterministic Stable-Baselines3 policy acting on normalised observations and [-1, 1] actions."""

    physical_actions = False

    def __init__(self, model_path: str | Path, algo: str):
        import stable_baselines3 as sb3

        self.algo = algo.upper()
        self.discrete = self.algo == "DQN"
        self.model = getattr(sb3, self.algo).load(str(model_path), device="cpu")
        self.name = self.algo.lower()

    def act(self, observation, env) -> np.ndarray:
        action, _ = self.model.predict(observation, deterministic=True)
        return action


def env_flags(controller: Controller) -> dict:
    if getattr(controller, "physical_actions", True):
        return dict(normalize_obs=False, rescale_actions=False, discrete=False)
    if getattr(controller, "tabular", False):
        return dict(normalize_obs=False, rescale_actions=True, discrete=True)
    return dict(normalize_obs=True, rescale_actions=True, discrete=getattr(controller, "discrete", False))


def load_run_controller(run_dir: Path, prefer: str = "best") -> Controller:
    """Rebuild the controller saved in a training run folder (run_info.json says which algorithm)."""
    info = json.loads((run_dir / "run_info.json").read_text())
    algo = info["algo"].lower()
    prefer = info.get("prefer_model", prefer)
    if algo == "qlearning":
        from agents.q_learning import QTableController

        best = run_dir / "q_table_best.npz"
        return QTableController.load(best if prefer == "best" and best.exists() else run_dir / "q_table.npz")
    model = run_dir / ("best_model.zip" if prefer == "best" and (run_dir / "best_model.zip").exists() else "model.zip")
    return SB3Controller(model, algo)


# ---------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------
def run_episode(cfg: dict, controller: Controller, split: str, seed: int,
                window: Optional[tuple] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One deterministic episode over the split window; returns (evaluate_v2 table, per-step log)."""
    from envs.make_env import find_wrapper, make_env
    from envs.wrappers import StepLoggerWrapper

    env = make_env(cfg, split, seed, log_steps=True, training_episodes=False, window=window, **env_flags(controller))
    obs, _ = env.reset(seed=seed)
    controller.reset(env)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(controller.act(obs, env))
        done = terminated or truncated
    steps = find_wrapper(env, StepLoggerWrapper).to_dataframe()
    kpis = env.unwrapped.evaluate_v2(comfort_band=float(cfg["evaluation"].get("comfort_band", 2.0)),
                                     include_business_as_usual=True)
    return kpis, steps


def evaluate_controller(cfg: dict, controller: Controller, out_dir: Path, split: str, seed: int,
                        tag: Optional[str] = None, window: Optional[tuple] = None) -> dict:
    kpis, steps = run_episode(cfg, controller, split, seed, window)
    target = out_dir / f"eval_{tag or split}"
    target.mkdir(parents=True, exist_ok=True)
    kpis.to_csv(target / "kpis.csv", index=False)
    steps.to_csv(target / "steps.csv", index=False)
    summary = headline_kpis(kpis, steps)
    summary.update({"controller": controller.name, "seed": seed, "split": split, "tag": tag or split,
                    "schema": str(cfg["dataset"].get("schema_override") or cfg["dataset"]["schema"])})
    (target / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def baseline_experiment_name(cfg: dict, baseline: str) -> str:
    return f"{cfg.get('baseline_prefix', '')}{baseline}"


def reference_summaries(cfg: dict, seeds: List[int], split: str, tag: Optional[str] = None,
                        window: Optional[tuple] = None) -> List[dict]:
    """No-control summaries for the same setting (evaluated on demand if missing)."""
    name = baseline_experiment_name(cfg, "no_control")
    out = []
    for seed in seeds:
        d = results_root(cfg) / name / str(seed)
        f = d / f"eval_{tag or split}" / "summary.json"
        if f.exists():
            out.append(json.loads(f.read_text()))
        else:
            out.append(evaluate_controller(cfg, make_baseline("no_control"), d, split, seed, tag, window))
    return out


def comparison_table(results: dict[str, List[dict]], reference: List[dict]) -> pd.DataFrame:
    """Rows = methods; columns = mean +- std of each metric's ratio to no-control (seed-matched)."""
    rows = []
    for method, summaries in results.items():
        row = {"method": method}
        for metric in RELATIVE_METRICS:
            ratios = [relative_to(s, r).get(metric) for s, r in zip(summaries, reference)]
            m, sd = mean_std(ratios)
            row[f"{metric}_rel"] = f"{m:.3f} +- {sd:.3f}"
        m, sd = mean_std([s.get("discomfort_ratio") for s in summaries])
        row["discomfort_ratio"] = f"{m:.3f} +- {sd:.3f}"
        m, sd = mean_std([s.get("carbon_kg") for s in summaries])
        row["carbon_kg"] = f"{m:.1f} +- {sd:.1f}"
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: Optional[List[str]] = None) -> dict[str, List[dict]]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="config (required for baselines; runs use their saved config)")
    p.add_argument("--mode", default=None, choices=["smoke", "full"])
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    p.add_argument("--baseline", nargs="*", default=[], help="baseline names: no_control rule_based")
    p.add_argument("--run-dir", nargs="*", default=[], help="training run folders results/<experiment>")
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--split", default=None, choices=["train", "validation", "test"])
    p.add_argument("--tag", default=None, help="output folder suffix eval_<tag> (default: split name)")
    p.add_argument("--schema-override", default=None, help="evaluate on another schema.json (perturbations)")
    p.add_argument("--model", default="best", choices=["best", "final"], help="best-on-validation or final model")
    args = p.parse_args(argv)

    results: dict[str, List[dict]] = {}
    ref_cfg: Optional[dict] = None
    seeds_used: List[int] = []

    def prepare(cfg: dict) -> dict:
        if args.schema_override:
            cfg["dataset"]["schema_override"] = args.schema_override
        return cfg

    if args.baseline:
        if not args.config:
            p.error("--config is required with --baseline")
        cfg = prepare(load_config(args.config, args.mode, args.set))
        split = args.split or cfg["evaluation"].get("split", "test")
        seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
        for name in args.baseline:
            exp = baseline_experiment_name(cfg, name)
            results[exp] = [evaluate_controller(cfg, make_baseline(name), results_root(cfg) / exp / str(s), split, s,
                                                args.tag) for s in seeds]
            print(f"evaluated {exp} on {split} for seeds {seeds}")
        ref_cfg, seeds_used = cfg, seeds

    for run in args.run_dir:
        run_root = Path(run)
        seed_dirs = sorted([d for d in run_root.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda d: int(d.name))
        if args.seeds is not None:
            seed_dirs = [d for d in seed_dirs if int(d.name) in args.seeds]
        summaries = []
        for d in seed_dirs:
            cfg = prepare(load_saved_config(d))
            for key, value in parse_overrides(args.set):
                set_by_dotted_key(cfg, key, value)
            split = args.split or cfg["evaluation"].get("split", "test")
            controller = load_run_controller(d, args.model)
            summaries.append(evaluate_controller(cfg, controller, d, split, int(d.name), args.tag))
            ref_cfg = cfg
        results[run_root.name] = summaries
        seeds_used = [int(d.name) for d in seed_dirs]
        print(f"evaluated {run_root.name} ({args.model} model) for seeds {seeds_used}")

    if ref_cfg is not None and results:
        split = args.split or ref_cfg["evaluation"].get("split", "test")
        reference = reference_summaries(ref_cfg, seeds_used, split, args.tag)
        table = comparison_table(results, reference)
        pd.set_option("display.width", 200)
        print(f"\nRelative to no-control ({split}{', ' + args.tag if args.tag else ''}); ratio < 1 = lower than no-control")
        print(table.to_string(index=False))
    return results


if __name__ == "__main__":
    main()
