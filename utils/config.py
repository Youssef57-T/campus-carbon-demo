"""Config loading: YAML files with `base:` inheritance and `modes:` (smoke / full) overrides."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Recursively merge `override` into a copy of `base` (dicts merge, everything else replaces)."""
    out = copy.deepcopy(dict(base))
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf8") as f:
        return yaml.safe_load(f) or {}


def _resolve_inheritance(path: Path) -> dict:
    raw = _read_yaml(path)
    base_name = raw.pop("base", None)
    if base_name is None:
        return raw
    base_path = (path.parent / base_name).resolve()
    return deep_merge(_resolve_inheritance(base_path), raw)


def set_by_dotted_key(cfg: dict, dotted: str, value: Any) -> None:
    """Set cfg['a']['b']['c'] = value for dotted key 'a.b.c' (creates missing dicts)."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def get_by_dotted_key(cfg: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in dotted.split("."):
        if not isinstance(node, Mapping) or k not in node:
            return default
        node = node[k]
    return node


def parse_overrides(overrides: Optional[Iterable[str]]) -> list[tuple[str, Any]]:
    """Parse ['a.b=1', 'c=[1,2]'] into typed (key, value) pairs using YAML scalars."""
    pairs = []
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, value = item.split("=", 1)
        pairs.append((key.strip(), yaml.safe_load(value)))
    return pairs


def load_config(path: str | Path, mode: Optional[str] = None, overrides: Optional[Iterable[str]] = None) -> dict:
    """Load a config, apply `modes[mode]` and CLI overrides, and annotate it.

    The resulting experiment name gets a `_smoke` suffix in smoke mode so smoke and full results never mix.
    """
    path = Path(path)
    if not path.is_absolute():
        path = (ROOT / path) if (ROOT / path).exists() else path.resolve()
    cfg = _resolve_inheritance(path)
    modes = cfg.pop("modes", {}) or {}
    mode = mode or cfg.get("default_mode", "full")
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be 'smoke' or 'full', got {mode!r}")
    if mode in modes:
        cfg = deep_merge(cfg, modes[mode])
    for key, value in parse_overrides(overrides):
        set_by_dotted_key(cfg, key, value)
    cfg["mode"] = mode
    cfg["config_path"] = str(path)
    base_name = cfg.get("experiment", path.stem)
    if mode == "smoke" and not str(base_name).endswith("_smoke"):
        base_name = f"{base_name}_smoke"
    cfg["experiment_name"] = base_name
    return cfg


def results_root(cfg: Mapping[str, Any]) -> Path:
    p = Path(get_by_dotted_key(cfg, "paths.results", "results"))
    return p if p.is_absolute() else ROOT / p


def run_dir(cfg: Mapping[str, Any], seed: int, experiment: Optional[str] = None) -> Path:
    """results/<experiment>/<seed>/ (created)."""
    d = results_root(cfg) / (experiment or cfg["experiment_name"]) / str(seed)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_config(cfg: Mapping[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "config.yaml"
    with open(out, "w", encoding="utf8") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg, default=str)), f, sort_keys=False)
    return out


def load_saved_config(directory: str | Path) -> dict:
    return _read_yaml(Path(directory) / "config.yaml")
