"""Central configuration loader (YAML + JSON env override)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "config" / "config.yaml"


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Cfg(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, name: str) -> Any:
        try:
            v = self[name]
        except KeyError as e:
            raise AttributeError(name) from e
        return Cfg(v) if isinstance(v, dict) else v


def load_config(path: str | os.PathLike | None = None) -> Cfg:
    path = Path(os.environ.get("CELL_CONFIG", path or DEFAULT_PATH))
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    override = os.environ.get("CELL_CONFIG_OVERRIDE")
    if override:
        cfg = _deep_merge(cfg, json.loads(override))
    return Cfg(cfg)


def abspath(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
