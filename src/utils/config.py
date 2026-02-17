from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_get(d: Dict[str, Any], key: str, default: Any = None) -> Any:
    cur: Any = d
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


@dataclass(frozen=True)
class RunPaths:
    runs_dir: Path

    @staticmethod
    def from_cfg(cfg: Dict[str, Any]) -> "RunPaths":
        runs = deep_get(cfg, "paths.runs_dir", "runs")
        return RunPaths(runs_dir=Path(runs))

