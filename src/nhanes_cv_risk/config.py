"""Typed loading of YAML configuration files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    data_path: Path
    target: str
    seed: int = 42
    params: dict[str, Any] = field(default_factory=dict)
    dashboard: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a YAML file and validate the fields every experiment needs."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [k for k in ("name", "data_path", "target") if k not in raw]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")
    return ExperimentConfig(
        name=raw["name"],
        data_path=Path(raw["data_path"]),
        target=raw["target"],
        seed=int(raw.get("seed", 42)),
        params=raw.get("params", {}),
        dashboard=raw.get("dashboard", {}),
    )
