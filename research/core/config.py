"""Config loading for the research framework: symbols, timeframes,
thresholds, enabled checks — no hardcoded research parameters.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

#: Gate 0's default config, next to the research/ package root.
DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parents[1] / "config.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load and parse a research config YAML file.

    Args:
        path: Config file path. Defaults to DEFAULT_CONFIG_PATH.

    Returns:
        The parsed config as a plain dict.

    Raises:
        FileNotFoundError: If the path doesn't exist.
    """
    resolved = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not resolved.exists():
        raise FileNotFoundError(f"Research config not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def config_hash(config: dict[str, Any]) -> str:
    """SHA-256 over a canonical (sorted-keys) JSON serialization of the config.

    Args:
        config: A parsed config dict.

    Returns:
        A hex digest that changes iff the config's values change (key order
        never affects the result).
    """
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
