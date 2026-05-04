"""YAML config loader.

Configs are simple dicts; we don't impose a schema here. Each driver
(`run_session`, `generate_contrast_pairs`) documents the keys it expects.
"""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)
