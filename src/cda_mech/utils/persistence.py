"""JSON persistence helpers — direct port of the original `cda/persistence.py`."""

import json
import os
from typing import Any


def atomic_write_json(path: str, obj: Any) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
        f.write("\n")
    os.replace(tmp_path, path)


def experiment_dir(logs_root: str, experiment: str, session_id: str) -> str:
    path = os.path.join(logs_root, experiment, session_id)
    os.makedirs(path, exist_ok=True)
    return path


def write_config(dir: str, config: dict) -> None:
    atomic_write_json(os.path.join(dir, "config.json"), config)


def write_session(dir: str, session_log: dict) -> None:
    atomic_write_json(os.path.join(dir, "session.json"), session_log)


def write_summary(dir: str, summary: dict) -> None:
    atomic_write_json(os.path.join(dir, "summary.json"), summary)
