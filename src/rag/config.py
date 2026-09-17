from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

def get_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "app_config.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else get_config_path()

    if not config_path.exists():
        raise FileNotFoundError(f"Application config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError("Application config must be a JSON object.")

    if "profiles" not in data or not isinstance(data["profiles"], dict):
        raise ValueError("Application config must contain a 'profiles' dictionary.")

    return data


def get_runtime_config(profile: str | None = None, path: str | Path | None = None) -> dict[str, Any]:
    config = load_config(path)
    profile_name = profile or os.getenv("RAG_PROFILE") or config.get("default_profile") or "local"
    profiles = config.get("profiles")

    if profile_name not in profiles:
        available = ", ".join(sorted(profiles)) if profiles else "local"
        raise ValueError(f"Unknown config profile '{profile_name}'. Available profiles: {available}")

    selected = dict(profiles[profile_name])
    selected["profile_name"] = profile_name
    selected["config_path"] = str(Path(path) if path is not None else get_config_path())
    return selected


def set_runtime_profile(profile: str | None = None, path: str | Path | None = None) -> dict[str, Any]:
    runtime = get_runtime_config(profile=profile, path=path)
    os.environ["RAG_PROFILE"] = runtime["profile_name"]
    return runtime
