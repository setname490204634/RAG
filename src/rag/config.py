from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEBUG = True

_DEFAULT_CONFIG = {
    "default_profile": "local",
    "profiles": {
        "local": {
            "project_name": "RAG Local",
            "documents_dir": "./documents",
            "qdrant": {
                "url": "http://localhost:6333",
                "api_key": None,
                "collection_name": "rag-local",
                "vector_size": 1024,
                "distance": "cosine",
            },
            "search": {"limit": 5, "retrieval_limit": 20},
            "embedder": {"model_name": "BAAI/bge-m3"},
            "reranker": {
                "model_name": "BAAI/bge-reranker-v2-m3",
                "max_input_chars": 1600,
            },
            "ingest": {"collection_name": "rag-local"},
            "debug": {
                "enabled": DEBUG,
                "groups": {
                    "agentic": True,
                    "retrieval": True,
                    "llm": True,
                    "serialization": True,
                },
            },
        }
    },
}


def get_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "app_config.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else get_config_path()

    if not config_path.exists():
        return _DEFAULT_CONFIG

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
