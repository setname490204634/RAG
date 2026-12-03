"""Local llama.cpp server management and an OpenAI-compatible client for it.

All paths and server options come from the `llm` section of config/app_config.json.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from ..config import get_runtime_config

DEFAULTS: dict[str, Any] = {
    "server_path": r"C:\llama.cpp\llama-server.exe",
    "model_path": None,
    "host": "127.0.0.1",
    "port": 8080,
    "context_size": 8192,
    "gpu_layers": "all",
    "extra_args": [],
    "startup_timeout": 180,
    "temperature": 0.2,
    "json_mode": True,
    "no_thinking_roles": [],
}


def llm_config() -> dict[str, Any]:
    return {**DEFAULTS, **(get_runtime_config().get("llm") or {})}


def _base(cfg: dict[str, Any]) -> str:
    return f"http://{cfg['host']}:{cfg['port']}"


def _log(message: str) -> None:
    # stderr, so it never interferes with stdout-based protocols such as MCP stdio.
    print(message, file=sys.stderr, flush=True)


def is_server_running(cfg: dict[str, Any] | None = None) -> bool:
    cfg = cfg or llm_config()
    try:
        with urllib.request.urlopen(f"{_base(cfg)}/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def start_server(cfg: dict[str, Any] | None = None) -> None:
    """Start llama.cpp if it is not already listening on the configured port."""
    cfg = cfg or llm_config()
    if is_server_running(cfg):
        return

    server_path = Path(cfg["server_path"])
    if not cfg.get("model_path"):
        raise RuntimeError("Set llm.model_path in config/app_config.json.")

    _log(f"Starting llama.cpp ({Path(cfg['model_path']).name}, context {cfg['context_size']})...")
    command = [
        str(server_path),
        "-m", str(cfg["model_path"]),
        "-ngl", str(cfg["gpu_layers"]),
        "-c", str(cfg["context_size"]),
        "--host", str(cfg["host"]),
        "--port", str(cfg["port"]),
        *[str(arg) for arg in cfg.get("extra_args") or []],
    ]

    try:
        subprocess.Popen(
            command,
            cwd=str(server_path.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    except OSError as exc:
        raise RuntimeError(f"Could not start llama.cpp server at {server_path}.") from exc

    timeout = int(cfg.get("startup_timeout") or 120)
    for elapsed_seconds in range(timeout):
        if is_server_running(cfg):
            _log("llama.cpp is ready.")
            return

        time.sleep(1)
        if elapsed_seconds % 10 == 0:
            _log(f"Waiting for model... {elapsed_seconds}s")

    raise RuntimeError(
        f"llama.cpp did not become ready within {timeout} seconds. "
        "Check the paths and llm.extra_args in config/app_config.json (or lower llm.context_size)."
    )


class LocalLLM:
    """OpenAI-compatible client backed by the local llama.cpp server."""

    _shared: "LocalLLM | None" = None
    _shared_lock = threading.Lock()

    def __init__(self):
        from openai import OpenAI

        self.config = llm_config()
        start_server(self.config)
        self.client = OpenAI(base_url=f"{_base(self.config)}/v1", api_key="local")
        models = self.client.models.list()
        if not models.data:
            raise RuntimeError("llama.cpp server returned no available model.")
        self.model = models.data[0].id

    @classmethod
    def shared(cls) -> "LocalLLM":
        """One client per process (avoids re-checking the server for every chat message)."""
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    def chat(
        self,
        messages,
        temperature: float | None = None,
        json_mode: bool = False,
        thinking: bool = True,
    ) -> str:
        """Send a chat request.

        json_mode: grammar-constrained JSON output (llama.cpp `response_format`).
        thinking:  False disables Qwen3's reasoning block, which is much faster for short
                   structured tasks such as routing or claim verification.
        """
        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if not thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.config.get("temperature", 0.2) if temperature is None else temperature,
            **kwargs,
        )
        return response.choices[0].message.content or ""
