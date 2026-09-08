
from __future__ import annotations

import subprocess
import time
import urllib.request

from openai import OpenAI

LLAMA_SERVER = r"C:\llama.cpp\llama-server.exe"

MODEL_PATH = (
    r"C:\Users\Jakub\.cache\huggingface\hub"
    r"\models--Qwen--Qwen3-8B-GGUF"
    r"\snapshots\7c41481f57cb95916b40956ab2f0b139b296d974"
    r"\Qwen3-8B-Q8_0.gguf"
)

HOST = "127.0.0.1"
PORT = 8080
BASE_URL = f"http://{HOST}:{PORT}/v1"


def is_server_running() -> bool:
    try:
        with urllib.request.urlopen(
            f"http://{HOST}:{PORT}/health",
            timeout=2,
        ) as response:
            return response.status == 200
    except Exception:
        return False


def start_server() -> None:
    """Start llama.cpp if it is not already listening on the configured port."""
    if is_server_running():
        print("Qwen server already running.")
        return

    print("Starting Qwen3-8B...")
    command = [
        LLAMA_SERVER,
        "-m",
        MODEL_PATH,
        "-ngl",
        "all",
        "-c",
        "8192",
        "--host",
        HOST,
        "--port",
        str(PORT),
    ]

    try:
        subprocess.Popen(
            command,
            cwd=r"C:\llama.cpp",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    except OSError as exc:
        raise RuntimeError(
            f"Could not start llama.cpp server at {LLAMA_SERVER}."
        ) from exc

    for elapsed_seconds in range(120):
        if is_server_running():
            print("Qwen is ready.")
            return

        time.sleep(1)
        if elapsed_seconds % 5 == 0:
            print(f"Waiting for model... {elapsed_seconds}s")

    raise RuntimeError("Qwen server did not become ready within 120 seconds.")


class LocalLLM:
    """OpenAI-compatible client backed by the local llama.cpp server."""

    def __init__(self):
        start_server()
        self.client = OpenAI(base_url=BASE_URL, api_key="local")
        models = self.client.models.list()
        if not models.data:
            raise RuntimeError("llama.cpp server returned no available model.")
        self.model = models.data[0].id

    def chat(self, messages, temperature: float = 0.2) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
