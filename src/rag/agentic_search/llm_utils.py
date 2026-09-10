from __future__ import annotations

import json
import logging
import time
from typing import Any

from ..utils.llama_server import LocalLLM
from ..utils.debug import debug_log
from .serialization import parse_json_text

logger = logging.getLogger(__name__)

llm: LocalLLM | None = None


def call_llm_json(prompt: str, *, expected_key: str | None = None, retries: int = 2, llm_client: Any | None = None) -> Any:
    global llm
    if llm_client is None and llm is None:
        llm = LocalLLM()
    client = llm_client or llm
    debug_log("llm", "REQUEST", {"expected_key": expected_key, "prompt": prompt})
    for attempt in range(retries + 1):
        try:
            raw = client.chat([
                {"role": "system", "content": "You are a precise assistant for structured JSON output."},
                {"role": "user", "content": prompt},
            ])
            payload = parse_json_text(raw)
            debug_log("llm", "RESPONSE", {"attempt": attempt + 1, "payload": payload})
            if expected_key is not None and not isinstance(payload, dict):
                raise ValueError(f"Expected object with '{expected_key}' key.")
            if expected_key is not None and expected_key not in payload:
                raise ValueError(f"Missing expected key '{expected_key}'.")
            return payload
        except Exception as exc:
            logger.warning("LLM JSON parse failed (attempt %s/%s): %s", attempt + 1, retries + 1, exc)
            if attempt == retries:
                raise
            time.sleep(0.5)

    raise RuntimeError("Unreachable LLM JSON parsing state.")
