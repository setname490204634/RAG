from __future__ import annotations

import inspect
import logging
import time
from typing import Any

from ..utils.debug import debug_log
from ..utils.llama_server import LocalLLM, llm_config
from .serialization import parse_json_text

logger = logging.getLogger(__name__)


def _supported_kwargs(client: Any, wanted: dict[str, Any]) -> dict[str, Any]:
    """Pass only the options the client's `chat` accepts (test doubles take just `messages`)."""
    try:
        parameters = inspect.signature(client.chat).parameters
    except (TypeError, ValueError):
        return {}
    if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return wanted
    return {key: value for key, value in wanted.items() if key in parameters}


def call_llm_json(
    prompt: str,
    *,
    expected_key: str | None = None,
    retries: int = 2,
    llm_client: Any | None = None,
    role: str | None = None,
) -> Any:
    """Ask the LLM for a JSON object.

    `role` (router, planner, claim_builder, claim_verifier, answer, ...) selects per-role
    options from the `llm` config: roles listed in `no_thinking_roles` run without Qwen3's
    reasoning block and with grammar-constrained JSON output.
    """
    client = llm_client or LocalLLM.shared()
    cfg = llm_config()
    thinking = role not in set(cfg.get("no_thinking_roles") or [])
    # Constrained JSON is only combined with thinking disabled: a JSON grammar would also
    # constrain the reasoning block.
    options = _supported_kwargs(client, {
        "json_mode": bool(cfg.get("json_mode", True)) and not thinking,
        "thinking": thinking,
    })

    debug_log("llm", "REQUEST", {"role": role, "expected_key": expected_key, "options": options, "prompt": prompt})
    for attempt in range(retries + 1):
        try:
            raw = client.chat([
                {"role": "system", "content": "You are a precise assistant for structured JSON output."},
                {"role": "user", "content": prompt},
            ], **options)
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
