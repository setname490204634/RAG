from __future__ import annotations

import json
from typing import Any

from ..utils.debug import debug_log


def to_json(data: Any, *, indent: int = 2) -> str:
    return json.dumps(data, ensure_ascii=False, indent=indent, sort_keys=True)


def parse_json_text(text: str) -> Any:
    if not text:
        raise ValueError("LLM response was empty.")

    cleaned = text.strip()
    debug_log("serialization", "LLM JSON INPUT", {"text": cleaned})
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].lstrip()
        cleaned = cleaned.strip()

    try:
        result = json.loads(cleaned)
        debug_log("serialization", "LLM JSON PARSED", result)
        return result
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON returned by LLM: {text}") from exc
