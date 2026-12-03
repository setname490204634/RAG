from __future__ import annotations

import json
import re
from typing import Any

from ..utils.debug import debug_log

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def to_json(data: Any, *, indent: int = 2) -> str:
    return json.dumps(data, ensure_ascii=False, indent=indent, sort_keys=True)


def parse_json_text(text: str) -> Any:
    """Parse JSON from an LLM reply.

    Tolerates a leading <think> block, markdown code fences and prose around the JSON.
    """
    if not text:
        raise ValueError("LLM response was empty.")

    cleaned = _THINK_BLOCK.sub("", text).strip()
    # An unterminated reasoning block: keep what follows the last closing tag, if any.
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1].strip()
    debug_log("serialization", "LLM JSON INPUT", {"text": cleaned})

    candidates = [cleaned]
    fenced = _FENCE.search(cleaned)
    if fenced:
        candidates.append(fenced.group(1).strip())

    for candidate in candidates:
        try:
            result = json.loads(candidate, strict=False)
            debug_log("serialization", "LLM JSON PARSED", result)
            return result
        except json.JSONDecodeError:
            pass

    # Fall back to the first complete JSON object/array embedded in the text.
    decoder = json.JSONDecoder(strict=False)
    for candidate in candidates:
        for index, char in enumerate(candidate):
            if char not in "{[":
                continue
            try:
                result, _ = decoder.raw_decode(candidate, index)
            except json.JSONDecodeError:
                continue
            debug_log("serialization", "LLM JSON PARSED (embedded)", result)
            return result

    raise ValueError(f"Invalid JSON returned by LLM: {text}")
