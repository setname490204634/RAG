from __future__ import annotations

import json
from typing import Any

from ..config import get_runtime_config


def debug_enabled(group: str) -> bool:
    config = get_runtime_config().get("debug", {})
    groups = config.get("groups", {})
    return bool(config.get("enabled", False) and (groups.get("all", False) or groups.get(group, False)))


def debug_log(group: str, event: str, data: Any | None = None) -> None:
    if not debug_enabled(group):
        return

    prefix = f"[DEBUG:{group.upper()}] {event}"
    if data is None:
        print(prefix)
        return

    print(f"{prefix}\n{json.dumps(data, ensure_ascii=False, indent=2, default=str)}")