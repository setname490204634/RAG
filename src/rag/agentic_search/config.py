from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(slots=True)
class AgenticSearchConfig:
    max_research_queries: int = 5
    min_claims = 2
    max_claims: int = 5
    max_support_queries: int = 3
    max_contradiction_queries: int = 3
    max_verification_claims: int = 10
    results_per_query: int = 5
    verification_retrieval_limit: int = 5
    # Upper bound for evidence text in one prompt, so prompts fit into the LLM context window.
    max_evidence_chars: int = 24000
    # Without an explicit language, retrieve evidence in the question's language first.
    prefer_question_language: bool = True
    initial_evidence_prefix: str = "E1"
    verification_evidence_prefix: str = "E2"

    @classmethod
    def from_runtime(cls) -> "AgenticSearchConfig":
        """Defaults overridden by the `agentic` section of config/app_config.json."""
        from ..config import get_runtime_config

        section = get_runtime_config().get("agentic") or {}
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in section.items() if key in known})


DEFAULT_AGENTIC_SEARCH_CONFIG = AgenticSearchConfig()
