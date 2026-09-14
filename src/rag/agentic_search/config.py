from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AgenticSearchConfig:
    max_research_queries: int = 5
    min_claims = 2
    max_claims: int = 5
    max_support_queries: int = 3
    max_contradiction_queries: int = 3
    max_verification_claims: int = 10
    verification_retrieval_limit: int = 5
    initial_evidence_prefix: str = "E1"
    verification_evidence_prefix: str = "E2"


DEFAULT_AGENTIC_SEARCH_CONFIG = AgenticSearchConfig()
