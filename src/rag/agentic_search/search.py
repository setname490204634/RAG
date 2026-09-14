from __future__ import annotations

from collections import OrderedDict
from typing import Any

from ..search import SearchPipeline
from .config import AgenticSearchConfig
from .models import Evidence, SearchQuery
from ..utils.debug import debug_log


class AgenticSearchRunner:
    def __init__(self, search_pipeline: SearchPipeline | None = None, config: AgenticSearchConfig | None = None):
        self.config = config or AgenticSearchConfig()
        self.search_pipeline = search_pipeline or SearchPipeline()
        self.trace = None

    def run(self, queries: list[SearchQuery]) -> list[Evidence]:
        unique: OrderedDict[str, Evidence] = OrderedDict()

        for query in queries[: self.config.max_research_queries]:
            results = self.search_pipeline.search(query.query, limit=5)
            debug_log("retrieval", "SEARCH RESULTS", {"query": query.query, "count": len(results)})
            for idx, item in enumerate(results):
                metadata = item.get("metadata") or {}
                text = str(item.get("text") or "")
                if not text:
                    continue

                evidence_id = f"{self.config.initial_evidence_prefix}.{len(unique) + 1}"
                evidence = Evidence(
                    id=evidence_id,
                    text=text,
                    document_id=str(metadata.get("document_id")) if metadata.get("document_id") is not None else None,
                    filename=metadata.get("file") or metadata.get("source") or None,
                    page=metadata.get("page"),
                    heading=metadata.get("heading"),
                    section=metadata.get("section"),
                    retrieval_score=item.get("score"),
                    reranker_score=item.get("rerank_score", item.get("score")),
                    source_query=query.query,
                )
                if text not in unique:
                    unique[text] = evidence
                    if self.trace is not None:
                        self.trace.evidence = list(unique.values())

        evidence = list(unique.values())
        debug_log("retrieval", "SEARCH -> EVIDENCE", {
            "count": len(evidence),
            "items": [
                {"id": item.id, "filename": item.filename, "page": item.page, "section": item.section}
                for item in evidence
            ],
        })
        return evidence

    def retrieve_top1(self, claim: str, existing: list[Evidence] | None = None) -> Evidence | None:
        """Backward-compatible wrapper for one claim-specific result."""
        return next(iter(self.retrieve_claim_evidence(claim, 1, existing)), None)

    def retrieve_claim_evidence(
        self,
        claim: str,
        limit: int,
        existing: list[Evidence] | None = None,
    ) -> list[Evidence]:
        """Retrieve evidence specifically for one claim."""
        existing = existing or []
        evidence: list[Evidence] = []
        results = self.search_pipeline.search(claim, limit=limit)
        debug_log("retrieval", "CLAIM VERIFICATION SEARCH", {
            "query": claim,
            "limit": limit,
            "count": len(results),
        })
        for item in results[:limit]:
            candidate = self._to_evidence(item, claim, [*existing, *evidence])
            if candidate is not None and candidate not in [*existing, *evidence]:
                evidence.append(candidate)

        if self.trace is not None:
            self.trace.evidence = [*existing, *evidence]
        return evidence

    def _to_evidence(self, item: dict[str, Any], query: str, existing: list[Evidence]) -> Evidence | None:
        metadata = item.get("metadata") or {}
        text = str(item.get("text") or "")
        if not text:
            return None
        duplicate = next((evidence for evidence in existing if evidence.text == text), None)
        if duplicate:
            return duplicate

        verification_count = sum(1 for item in existing if item.id.startswith(f"{self.config.verification_evidence_prefix}."))
        evidence_id = f"{self.config.verification_evidence_prefix}.{verification_count + 1}"
        evidence = Evidence(
            id=evidence_id,
            text=text,
            document_id=str(metadata.get("document_id")) if metadata.get("document_id") is not None else None,
            filename=metadata.get("file") or metadata.get("source") or None,
            page=metadata.get("page"),
            heading=metadata.get("heading"),
            section=metadata.get("section"),
            retrieval_score=item.get("score"),
            reranker_score=item.get("rerank_score", item.get("score")),
            source_query=query,
        )
        if self.trace is not None:
            self.trace.evidence = [*existing, evidence]
        debug_log("retrieval", "CLAIM -> EVIDENCE", {
            "query": query,
            "evidence_id": evidence.id,
            "filename": evidence.filename,
            "section": evidence.section,
        })
        return evidence
