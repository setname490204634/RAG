from __future__ import annotations

from collections import OrderedDict
from typing import Any

from .config import AgenticSearchConfig
from .models import Evidence, SearchQuery
from ..utils.debug import debug_log


class AgenticSearchRunner:
    def __init__(self, search_pipeline=None, config: AgenticSearchConfig | None = None):
        self.config = config or AgenticSearchConfig()
        self._search_pipeline = search_pipeline
        self.trace = None
        # Hard filters (filename / doc_set / language chosen by the user).
        self.filters: dict[str, Any] = {}
        # Soft language preference: used first, dropped when it yields nothing.
        self.preferred_language: str | None = None

    @property
    def search_pipeline(self):
        # Created lazily so constructing the agent does not load the models.
        if self._search_pipeline is None:
            from ..search import SearchPipeline

            self._search_pipeline = SearchPipeline()
        return self._search_pipeline

    @search_pipeline.setter
    def search_pipeline(self, value) -> None:
        self._search_pipeline = value

    def _limit(self, requested: int) -> int:
        maximum = getattr(self.search_pipeline, "search_limit", requested)
        return max(1, min(requested, maximum))

    def _search(self, query: str, limit: int) -> list[dict[str, Any]]:
        limit = self._limit(limit)
        filters = {key: value for key, value in self.filters.items() if value}
        if self.preferred_language and "language" not in filters:
            preferred = {**filters, "language": self.preferred_language}
            results = self.search_pipeline.search(query, limit=limit, filters=preferred)
            if results:
                return results
            debug_log("retrieval", "LANGUAGE FALLBACK", {"query": query, "language": self.preferred_language})
        if filters:
            results = self.search_pipeline.search(query, limit=limit, filters=filters)
            if results or "language" not in filters:
                return results
            # Nothing in the selected language (e.g. an index built before language metadata existed).
            debug_log("retrieval", "LANGUAGE FALLBACK", {"query": query, "language": filters["language"]})
            filters = {key: value for key, value in filters.items() if key != "language"}
            if filters:
                return self.search_pipeline.search(query, limit=limit, filters=filters)
        return self.search_pipeline.search(query, limit=limit)

    def run(self, queries: list[SearchQuery]) -> list[Evidence]:
        unique: OrderedDict[str, Evidence] = OrderedDict()

        for query in queries[: self.config.max_research_queries]:
            if not query.query:
                continue
            results = self._search(query.query, self.config.results_per_query)
            debug_log("retrieval", "SEARCH RESULTS", {"query": query.query, "count": len(results)})
            for item in results:
                metadata = item.get("metadata") or {}
                text = str(item.get("text") or "")
                if not text or text in unique:
                    continue

                unique[text] = Evidence(
                    id=f"{self.config.initial_evidence_prefix}.{len(unique) + 1}",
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
        results = self._search(claim, limit)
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
        debug_log("retrieval", "CLAIM -> EVIDENCE", {
            "query": query,
            "evidence_id": evidence.id,
            "filename": evidence.filename,
            "section": evidence.section,
        })
        return evidence


def fit_evidence(evidence: list[Evidence], max_chars: int) -> list[Evidence]:
    """Keep evidence (in rank order) until the text budget is used up; always keep at least one item."""
    if not max_chars:
        return evidence
    kept: list[Evidence] = []
    used = 0
    for item in evidence:
        size = len(item.text) + 120  # ~metadata overhead per line
        if kept and used + size > max_chars:
            debug_log("retrieval", "EVIDENCE BUDGET", {"kept": len(kept), "dropped": len(evidence) - len(kept), "max_chars": max_chars})
            break
        kept.append(item)
        used += size
    return kept
