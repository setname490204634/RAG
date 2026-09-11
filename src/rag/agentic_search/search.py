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

                evidence_id = f"E{len(unique) + 1}"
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
