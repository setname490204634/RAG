from __future__ import annotations

from .config import AgenticSearchConfig
from .llm_utils import call_llm_json
from .models import Claim, ClaimImportance, Evidence
from .prompt_loader import load_prompt
from ..utils.debug import debug_log


class ClaimBuilder:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()
        self.last_raw_output = None

    def build(self, question: str, evidence: list[Evidence]) -> list[Claim]:
        evidence_text = "\n".join(
            f"[{item.id}] {item.text} | filename={item.filename} | page={item.page} | heading={item.heading} | section={item.section}"
            for item in evidence
        )
        prompt = load_prompt("claim_builder") + "\n\nUser question:\n" + question + "\n\nEvidence:\n" + evidence_text
        payload = call_llm_json(prompt, expected_key="claims", llm_client=self.llm_client, role="claim_builder")
        self.last_raw_output = payload
        allowed_evidence_ids = {item.id for item in evidence}

        claims: list[Claim] = []
        for index, item in enumerate(payload.get("claims", [])[: self.config.max_claims], start=1):
            claims.append(
                Claim(
                    id=str(item.get("id") or f"C{index}"),
                    text=str(item.get("text") or "").strip(),
                    evidence_ids=[
                        str(eid)
                        for eid in item.get("evidence_ids", [])
                        if str(eid) in allowed_evidence_ids
                    ],
                    importance=str(item.get("importance") or ClaimImportance.MEDIUM.value),
                    requires_verification=bool(item.get("requires_verification", True)),
                )
            )
        debug_log("agentic", "EVIDENCE -> CLAIMS", {
            "count": len(claims),
            "claims": [claim.text for claim in claims],
        })
        return claims
