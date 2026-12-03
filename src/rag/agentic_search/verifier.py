from __future__ import annotations

from .config import AgenticSearchConfig
from .llm_utils import call_llm_json
from .models import Claim, ClaimVerification, Evidence, VerificationStatus
from .prompt_loader import load_prompt
from ..utils.debug import debug_log


class ClaimVerifier:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()
        self.last_raw_output = None

    def verify(self, claim: Claim, evidence: list[Evidence]) -> ClaimVerification:
        def format_evidence(items: list[Evidence]) -> str:
            return "\n".join(
                f"[{item.id}] {item.text} | filename={item.filename} | page={item.page} | section={item.section}"
                for item in items[:20]
            ) or "(none)"

        prompt = (
            load_prompt("claim_verifier")
            + "\n\nClaim:\n"
            + claim.text
            + "\n\nCLAIM-SPECIFIC evidence:\n"
            + format_evidence(evidence)
        )
        payload = call_llm_json(prompt, expected_key="status", llm_client=self.llm_client, role="claim_verifier")
        self.last_raw_output = payload

        status = VerificationStatus(payload.get("status", VerificationStatus.UNVERIFIED.value))
        verification = ClaimVerification(
            claim_id=claim.id,
            status=status,
            confidence=float(payload.get("confidence", 0.0)),
            supporting_evidence_ids=[str(eid) for eid in payload.get("supporting_evidence_ids", [])],
            contradicting_evidence_ids=[str(eid) for eid in payload.get("contradicting_evidence_ids", [])],
            explanation=str(payload.get("explanation", "")).strip(),
        )
        debug_log("agentic", "CLAIM -> VERIFICATION", {"claim_id": claim.id, "status": verification.status.value, "confidence": verification.confidence})
        return verification
