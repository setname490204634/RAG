from __future__ import annotations

from .config import AgenticSearchConfig
from .llm_utils import call_llm_json
from .models import Evidence, FinalAnswer, VerifiedClaim
from .prompt_loader import load_prompt
from ..utils.debug import debug_log


class AnswerGenerator:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()

    def generate(
        self,
        question: str,
        verified_claims: list[VerifiedClaim],
        evidence: list[Evidence],
    ) -> FinalAnswer:
        if not verified_claims:
            return FinalAnswer(answer="Na základě dostupných dokumentů nelze tuto otázku spolehlivě zodpovědět.", claim_ids=[], evidence_ids=[], sources=[])

        evidence_by_id = {item.id: item for item in evidence}
        prompt = load_prompt("answer_generator") + "\n\n" + "Otázka uživatele:\n" + question + "\n\n" + "Ověřené claimy:\n" + "\n".join(
            f"[{item.claim.id}] {item.claim.text} | status={item.verification.status.value} | explanation={item.verification.explanation}"
            for item in verified_claims
        )
        prompt += "\n\nSkutečné evidence a metadata zdrojů:\n" + "\n".join(
            f"[{item.id}] {item.text} | filename={item.filename!r} | page={item.page!r} | heading={item.heading!r} | section={item.section!r}"
            for item in evidence
        )
        payload = call_llm_json(prompt, expected_key="answer", llm_client=self.llm_client)

        allowed_claim_ids = {item.claim.id for item in verified_claims}
        allowed_evidence_ids = set(evidence_by_id)
        claim_ids = [str(item) for item in payload.get("claim_ids", []) if str(item) in allowed_claim_ids]
        evidence_ids = [str(item) for item in payload.get("evidence_ids", []) if str(item) in allowed_evidence_ids]
        sources = []
        for evidence_id in evidence_ids:
            item = evidence_by_id[evidence_id]
            if item.filename:
                location = f", str. {item.page}" if item.page is not None else ""
                section = f", sekce {item.section}" if item.section else ""
                sources.append(f"{item.filename}{location}{section}")

        answer = FinalAnswer(
            answer=str(payload.get("answer", "")).strip(),
            claim_ids=claim_ids,
            evidence_ids=evidence_ids,
            sources=list(dict.fromkeys(sources)),
        )
        debug_log("agentic", "VERIFIED CLAIMS -> FINAL ANSWER", {"claim_ids": answer.claim_ids, "evidence_ids": answer.evidence_ids})
        return answer
