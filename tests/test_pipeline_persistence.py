import json

import pytest

from src.rag.agentic_search.answer_generator import _validate_answer_payload
from src.rag.agentic_search.models import Claim, Evidence, FinalAnswer, VerificationStatus
from src.rag.agentic_search.persistence import ChatPersistence
from src.rag.agentic_search.trace import PipelineTrace


def make_trace(store):
    conversation_id = store.create_conversation()
    user_id = store.add_message(conversation_id, "user", "Question")
    trace = PipelineTrace.create(conversation_id, user_id, "Question")
    trace.evidence = [Evidence(id="E1", text="Evidence", filename="doc.md", page=None, section="Section")]
    trace.claims = [Claim(id="C1", text="Claim", evidence_ids=["E1"])]
    return trace


def test_success_persists_snapshot_messages_sources_and_graph(tmp_path):
    store = ChatPersistence(tmp_path / "history.sqlite3")
    trace = make_trace(store)

    assistant_id = store.persist_pipeline(trace, FinalAnswer("Answer", ["C1"], ["E1"], ["doc.md, section Section"]))

    with store._connect() as db:
        run = db.execute("SELECT * FROM pipeline_runs").fetchone()
        assistant = db.execute("SELECT * FROM messages WHERE id = ?", (assistant_id,)).fetchone()
        evidence = db.execute("SELECT source_json FROM pipeline_evidence").fetchone()
        edges = {row["type"] for row in db.execute("SELECT type FROM pipeline_edges")}
    snapshot = json.loads(run["snapshot_json"])
    assert snapshot["run_id"] == trace.run_id
    assert snapshot["output"]["message_id"] == assistant_id
    assert assistant["content"] == snapshot["answer_generation"]["answer"] == "Answer"
    assert assistant["pipeline_run_id"] == trace.run_id
    assert json.loads(evidence["source_json"]) == {"filename": "doc.md", "page": None, "heading": None, "section": "Section"}
    assert edges == {"triggered", "retrieved", "supports", "generated"}


def test_failed_run_keeps_partial_data_and_stage(tmp_path):
    store = ChatPersistence(tmp_path / "history.sqlite3")
    trace = make_trace(store)
    trace.set_stage("claims_verified")
    trace.fail(RuntimeError("verification failed"))
    store.persist_pipeline(trace)

    with store._connect() as db:
        run = db.execute("SELECT * FROM pipeline_runs").fetchone()
        evidence = db.execute("SELECT COUNT(*) FROM pipeline_evidence").fetchone()[0]
        claims = db.execute("SELECT COUNT(*) FROM pipeline_claims").fetchone()[0]
    assert run["status"] == "failed"
    assert json.loads(run["error_json"])["stage"] == "claims_verified"
    assert evidence == claims == 1


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"answer": "ok", "claim_ids": ["missing"], "evidence_ids": [], "sources": []}, "claim IDs"),
        ({"answer": "ok", "claim_ids": [], "evidence_ids": ["missing"], "sources": []}, "evidence IDs"),
        ({"answer": 1, "claim_ids": [], "evidence_ids": [], "sources": []}, "answer"),
        ({"answer": "ok", "claim_ids": [], "evidence_ids": []}, "sources"),
    ],
)
def test_answer_validation_rejects_invalid_structured_output(payload, message):
    with pytest.raises(ValueError, match=message):
        _validate_answer_payload(payload, {"C1"}, {"E1"})


def test_verified_claim_status_is_in_snapshot(tmp_path):
    store = ChatPersistence(tmp_path / "history.sqlite3")
    trace = make_trace(store)
    from src.rag.agentic_search.models import ClaimVerification, VerifiedClaim

    trace.verified_claims = [VerifiedClaim(trace.claims[0], ClaimVerification("C1", VerificationStatus.SUPPORTED, 1.0))]
    store.persist_pipeline(trace, FinalAnswer("Answer", ["C1"], ["E1"], []))

    with store._connect() as db:
        snapshot = json.loads(db.execute("SELECT snapshot_json FROM pipeline_runs").fetchone()[0])
    assert snapshot["claims"][0]["status"] == "SUPPORTED"