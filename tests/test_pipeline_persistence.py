import pytest

from src.rag.agentic_search.answer_generator import _validate_answer_payload
from src.rag.agentic_search.models import Claim, Evidence, FinalAnswer, SearchQuery, VerificationStatus
from src.rag.agentic_search.persistence import ChatArchive, ChatPersistence
from src.rag.agentic_search.trace import PipelineTrace
from src.rag.agentic_search.search import AgenticSearchRunner


def make_trace(store):
    conversation_id = store.create_conversation()
    user_id = store.add_message(conversation_id, "user", "Question")
    trace = PipelineTrace.create(conversation_id, user_id, "Question")
    trace.evidence = [Evidence(id="E1", text="Evidence", filename="doc.md", page=None, section="Section")]
    trace.claims = [Claim(id="C1", text="Claim", evidence_ids=["E1"])]
    return trace


def test_success_persists_snapshot_messages_sources_and_graph(tmp_path):
    store = ChatPersistence(archive=ChatArchive(tmp_path / "chats"))
    trace = make_trace(store)

    assistant_id = store.persist_pipeline(trace, FinalAnswer("Answer", ["C1"], ["E1"], ["doc.md, section Section"]))

    record = store.archive.load_chat("chat1")
    snapshot = record["pipeline_runs"][0]
    assert snapshot["run_id"] == trace.run_id
    assert snapshot["output"]["message_id"] == assistant_id
    assert record["messages"][-1]["content"] == snapshot["answer_generation"]["answer"] == "Answer"
    assert record["messages"][-1]["pipeline_run_id"] == trace.run_id
    assert snapshot["retrieval"]["evidence"][0]["filename"] == "doc.md"


def test_failed_run_keeps_partial_data_and_stage(tmp_path):
    store = ChatPersistence(archive=ChatArchive(tmp_path / "chats"))
    trace = make_trace(store)
    trace.set_stage("claims_verified")
    trace.fail(RuntimeError("verification failed"))
    store.persist_pipeline(trace)

    snapshot = store.archive.load_chat("chat1")["pipeline_runs"][0]
    assert snapshot["status"] == "failed"
    assert snapshot["error"]["stage"] == "claims_verified"
    assert len(snapshot["retrieval"]["evidence"]) == len(snapshot["claims"]) == 1


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"answer": "ok", "claim_ids": [], "evidence_ids": ["missing"], "sources": []}, "evidence IDs"),
        ({"answer": 1, "claim_ids": [], "evidence_ids": [], "sources": []}, "answer"),
        ({"answer": "ok", "claim_ids": [], "evidence_ids": []}, "sources"),
    ],
)
def test_answer_validation_rejects_invalid_structured_output(payload, message):
    with pytest.raises(ValueError, match=message):
        _validate_answer_payload(payload, {"C1"}, {"E1"})


def test_verified_claim_status_is_in_snapshot(tmp_path):
    store = ChatPersistence(archive=ChatArchive(tmp_path / "chats"))
    trace = make_trace(store)
    from src.rag.agentic_search.models import ClaimVerification, VerifiedClaim

    trace.verified_claims = [VerifiedClaim(trace.claims[0], ClaimVerification("C1", VerificationStatus.SUPPORTED, 1.0))]
    store.persist_pipeline(trace, FinalAnswer("Answer", ["C1"], ["E1"], []))

    snapshot = store.archive.load_chat("chat1")["pipeline_runs"][0]
    assert snapshot["claims"][0]["status"] == "SUPPORTED"


def test_answer_validation_allows_missing_claim_ids():
    _validate_answer_payload({"answer": "ok", "evidence_ids": [], "sources": []}, {"C1"}, {"E1"})


def test_claim_retrieval_returns_top_one_with_claim_as_query():
    class FakeSearchPipeline:
        def __init__(self):
            self.calls = []

        def search(self, query, limit):
            self.calls.append((query, limit))
            return [
                {
                    "text": "Claim-specific evidence",
                    "score": 0.91,
                    "rerank_score": 0.99,
                    "metadata": {
                        "file": "claim.md",
                        "heading": "Claim",
                        "section": "Claim section",
                    },
                },
                {"text": "This result must not be returned", "metadata": {}},
            ]

    pipeline = FakeSearchPipeline()
    runner = AgenticSearchRunner(search_pipeline=pipeline)

    evidence = runner.retrieve_top1("A claim to verify")

    assert pipeline.calls == [("A claim to verify", 1)]
    assert evidence.id == "E2.1"
    assert evidence.text == "Claim-specific evidence"
    assert evidence.source_query == "A claim to verify"
    assert evidence.filename == "claim.md"


def test_claim_retrieval_searches_claim_with_configured_limit():
    class FakeSearchPipeline:
        def __init__(self):
            self.calls = []

        def search(self, query, limit):
            self.calls.append((query, limit))
            return [{"text": query, "metadata": {"file": "evidence.md"}}]

    pipeline = FakeSearchPipeline()
    runner = AgenticSearchRunner(search_pipeline=pipeline)

    evidence = runner.retrieve_claim_evidence("The service is available", limit=2)

    assert pipeline.calls == [("The service is available", 2)]
    assert [item.source_query for item in evidence] == ["The service is available"]
    assert [item.id for item in evidence] == ["E2.1"]


def test_initial_evidence_uses_stage_one_ids():
    class FakeSearchPipeline:
        def search(self, query, limit):
            return [
                {"text": "first", "metadata": {}},
                {"text": "second", "metadata": {}},
            ]

    runner = AgenticSearchRunner(search_pipeline=FakeSearchPipeline())
    evidence = runner.run([SearchQuery(query="question")])

    assert [item.id for item in evidence] == ["E1.1", "E1.2"]