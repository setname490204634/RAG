from src.rag.config import get_runtime_config, load_config


def test_load_config_reads_default_profile():
    config = load_config()

    assert config["default_profile"] == "local"
    assert "local" in config["profiles"]
    assert config["profiles"]["docker"]["qdrant"]["url"] == "http://qdrant:6333"


def test_get_runtime_config_merges_profile_values():
    runtime = get_runtime_config("docker")

    assert runtime["documents_dir"] == "./documents"
    assert runtime["qdrant"]["url"] == "http://qdrant:6333"
    assert runtime["search"]["limit"] == 5
    assert runtime["ingest"]["collection_name"] == "rag-docker"


def test_qdrant_store_creates_missing_collection_on_init(monkeypatch):
    import src.rag.vectorstore.vecstore as vecstore_module

    class DummyClient:
        def __init__(self, *args, **kwargs):
            self.created_collections = []

        def get_collection(self, collection_name):
            raise RuntimeError("missing")

        def create_collection(self, collection_name, vectors_config):
            self.created_collections.append((collection_name, vectors_config))

    monkeypatch.setattr(vecstore_module, "QdrantClient", lambda **kwargs: DummyClient())

    store = vecstore_module.QdrantVectorStore(url="http://localhost:6333", collection_name="rag-test", vector_size=4)

    assert store.collection_name == "rag-test"
    assert store.client.created_collections
