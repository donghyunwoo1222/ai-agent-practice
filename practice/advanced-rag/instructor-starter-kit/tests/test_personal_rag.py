from pathlib import Path

from scripts import ingest
from api import index


def test_personal_ingest_uses_personal_store(monkeypatch):
    monkeypatch.setenv("DB_SCHEMA", "student_schema")
    calls = []
    monkeypatch.setattr(ingest, "prepare", lambda *a, **k: type("Prepared", (), {
        "sha256": "hash", "status": "PASS", "stage": "chunk", "parser": "test",
        "parser_version": "1", "selection_reason": "", "attempts": [], "layout_notes": [],
        "pages": [], "document_findings": [], "chunk_status": "PASS", "message": "",
        "rows": [{"id": "one", "content": "text"}], "chunk_ids": ["one"], "code": 0,
    })())
    monkeypatch.setattr(ingest, "store_personal_chunks", lambda rows: calls.append(rows))
    monkeypatch.setattr(ingest, "default_db", lambda **kwargs: (_ for _ in ()).throw(AssertionError("REST used")))
    class Embedder:
        def embed_documents(self, texts):
            return [[1.0] for _ in texts]
    code, report = ingest.run(Path("test.pdf"), approved=True, embedder_factory=Embedder,
                              db_factory=ingest.default_db, embedding_dim=1)
    assert code == 0
    assert report.db_writes == 1 and len(calls) == 1


def test_personal_retrieval_uses_personal_connection(monkeypatch):
    import langchain_openai

    monkeypatch.setenv("DB_SCHEMA", "student_schema")
    monkeypatch.setenv("RAG_DATA_MODE", "legacy")
    monkeypatch.setenv("RETRIEVAL_RPC", "poc_match_chunks")
    monkeypatch.delenv("ONLINE_INGEST_MODE", raising=False)
    calls = []

    class Embedder:
        def __init__(self, **kwargs):
            pass

        def embed_query(self, question):
            return [1.0]

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self, **kwargs):
            return self

        def execute(self, query, params):
            calls.append((query.as_string(), params))

        def fetchall(self):
            return [{"id": "one", "source": "file", "page": 1, "content": "text", "similarity": 1.0}]

    monkeypatch.setattr(langchain_openai, "OpenAIEmbeddings", Embedder)
    monkeypatch.setattr(index, "personal_db_connection", Connection)
    result = index.retrieve({"live": True, "question": "test"})
    assert '"student_schema"."poc_match_chunks"' in calls[0][0]
    assert calls[0][1] == ("[1.0]", 4)
    assert result["evidence"][0]["id"] == "one"
