from langchain_core.messages import AIMessage
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pytest

import rag_assistant.core as core
from rag_assistant.core import DocumentError, _format_context, _safe_filename, answer_question, build_vector_store, ingest_pdfs


def test_safe_filename_removes_path_components():
    assert _safe_filename(r"C:\fake\folder\paper.pdf") == "paper.pdf"


def test_format_context_keeps_source_page_and_excerpt():
    docs = [
        Document(
            page_content="A useful finding in the paper.",
            metadata={"source": "paper.pdf", "page": 3},
        )
    ]
    context, sources = _format_context(docs)
    assert "[paper.pdf, p. 3]" in context
    assert sources == [
        {"citation": "[paper.pdf, p. 3]", "excerpt": "A useful finding in the paper."}
    ]


def test_ingestion_rejects_non_pdf_file():
    try:
        ingest_pdfs([("notes.txt", b"not a pdf")])
    except DocumentError as exc:
        assert "not a PDF" in str(exc)
    else:
        raise AssertionError("Expected a DocumentError for a non-PDF upload")


def test_text_splitter_is_configured_with_overlap():
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = splitter.split_documents(
        [Document(page_content="word " * 80, metadata={"source": "p.pdf", "page": 1})]
    )
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "p.pdf" for chunk in chunks)


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def test_chroma_retrieval_and_answer_are_local_with_fake_models(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.setattr(core, "OpenAIEmbeddings", lambda **_: FakeEmbeddings())
    monkeypatch.setattr(
        core,
        "ChatOpenAI",
        lambda **_: RunnableLambda(
            lambda _prompt: AIMessage(content="The paper reports a useful finding [paper.pdf, p. 1].")
        ),
    )
    store = build_vector_store(
        [Document(page_content="A useful finding.", metadata={"source": "paper.pdf", "page": 1})]
    )
    try:
        answer, sources = answer_question(store, "What does the paper report?", top_k=1)
    finally:
        store.delete_collection()

    assert "useful finding" in answer
    assert sources[0]["citation"] == "[paper.pdf, p. 1]"


def test_answer_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        build_vector_store([Document(page_content="text")])
