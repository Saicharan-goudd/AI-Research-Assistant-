"""Streamlit UI for the AI Research Assistant."""

from __future__ import annotations

import hashlib
import logging
import os

import streamlit as st
from dotenv import load_dotenv

from rag_assistant.core import (
    DocumentError,
    answer_question,
    build_vector_store,
    ingest_pdfs,
)


load_dotenv()

APP_TITLE = "AI Research Assistant"
MAX_FILE_MB = 25
MAX_FILES = 10
LOGGER = logging.getLogger(__name__)

st.set_page_config(page_title=APP_TITLE, page_icon="📚", layout="wide")
st.title(APP_TITLE)
st.caption("Search your research PDFs and get answers grounded in their text.")

for key, default in {
    "messages": [],
    "vector_store": None,
    "indexed_fingerprint": None,
    "indexed_files": [],
    "page_count": 0,
    "chunk_count": 0,
}.items():
    st.session_state.setdefault(key, default)


def fingerprint(files) -> str:
    digest = hashlib.sha256()
    for uploaded in files or []:
        digest.update(uploaded.name.encode("utf-8", errors="replace"))
        digest.update(uploaded.getvalue())
    return digest.hexdigest()


with st.sidebar:
    st.header("Knowledge base")
    uploaded_files = st.file_uploader(
        "Upload research papers",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Choose up to {MAX_FILES} text-based PDFs, {MAX_FILE_MB} MB each.",
    )
    uploaded_files = uploaded_files or []
    current_fingerprint = fingerprint(uploaded_files)
    too_many_files = len(uploaded_files) > MAX_FILES
    too_large_files = [f.name for f in uploaded_files if f.size > MAX_FILE_MB * 1024 * 1024]

    if too_many_files:
        st.error(f"Upload no more than {MAX_FILES} PDFs at a time.")
    if too_large_files:
        st.error(f"Each PDF must be {MAX_FILE_MB} MB or smaller: {', '.join(too_large_files)}")

    if st.button(
        "Build / replace knowledge base",
        type="primary",
        disabled=not uploaded_files or too_many_files or bool(too_large_files),
    ):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Add OPENAI_API_KEY to your .env file, then restart the app.")
        else:
            try:
                with st.spinner("Reading PDFs and building the searchable index..."):
                    report = ingest_pdfs(
                        [(file.name, file.getvalue()) for file in uploaded_files]
                    )
                    vector_store = build_vector_store(report.chunks)
                st.session_state.vector_store = vector_store
                st.session_state.indexed_fingerprint = current_fingerprint
                st.session_state.indexed_files = [file.name for file in uploaded_files]
                st.session_state.page_count = report.page_count
                st.session_state.chunk_count = len(report.chunks)
                st.session_state.messages = []
                for warning in report.warnings:
                    st.warning(warning)
                st.success(
                    f"Indexed {report.page_count} pages into {len(report.chunks)} chunks."
                )
            except DocumentError as exc:
                st.error(str(exc))
            except Exception:
                LOGGER.exception("Failed to build the PDF knowledge base")
                st.error(
                    "Indexing failed. Check your API key, model access, network connection, "
                    "and terminal output, then try again."
                )

    index_is_stale = (
        st.session_state.indexed_fingerprint is not None
        and current_fingerprint != st.session_state.indexed_fingerprint
    )
    if index_is_stale:
        st.warning("The selected files differ from the index. Rebuild it before asking questions.")

    if st.session_state.indexed_files:
        st.markdown("**Indexed files**")
        for filename in st.session_state.indexed_files:
            st.write(f"- {filename}")
        st.caption(
            f"{st.session_state.page_count} pages · "
            f"{st.session_state.chunk_count} chunks"
        )
        if st.button("Clear knowledge base"):
            st.session_state.vector_store = None
            st.session_state.indexed_fingerprint = None
            st.session_state.indexed_files = []
            st.session_state.page_count = 0
            st.session_state.chunk_count = 0
            st.session_state.messages = []
            st.rerun()

    top_k = st.slider("Passages to retrieve", min_value=1, max_value=8, value=4)
    if st.button("Clear conversation"):
        st.session_state.messages = []

if not os.getenv("OPENAI_API_KEY"):
    st.info("Add an OpenAI API key to `.env` to create embeddings and answer questions.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['citation']}**\n\n> {source['excerpt']}"
                    )

question = st.chat_input("Ask a question about your uploaded papers")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    ready = (
        st.session_state.vector_store is not None
        and st.session_state.indexed_fingerprint == current_fingerprint
        and not index_is_stale
    )
    if not ready:
        answer = "Upload your PDFs and build the knowledge base before asking a question."
        with st.chat_message("assistant"):
            st.info(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    elif not os.getenv("OPENAI_API_KEY"):
        answer = "Add OPENAI_API_KEY to `.env`, then restart the app."
        with st.chat_message("assistant"):
            st.error(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    else:
        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching the papers..."):
                    answer, sources = answer_question(
                        vector_store=st.session_state.vector_store,
                        question=question,
                        top_k=top_k,
                        model_name=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                    )
                    st.markdown(answer)
                    if sources:
                        with st.expander("Sources"):
                            for source in sources:
                                st.markdown(
                                    f"**{source['citation']}**\n\n> {source['excerpt']}"
                                )
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception:
            LOGGER.exception("Failed to answer a document question")
            st.error(
                "Answer generation failed. Check your API key, model access, network "
                "connection, and terminal output, then try again."
            )

st.divider()
st.caption(
    "Privacy: PDF text is sent to the configured embedding provider; retrieved passages "
    "are sent to the chat model. Do not upload documents you are not authorized to share."
)
