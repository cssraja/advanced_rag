"""Streamlit application for uploading PDFs and asking grounded questions."""

from __future__ import annotations

from pathlib import Path

import requests
import streamlit as st

from advanced_rag.generation import OllamaChatModel, build_rag_prompt
from advanced_rag.ingestion.service import ingest_documents, load_pdf_directory
from advanced_rag.retrieval import (
    BM25Retriever,
    HybridRetriever,
    HybridSearchResults,
    VectorRetriever,
)
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore, SearchResult
from advanced_rag.ui.uploads import save_uploaded_pdf


def _show_retrieval_scores(search_results: HybridSearchResults) -> None:
    st.subheader("BM25 Retriever")
    if not search_results.bm25_results:
        st.caption("No keyword matches.")
    for rank, result in enumerate(search_results.bm25_results, start=1):
        if result.bm25_score is None:
            raise RuntimeError("BM25 result is missing its score.")
        st.write(f"BM25 Retriever | rank {rank} | score {result.bm25_score:.6f}")

    st.subheader("Vector Retriever")
    if not search_results.vector_results:
        st.caption("No vector matches.")
    for rank, result in enumerate(search_results.vector_results, start=1):
        if result.distance is None:
            raise RuntimeError("Vector result is missing its distance.")
        st.write(f"Vector Retriever | rank {rank} | distance {result.distance:.6f}")

    st.subheader("Hybrid Retriever")
    if not search_results.hybrid_results:
        st.caption("No hybrid matches.")
    for rank, result in enumerate(search_results.hybrid_results, start=1):
        if result.rrf_score is None:
            raise RuntimeError("Hybrid result is missing its RRF score.")
        selected_by: list[str] = []
        if result.distance is not None:
            selected_by.append("Vector")
        if result.bm25_score is not None:
            selected_by.append("BM25")
        if not selected_by:
            raise RuntimeError("Hybrid result has no contributing retriever.")
        st.write(
            f"Hybrid Retriever | rank {rank} | RRF {result.rrf_score:.6f} "
            f"| selected by {' + '.join(selected_by)}"
        )


def _citation(result: SearchResult) -> str:
    citation = result.metadata.get("citation")
    return citation if isinstance(citation, str) else result.source


def main() -> None:
    st.set_page_config(page_title="Advanced RAG")
    project_root = Path(__file__).resolve().parents[3]
    raw_directory = project_root / "data" / "raw"
    output_path = project_root / "data" / "processed" / "documents.jsonl"
    index_directory = project_root / "data" / "index"

    st.title("Advanced RAG")
    st.caption(
        "Upload a PDF, build the local index, and ask questions grounded in its content."
    )
    st.info(
        "Email addresses and phone numbers are partially masked before indexing. "
        "Uploaded PDFs are kept in data/raw."
    )

    st.header("Upload and index a PDF")
    with st.form("upload_pdf_form"):
        uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
        use_ocr = st.checkbox(
            "Use OCR for PDFs without selectable text (requires Tesseract)"
        )
        upload_submitted = st.form_submit_button("Upload and index")

    if upload_submitted:
        if uploaded_file is None:
            st.error("Choose a PDF before submitting.")
        else:
            try:
                saved_path = save_uploaded_pdf(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    raw_directory,
                )
                with st.spinner("Processing PDFs and rebuilding the search index..."):
                    summary = ingest_documents(
                        load_pdf_directory(raw_directory, ocr=use_ocr),
                        output_path=output_path,
                        index_directory=index_directory,
                        embedding_model="BAAI/bge-small-en-v1.5",
                        chunk_size=200,
                        chunk_overlap=30,
                    )
                st.success(
                    f"Saved {saved_path.name}. Indexed {summary.indexed_count} chunks."
                )
            except (OSError, RuntimeError, ValueError) as error:
                st.error(f"Could not index the uploaded PDF: {error}")

    st.divider()
    st.header("Ask a question")
    with st.form("question_form"):
        question = st.text_input("Your question")
        top_k = st.number_input(
            "Candidates per search and final results",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )
        question_submitted = st.form_submit_button("Ask")

    if not question_submitted:
        return
    if not question.strip():
        st.error("Enter a question.")
        return
    if not output_path.is_file():
        st.error("Upload and index a PDF before asking a question.")
        return

    try:
        vector_store = ChromaVectorStore(index_directory)
        if vector_store.count == 0:
            st.error("The vector index is empty. Upload and index a PDF first.")
            return
        vector_retriever = VectorRetriever(LocalEmbeddings(), vector_store)
        bm25_retriever = BM25Retriever(output_path)
        hybrid_retriever = HybridRetriever(vector_retriever, bm25_retriever)
        with st.spinner("Searching the documents..."):
            search_results = hybrid_retriever.retrieve_with_scores(
                question,
                top_k=int(top_k),
            )
        _show_retrieval_scores(search_results)

        results = list(search_results.hybrid_results)
        if not results:
            st.info("No matching content was found in the indexed documents.")
            return
        messages = build_rag_prompt(question, results)
        with st.spinner("Generating a grounded answer with Ollama..."):
            answer = OllamaChatModel().generate(messages)

        st.subheader("Answer")
        st.markdown(answer)
        st.subheader("Sources")
        for source_number, result in enumerate(results, start=1):
            st.write(f"[S{source_number}] {_citation(result)}")
    except (OSError, requests.RequestException, RuntimeError, ValueError) as error:
        st.error(f"Could not answer the question: {error}")


if __name__ == "__main__":
    main()
