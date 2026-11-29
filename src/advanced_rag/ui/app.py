"""Streamlit application for uploading documents and asking grounded questions."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import requests
import streamlit as st

from advanced_rag.generation import OllamaChatModel, build_rag_prompt
from advanced_rag.ingestion.loaders import SUPPORTED_DOCUMENT_EXTENSIONS
from advanced_rag.ingestion.service import ingest_documents, load_document_directory
from advanced_rag.retrieval import (
    BM25Retriever,
    HybridRetriever,
    HybridSearchResults,
    VectorRetriever,
)
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore, SearchResult
from advanced_rag.ui.uploads import save_uploaded_document


def _show_retrieval_scores(search_results: HybridSearchResults) -> None:
    st.subheader("BM25 Retriever")
    if not search_results.bm25_results:
        st.caption("No keyword matches.")
    for rank, result in enumerate(search_results.bm25_results, start=1):
        if result.bm25_score is None:
            raise RuntimeError("BM25 result is missing its score.")
        _show_result_row(
            result,
            rank=rank,
            score_label="Score",
            score=result.bm25_score,
        )

    st.subheader("Vector Retriever")
    if not search_results.vector_results:
        st.caption("No vector matches.")
    for rank, result in enumerate(search_results.vector_results, start=1):
        if result.distance is None:
            raise RuntimeError("Vector result is missing its distance.")
        _show_result_row(
            result,
            rank=rank,
            score_label="Distance",
            score=result.distance,
        )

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
        _show_result_row(
            result,
            rank=rank,
            score_label="RRF score",
            score=result.rrf_score,
            selected_by=selected_by,
        )


def _show_result_row(
    result: SearchResult,
    *,
    rank: int,
    score_label: str,
    score: float,
    selected_by: list[str] | None = None,
) -> None:
    result_column, score_column = st.columns([4, 1], vertical_alignment="top")
    with result_column:
        st.text(result.text)
    with score_column:
        st.caption(f"Rank {rank}")
        st.write(f"{score_label}: {score:.6f}")
        if selected_by:
            st.caption(f"Selected by {' + '.join(selected_by)}")


def _show_single_retrieval_scores(
    results: list[SearchResult],
    *,
    retriever: Literal["BM25", "Vector"],
) -> None:
    st.subheader(f"{retriever} Retriever")
    if not results:
        st.caption("No matches.")
        return

    for rank, result in enumerate(results, start=1):
        if retriever == "BM25":
            score = result.bm25_score
            score_label = "score"
        else:
            score = result.distance
            score_label = "distance"
        if score is None:
            raise RuntimeError(f"{retriever} result is missing its score.")
        _show_result_row(
            result,
            rank=rank,
            score_label=score_label.capitalize(),
            score=score,
        )


def _create_vector_retriever(index_directory: Path) -> VectorRetriever:
    vector_store = ChromaVectorStore(index_directory)
    if vector_store.count == 0:
        raise ValueError(
            "The vector index is empty. Upload and index a document first."
        )
    return VectorRetriever(LocalEmbeddings(), vector_store)


def _retrieve_selected(
    question: str,
    top_k: int,
    *,
    use_vector_search: bool,
    use_bm25_search: bool,
    index_directory: Path,
    documents_path: Path,
) -> tuple[list[SearchResult], HybridSearchResults | None]:
    if not use_vector_search and not use_bm25_search:
        raise ValueError("Select Vector search, BM25 search, or both.")

    if use_vector_search and use_bm25_search:
        hybrid_results = HybridRetriever(
            _create_vector_retriever(index_directory),
            BM25Retriever(documents_path),
        ).retrieve_with_scores(question, top_k=top_k)
        return list(hybrid_results.hybrid_results), hybrid_results

    if use_vector_search:
        results = _create_vector_retriever(index_directory).retrieve(
            question,
            top_k=top_k,
        )
        return results, None

    results = BM25Retriever(documents_path).retrieve(question, top_k=top_k)
    return results, None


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
        "Upload a document, build the local index, and ask questions grounded in its content."
    )
    st.info(
        "Email addresses and phone numbers are partially masked before indexing. "
        "Uploaded documents are kept in data/raw."
    )

    st.header("Upload and index a document")
    with st.form("upload_document_form"):
        upload_types = sorted(
            extension[1:] for extension in SUPPORTED_DOCUMENT_EXTENSIONS
        )
        uploaded_file = st.file_uploader(
            "Choose a document",
            type=upload_types,
        )
        use_ocr = st.checkbox(
            "Use OCR for PDFs without selectable text (requires Tesseract)"
        )
        upload_submitted = st.form_submit_button("Upload and index")

    if upload_submitted:
        if uploaded_file is None:
            st.error("Choose a supported document before submitting.")
        else:
            try:
                saved_path = save_uploaded_document(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    raw_directory,
                )
                with st.spinner(
                    "Processing documents and rebuilding the search index..."
                ):
                    summary = ingest_documents(
                        load_document_directory(raw_directory, ocr=use_ocr),
                        output_path=output_path,
                        index_directory=index_directory,
                        embedding_model="BAAI/bge-small-en-v1.5",
                        chunk_size=200,
                        chunk_overlap=30,
                    )
                st.success(
                    f"Saved {saved_path.name}. Indexed {summary.indexed_count} chunks."
                )
            except (csv.Error, OSError, RuntimeError, ValueError) as error:
                st.error(f"Could not index the uploaded document: {error}")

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
        st.caption(
            "Select one or both retrieval methods. Selecting both enables hybrid ranking."
        )
        use_vector_search = st.checkbox("Vector search", value=True)
        use_bm25_search = st.checkbox("BM25 search", value=True)
        question_submitted = st.form_submit_button("Ask")

    if not question_submitted:
        return
    if not use_vector_search and not use_bm25_search:
        st.error("Select Vector search, BM25 search, or both.")
        return
    if not question.strip():
        st.error("Enter a question.")
        return

    try:
        with st.spinner("Searching the documents..."):
            results, hybrid_search_results = _retrieve_selected(
                question,
                int(top_k),
                use_vector_search=use_vector_search,
                use_bm25_search=use_bm25_search,
                index_directory=index_directory,
                documents_path=output_path,
            )
        if hybrid_search_results is not None:
            st.caption("Selected search: Vector + BM25 (hybrid ranking).")
            _show_retrieval_scores(hybrid_search_results)
        elif use_vector_search:
            st.caption("Selected search: Vector.")
            _show_single_retrieval_scores(results, retriever="Vector")
        else:
            st.caption("Selected search: BM25.")
            _show_single_retrieval_scores(results, retriever="BM25")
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
