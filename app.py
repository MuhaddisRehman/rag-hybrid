"""Web interface for hybrid RAG: upload documents, watch them being indexed, ask questions and see
how each retrieval stage (dense, BM25, rank fusion, cross-encoder re-ranking) ranked the chunks.

    uv run streamlit run app.py        (opens http://localhost:8501)
"""

from pathlib import Path

import streamlit as st

from download_documents import download_sample_papers, sample_paper_paths
from ingest import SUPPORTED_EXTENSIONS, index_files, indexed_sources, open_vector_store
from query import HybridRag, generate
from retrievers import Reranker, describe
from settings import (
    CANDIDATES_PER_RETRIEVER,
    DATA_DIR,
    GROQ_API_KEY,
    GROQ_MODEL,
    RERANK_POOL,
    RRF_K,
    TOP_K,
)

UPLOAD_DIR = DATA_DIR / "uploads"
EXAMPLE_QUESTIONS = [
    "Which retrieval evaluator does CRAG use?",
    "What are reflection tokens in Self-RAG?",
    "How does GraphRAG answer global questions?",
]
STAGE_TABS = {
    "final": "3 · Re-ranked (sent to LLM)",
    "fused": "2 · Rank fusion",
    "dense": "1a · Dense",
    "keyword": "1b · BM25",
}
SCORE_LABELS = {
    "final": "cross-encoder score",
    "fused": "RRF score",
    "dense": "cosine similarity",
    "keyword": "BM25 score",
}

st.set_page_config(page_title="Hybrid RAG", page_icon="🔀", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding and re-ranking models...")
def get_models():
    return open_vector_store(), Reranker()


def get_rag():
    if "rag" not in st.session_state:
        vector_store, reranker = get_models()
        st.session_state.rag = HybridRag(vector_store, reranker)
    return st.session_state.rag


def run_indexing(paths, should_replace):
    with st.status("Indexing documents...", expanded=True) as status:
        vector_store, _reranker = get_models()
        chunk_count = index_files(vector_store, paths, should_replace, log=st.write)
        if chunk_count:
            status.update(label=f"Indexed {chunk_count} chunks", state="complete", expanded=False)
        else:
            status.update(label="No text could be extracted", state="error")
    get_rag().refresh()  # rebuild BM25 over the new chunk set
    st.session_state.messages = []


def save_uploads(uploaded_files):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for uploaded_file in uploaded_files:
        path = UPLOAD_DIR / Path(uploaded_file.name).name
        path.write_bytes(uploaded_file.getbuffer())
        paths.append(path)
    return paths


def index_sample_papers():
    with st.spinner("Downloading sample papers from arXiv..."):
        download_sample_papers(log=lambda message: None)
    run_indexing(sample_paper_paths(), should_replace=True)


def render_sidebar(sources):
    with st.sidebar:
        st.header("📚 Documents")
        uploaded_files = st.file_uploader(
            "Upload your own documents",
            type=[extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            help="PDF, TXT or Markdown. Scanned PDFs without a text layer cannot be read.",
        )
        mode = st.radio(
            "What should happen to the current documents?",
            ["Add to them", "Replace them"],
            horizontal=True,
        )
        if st.button("Index uploaded files", type="primary", disabled=not uploaded_files):
            run_indexing(save_uploads(uploaded_files), should_replace=mode == "Replace them")
            st.rerun()

        with st.expander(f"In the index: {len(sources)} file(s), {sum(sources.values())} chunks"):
            for source, count in sorted(sources.items()):
                st.write(f"• {source} ({count} chunks)")
        if st.button("Reset to the 4 sample papers"):
            index_sample_papers()
            st.rerun()

        st.header("⚙️ Settings")
        api_key = GROQ_API_KEY or st.text_input(
            "Groq API key",
            type="password",
            help="Free at https://console.groq.com/keys. Kept only in this browser session.",
        )
        if GROQ_API_KEY:
            st.caption("✅ Groq API key loaded from .env")
        model = st.text_input("Groq model", value=GROQ_MODEL)
        top_k = st.slider("Chunks sent to the LLM (top-k)", 1, 10, TOP_K)

        st.header("ℹ️ How it works")
        st.markdown(
            f"1. **Dense search** (MiniLM + ChromaDB) and **BM25 keyword search** each propose "
            f"{CANDIDATES_PER_RETRIEVER} chunks.\n"
            f"2. **Reciprocal Rank Fusion** merges the two lists: score = Σ 1/({RRF_K} + rank).\n"
            f"3. A **cross-encoder** reads the question and each of the top {RERANK_POOL} fused "
            "chunks together and re-scores them.\n"
            "4. The best top-k chunks go to the LLM, which answers only from them and cites [n]."
        )
    return api_key, model, top_k


def stage_rows(rag, results, score_label, limit=10):
    return [
        {
            "rank": rank,
            "chunk": f"#{chunk_id}",
            score_label: round(score, 4),
            "source": describe(rag.chunks[chunk_id]),
            "text": rag.chunks[chunk_id]["text"][:160].replace("\n", " "),
        }
        for rank, (chunk_id, score) in enumerate(results[:limit], start=1)
    ]


def rank_journey_rows(rag, stages):
    """For each chunk sent to the LLM: where did each stage rank it? '-' = not in that list."""
    rank_maps = {
        stage: {chunk_id: rank for rank, (chunk_id, _score) in enumerate(stages[stage], start=1)}
        for stage in ("dense", "keyword", "fused")
    }
    return [
        {
            "final rank": final_rank,
            "chunk": f"#{chunk_id}",
            "source": describe(rag.chunks[chunk_id]),
            "dense rank": rank_maps["dense"].get(chunk_id, "-"),
            "BM25 rank": rank_maps["keyword"].get(chunk_id, "-"),
            "fusion rank": rank_maps["fused"].get(chunk_id, "-"),
        }
        for final_rank, (chunk_id, _score) in enumerate(stages["final"], start=1)
    ]


def render_retrieval(details):
    with st.expander("🔎 How the context was retrieved - every stage"):
        st.markdown("**Rank journey** of the chunks sent to the LLM (`-` = not found by that stage)")
        st.dataframe(details["journey"], hide_index=True, width="stretch")
        tabs = st.tabs(list(STAGE_TABS.values()))
        for tab, stage in zip(tabs, STAGE_TABS):
            with tab:
                if details["stages"][stage]:
                    st.dataframe(details["stages"][stage], hide_index=True, width="stretch")
                else:
                    st.caption("No results at this stage (e.g. no query word occurs in any chunk).")
        st.markdown("**Full text of the chunks sent to the LLM**")
        for number, chunk in enumerate(details["context"], start=1):
            st.markdown(f"**[{number}] {chunk['source']}**")
            st.caption(chunk["text"])


def answer_question(question, api_key, model, top_k):
    rag = get_rag()
    stages = rag.retrieve(question, top_k)
    details = {
        "journey": rank_journey_rows(rag, stages),
        "stages": {
            stage: stage_rows(rag, stages[stage], SCORE_LABELS[stage]) for stage in STAGE_TABS
        },
        "context": [
            {"source": describe(rag.chunks[chunk_id]), "text": rag.chunks[chunk_id]["text"]}
            for chunk_id, _score in stages["final"]
        ],
    }
    try:
        answer = generate(rag.build_prompt(question, stages["final"]), api_key=api_key, model=model)
    except Exception as error:  # show API problems (bad key, unknown model) in the page
        answer = f"⚠️ The LLM call failed: {error}"
    return {"role": "assistant", "content": answer, "details": details}


def queue_question(question):
    st.session_state.pending_question = question


def main():
    st.session_state.setdefault("messages", [])
    sources = indexed_sources()
    api_key, model, top_k = render_sidebar(sources)

    st.title("🔀 Hybrid RAG")
    st.caption(
        "BM25 + dense retrieval, reciprocal rank fusion and cross-encoder re-ranking, with a Groq "
        "LLM. Ask about the indexed documents, or upload your own in the sidebar."
    )

    if not sources:
        st.info("The index is empty. Load the sample papers or upload your own documents.")
        if st.button("Download and index the 4 sample papers", type="primary"):
            index_sample_papers()
            st.rerun()
        return

    # The click is stored by a callback, which runs before the page is redrawn. A plain
    # `if st.button(...)` loses the click whenever the button is not drawn again on the re-run.
    st.write("Try an example question:")
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, example in zip(columns, EXAMPLE_QUESTIONS):
        column.button(example, width="stretch", on_click=queue_question, args=(example,))

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("details"):
                render_retrieval(message["details"])

    question = st.chat_input("Ask a question about the documents") or st.session_state.pop(
        "pending_question", None
    )
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching, fusing, re-ranking and generating..."):
                reply = answer_question(question, api_key, model, top_k)
            st.markdown(reply["content"])
            render_retrieval(reply["details"])
        st.session_state.messages.append(reply)


main()
