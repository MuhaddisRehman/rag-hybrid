"""Retrieval + generation phase of hybrid RAG.

    uv run python query.py "Which retrieval evaluator does CRAG use?"
    uv run python query.py --stages "What are reflection tokens?"   # print every stage's ranking
    uv run python query.py                                           # interactive mode

question ─┬─► dense search (top 20) ─┐
          └─► BM25 search  (top 20) ─┴─► reciprocal rank fusion ─► cross-encoder re-rank ─► top 4 ─► LLM
"""

import re
import sys

from langchain_chroma import Chroma

from retrievers import (
    KeywordIndex,
    Reranker,
    dense_search,
    describe,
    load_chunks,
    reciprocal_rank_fusion,
)
from settings import (
    CANDIDATES_PER_RETRIEVER,
    CHROMA_DIR,
    COLLECTION_NAME,
    GROQ_API_KEY,
    GROQ_MODEL,
    RERANK_POOL,
    TOP_K,
    get_embeddings,
)

PROMPT_TEMPLATE = """You are a helpful assistant answering questions about research papers.
Answer the question using ONLY the context below. If the context does not contain the answer,
say "I don't know based on the provided documents."
Cite sources inline with plain square brackets only, e.g. [1] or [2][3].

Context:
{context}

Question: {question}

Answer:"""


def normalize_citations(text):
    """gpt-oss models sometimes cite in their own format, e.g. 【1†L1-L4】. Rewrite that to [1]."""
    return re.sub(r"【(\d+)†[^】]*】", r"[\1]", text)


class HybridRag:
    def __init__(self):
        self.chunks = load_chunks()
        self.keyword_index = KeywordIndex(self.chunks)
        self.vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=str(CHROMA_DIR),
        )
        self.reranker = Reranker()

    def retrieve(self, question, should_show_stages=False):
        dense_results = dense_search(self.vector_store, question, CANDIDATES_PER_RETRIEVER)
        keyword_results = self.keyword_index.search(question, CANDIDATES_PER_RETRIEVER)
        fused_results = reciprocal_rank_fusion([dense_results, keyword_results])
        candidate_ids = [chunk_id for chunk_id, _score in fused_results[:RERANK_POOL]]
        final_results = self.reranker.rerank(question, candidate_ids, self.chunks, TOP_K)

        if should_show_stages:
            self.print_stage("Stage 1a  dense (cosine similarity)", dense_results)
            self.print_stage("Stage 1b  BM25 keyword score", keyword_results)
            self.print_stage("Stage 2   reciprocal rank fusion", fused_results)
        self.print_stage("Stage 3   cross-encoder re-rank -> context for the LLM", final_results)
        return final_results

    def print_stage(self, title, results, limit=5):
        print(f"\n{title}")
        for rank, (chunk_id, score) in enumerate(results[:limit], start=1):
            chunk = self.chunks[chunk_id]
            preview = chunk["text"][:90].replace("\n", " ")
            print(f"  {rank}. #{chunk_id:<4} score={score:8.4f}  {describe(chunk)}: {preview}...")

    def build_prompt(self, question, results):
        context_blocks = [
            f"[{number}] ({describe(self.chunks[chunk_id])})\n{self.chunks[chunk_id]['text']}"
            for number, (chunk_id, _score) in enumerate(results, start=1)
        ]
        return PROMPT_TEMPLATE.format(context="\n\n".join(context_blocks), question=question)

    def answer(self, question, should_show_stages=False):
        results = self.retrieve(question, should_show_stages)
        print(f"\nAnswer ({GROQ_MODEL}):")
        if not GROQ_API_KEY:
            print("(GROQ_API_KEY is not set, so only the retrieved context is shown above.)")
            return
        from langchain_groq import ChatGroq

        llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)
        print(normalize_citations(llm.invoke(self.build_prompt(question, results)).content))


def main():
    arguments = sys.argv[1:]
    should_show_stages = "--stages" in arguments
    question = " ".join(argument for argument in arguments if argument != "--stages")

    if not CHROMA_DIR.exists():
        raise SystemExit("No index found. Run: uv run python ingest.py")
    rag = HybridRag()
    if question:
        rag.answer(question, should_show_stages)
        return
    print("Hybrid RAG - ask a question (empty line to quit)")
    while question := input("\n> ").strip():
        rag.answer(question, should_show_stages=True)


if __name__ == "__main__":
    main()
