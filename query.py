"""Retrieval + generation phase of hybrid RAG.

    uv run python query.py "Which retrieval evaluator does CRAG use?"
    uv run python query.py --stages "What are reflection tokens?"   # print every stage's ranking
    uv run python query.py                                           # interactive mode

question ─┬─► dense search (top 20) ─┐
          └─► BM25 search  (top 20) ─┴─► rank fusion ─► cross-encoder re-rank ─► top 4 ─► LLM
"""

import re
import sys

from ingest import open_vector_store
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
    CHUNKS_FILE,
    GROQ_API_KEY,
    GROQ_MODEL,
    RERANK_POOL,
    TOP_K,
)

PROMPT_TEMPLATE = """You are a helpful assistant answering questions about documents.
Answer the question using ONLY the context below. If the context does not contain the answer,
say "I don't know based on the provided documents."
Cite sources inline with plain square brackets only, e.g. [1] or [2][3].

Context:
{context}

Question: {question}

Answer:"""

STAGE_TITLES = {
    "dense": "Stage 1a  dense (cosine similarity)",
    "keyword": "Stage 1b  BM25 keyword score",
    "fused": "Stage 2   reciprocal rank fusion",
    "final": "Stage 3   cross-encoder re-rank -> context for the LLM",
}


def normalize_citations(text):
    """gpt-oss models sometimes cite in their own format, e.g. 【1†L1-L4】. Rewrite that to [1]."""
    return re.sub(r"【(\d+)†[^】]*】", r"[\1]", text)


def generate(prompt, api_key=GROQ_API_KEY, model=GROQ_MODEL):
    if not api_key:
        return "(GROQ_API_KEY is not set, so only the retrieved context is shown.)"
    from langchain_groq import ChatGroq

    llm = ChatGroq(model=model, api_key=api_key, temperature=0)
    return normalize_citations(llm.invoke(prompt).content)


class HybridRag:
    def __init__(self, vector_store=None, reranker=None):
        # The models are slow to load, so the web app passes in cached instances.
        self.vector_store = vector_store or open_vector_store()
        self.reranker = reranker or Reranker()
        self.refresh()

    def refresh(self):
        """Reload the chunk texts and rebuild BM25, e.g. after new documents were indexed."""
        self.chunks = load_chunks()
        self.keyword_index = KeywordIndex(self.chunks)

    def retrieve(self, question, top_k=TOP_K):
        """Run all stages and return every intermediate ranking as [(chunk_id, score)]."""
        dense_results = dense_search(self.vector_store, question, CANDIDATES_PER_RETRIEVER)
        keyword_results = self.keyword_index.search(question, CANDIDATES_PER_RETRIEVER)
        fused_results = reciprocal_rank_fusion([dense_results, keyword_results])
        candidate_ids = [chunk_id for chunk_id, _score in fused_results[:RERANK_POOL]]
        final_results = self.reranker.rerank(question, candidate_ids, self.chunks, top_k)
        return {
            "dense": dense_results,
            "keyword": keyword_results,
            "fused": fused_results,
            "final": final_results,
        }

    def build_prompt(self, question, results):
        context_blocks = [
            f"[{number}] ({describe(self.chunks[chunk_id])})\n{self.chunks[chunk_id]['text']}"
            for number, (chunk_id, _score) in enumerate(results, start=1)
        ]
        return PROMPT_TEMPLATE.format(context="\n\n".join(context_blocks), question=question)

    def print_stage(self, title, results, limit=5):
        print(f"\n{title}")
        for rank, (chunk_id, score) in enumerate(results[:limit], start=1):
            chunk = self.chunks[chunk_id]
            preview = chunk["text"][:90].replace("\n", " ")
            print(f"  {rank}. #{chunk_id:<4} score={score:8.4f}  {describe(chunk)}: {preview}...")

    def answer(self, question, should_show_stages=False):
        stages = self.retrieve(question)
        shown_stages = STAGE_TITLES if should_show_stages else {"final": STAGE_TITLES["final"]}
        for stage, title in shown_stages.items():
            self.print_stage(title, stages[stage])
        print(f"\nAnswer ({GROQ_MODEL}):")
        print(generate(self.build_prompt(question, stages["final"])))


def main():
    arguments = sys.argv[1:]
    should_show_stages = "--stages" in arguments
    question = " ".join(argument for argument in arguments if argument != "--stages")

    if not CHUNKS_FILE.exists():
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
