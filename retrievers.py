"""The three retrieval stages of hybrid RAG.

Stage 1  two independent retrievers, each returns a ranked list of chunk ids:
         - dense_search: cosine similarity of sentence-transformer embeddings (meaning)
         - KeywordIndex.search: BM25 over word tokens (exact terms, names, acronyms, numbers)
Stage 2  reciprocal_rank_fusion merges the two lists into one ranking
Stage 3  rerank: a cross-encoder scores each (question, chunk) pair and keeps the best TOP_K
"""

import json
import re

from rank_bm25 import BM25Okapi

from settings import CHUNKS_FILE, RERANKER_MODEL, RRF_K, load_cached_first

STOPWORDS = set(
    "a an the and or of to in on for with by from is are was were be been this that these those "
    "it its as at which what how why when who does do did can could than then there their".split()
)


def tokenize(text):
    """Lower-case word tokens; keeps hyphenated terms such as 'self-rag' together."""
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def load_chunks():
    records = json.loads(CHUNKS_FILE.read_text()) if CHUNKS_FILE.exists() else []
    return {record["chunk_id"]: record for record in records}


class KeywordIndex:
    """BM25 (Robertson & Zaragoza, 2009): scores a chunk higher when it contains the query terms
    often (term frequency, with saturation) and when those terms are rare in the whole collection
    (inverse document frequency), normalised by chunk length."""

    def __init__(self, chunks):
        self.chunk_ids = list(chunks)
        corpus = [tokenize(chunks[chunk_id]["text"]) for chunk_id in self.chunk_ids]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, question, limit):
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk_id, float(score)) for chunk_id, score in ranked[:limit] if score > 0]


def dense_search(vector_store, question, limit):
    results = vector_store.similarity_search_with_relevance_scores(question, k=limit)
    return [(document.metadata["chunk_id"], score) for document, score in results]


def reciprocal_rank_fusion(ranked_lists, rrf_k=RRF_K):
    """RRF (Cormack et al., 2009): score(chunk) = sum over lists of 1 / (rrf_k + rank).
    It uses only ranks, not raw scores, so BM25 scores (unbounded) and cosine similarities (0..1)
    can be combined without any normalisation. A chunk ranked well by BOTH retrievers wins."""
    fused_scores = {}
    for ranked_list in ranked_lists:
        for rank, (chunk_id, _score) in enumerate(ranked_list, start=1):
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)


class Reranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder

        self.model = load_cached_first(
            lambda local_files_only: CrossEncoder(RERANKER_MODEL, local_files_only=local_files_only)
        )

    def rerank(self, question, candidate_ids, chunks, limit):
        if not candidate_ids:
            return []
        pairs = [(question, chunks[chunk_id]["text"]) for chunk_id in candidate_ids]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidate_ids, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk_id, float(score)) for chunk_id, score in ranked[:limit]]


def describe(chunk):
    return f"{chunk['source']} p.{chunk['page'] + 1}"
