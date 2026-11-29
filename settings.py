"""Shared settings for the hybrid RAG pipeline (used by ingest.py, retrievers.py and query.py)."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent

# Values in .env.local (git-ignored) win over .env; real environment variables win over both.
load_dotenv(PROJECT_DIR / ".env.local")
load_dotenv(PROJECT_DIR / ".env")

DATA_DIR = PROJECT_DIR / "data"
CHROMA_DIR = PROJECT_DIR / "chroma_db"
CHUNKS_FILE = PROJECT_DIR / "chunks.json"  # chunk texts for the BM25 keyword index
COLLECTION_NAME = "rag_papers"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# A cross-encoder reads (question, chunk) together and outputs one relevance score. It is slower
# than comparing two precomputed vectors, so it is used only on the short fused candidate list.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATES_PER_RETRIEVER = 20  # stage 1: each retriever proposes this many chunks
RRF_K = 60  # constant from Cormack et al. (2009); dampens the weight of the very top ranks
RERANK_POOL = 20  # stage 2: fused candidates passed to the cross-encoder
TOP_K = 4  # stage 3: chunks finally given to the LLM

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def load_cached_first(load_model):
    """Load a Hugging Face model from the local cache, and download it only if it is not cached.
    Without local_files_only, every start first asks huggingface.co for updates, which can hang
    for minutes on a slow or offline connection."""
    try:
        return load_model(local_files_only=True)
    except (OSError, ValueError):  # not in the cache yet
        return load_model(local_files_only=False)


def get_embeddings():
    """Return the embedding model. The same model must be used for indexing and for queries."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return load_cached_first(
        lambda local_files_only: HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"local_files_only": local_files_only},
            encode_kwargs={"normalize_embeddings": True},  # unit vectors -> cosine similarity
        )
    )
