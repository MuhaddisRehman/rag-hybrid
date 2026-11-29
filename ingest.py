"""Indexing phase: load documents -> chunk -> build TWO indexes over the same chunks:
  1. a dense vector index (Chroma, sentence-transformer embeddings), for meaning-based search;
  2. a sparse keyword index (BM25), built at query time from chunks.json, for exact-term search.

Command line (indexes the four sample papers):
    uv run python ingest.py
The web app (app.py) reuses the same functions for uploaded files.
"""

import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from settings import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_FILE,
    COLLECTION_NAME,
    get_embeddings,
)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_file(path):
    """One Document per PDF page (or one per text file), with {"source", "page"} metadata."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": path.name, "page": page_number},
            )
            for page_number, page in enumerate(PdfReader(path).pages)
        ]
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": path.name, "page": 0})]


def split_documents(pages, first_chunk_id=0):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = [chunk for chunk in splitter.split_documents(pages) if chunk.page_content.strip()]
    for offset, chunk in enumerate(chunks):
        # A stable id lets the two retrievers refer to the same chunk, which rank fusion needs.
        chunk.metadata["chunk_id"] = first_chunk_id + offset
    return chunks


def open_vector_store():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_chunk_store():
    """The chunk texts and metadata that the BM25 keyword index is built from."""
    return json.loads(CHUNKS_FILE.read_text()) if CHUNKS_FILE.exists() else []


def indexed_sources():
    """{file name: number of chunks} for everything currently in the index."""
    counts = {}
    for record in load_chunk_store():
        counts[record["source"]] = counts.get(record["source"], 0) + 1
    return counts


def index_files(vector_store, paths, should_replace, log=print):
    """Load, chunk and add the files to BOTH indexes. should_replace=True empties them first."""
    records = [] if should_replace else load_chunk_store()
    if should_replace:
        vector_store.reset_collection()
    first_chunk_id = max((record["chunk_id"] for record in records), default=-1) + 1

    log("1. Loading documents")
    pages = []
    for path in paths:
        file_pages = load_file(path)
        log(f"   loaded {Path(path).name}: {len(file_pages)} page(s)")
        pages.extend(file_pages)

    log(f"2. Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks = split_documents(pages, first_chunk_id)
    log(f"   -> {len(chunks)} chunks")
    if not chunks:
        log("   no text found (a scanned PDF without a text layer?) - nothing indexed")
        return 0

    log("3a. Dense index: embedding chunks into Chroma")
    vector_store.add_documents(chunks, ids=[str(chunk.metadata["chunk_id"]) for chunk in chunks])
    log(f"    -> {vector_store._collection.count()} vectors in Chroma")

    log("3b. Keyword index: saving chunk texts for BM25")
    records.extend(
        {
            "chunk_id": chunk.metadata["chunk_id"],
            "source": chunk.metadata["source"],
            "page": chunk.metadata["page"],
            "text": chunk.page_content,
        }
        for chunk in chunks
    )
    CHUNKS_FILE.write_text(json.dumps(records, ensure_ascii=False))
    log(f"    -> {len(records)} chunks in {CHUNKS_FILE.name}")
    return len(chunks)


def main():
    from download_documents import download_sample_papers, sample_paper_paths

    download_sample_papers()
    index_files(open_vector_store(), sample_paper_paths(), should_replace=True)


if __name__ == "__main__":
    main()
