"""Indexing phase: load PDFs -> chunk -> build TWO indexes over the same chunks:
  1. a dense vector index (Chroma, sentence-transformer embeddings), for meaning-based search;
  2. a sparse keyword index (BM25), built at query time from chunks.json, for exact-term search.

    uv run python ingest.py
"""

import json
import shutil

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
    DATA_DIR,
    get_embeddings,
)


def load_documents():
    pdf_paths = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit("No PDFs in data/. Run ./download_documents.sh first.")
    pages = []
    for pdf_path in pdf_paths:
        file_pages = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": str(pdf_path), "page": page_number},
            )
            for page_number, page in enumerate(PdfReader(pdf_path).pages)
        ]
        print(f"  loaded {pdf_path.name}: {len(file_pages)} pages")
        pages.extend(file_pages)
    return pages


def split_documents(pages):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)
    for chunk_index, chunk in enumerate(chunks):
        # A stable id lets the two retrievers refer to the same chunk, which rank fusion needs.
        chunk.metadata["chunk_id"] = chunk_index
    return chunks


def build_dense_index(chunks):
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        ids=[str(chunk.metadata["chunk_id"]) for chunk in chunks],
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def save_chunks_for_keyword_index(chunks):
    records = [
        {
            "chunk_id": chunk.metadata["chunk_id"],
            "source": chunk.metadata["source"],
            "page": chunk.metadata.get("page", 0),
            "text": chunk.page_content,
        }
        for chunk in chunks
    ]
    CHUNKS_FILE.write_text(json.dumps(records, ensure_ascii=False))


def main():
    print("1. Loading documents")
    pages = load_documents()
    print(f"   -> {len(pages)} pages in total")

    print(f"2. Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks = split_documents(pages)
    print(f"   -> {len(chunks)} chunks")

    print("3a. Dense index: embedding chunks into Chroma")
    vector_store = build_dense_index(chunks)
    print(f"    -> {vector_store._collection.count()} vectors in {CHROMA_DIR.name}/")

    print("3b. Keyword index: saving chunk texts for BM25")
    save_chunks_for_keyword_index(chunks)
    print(f"    -> {len(chunks)} chunks in {CHUNKS_FILE.name}")


if __name__ == "__main__":
    main()
