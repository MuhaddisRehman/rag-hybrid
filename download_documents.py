"""Downloads the sample document collection: four arXiv papers on Retrieval-Augmented Generation.

The PDFs are not committed to the repository. Run once before ingest.py (the web app can also do it):
    uv run python download_documents.py
"""

import urllib.request

from settings import DATA_DIR

SAMPLE_PAPERS = {
    "2005.11401": "lewis2020-rag",
    "2310.11511": "asai2023-self-rag",
    "2401.15884": "yan2024-corrective-rag",
    "2404.16130": "edge2024-graphrag",
}


def download_sample_papers(log=print):
    DATA_DIR.mkdir(exist_ok=True)
    for arxiv_id, name in SAMPLE_PAPERS.items():
        target = DATA_DIR / f"{name}.pdf"
        if target.exists():
            log(f"exists: {target.name}")
            continue
        log(f"downloading arXiv:{arxiv_id} -> {target.name}")
        request = urllib.request.Request(
            f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "rag-demo"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())


def sample_paper_paths():
    return [DATA_DIR / f"{name}.pdf" for name in SAMPLE_PAPERS.values()]


if __name__ == "__main__":
    download_sample_papers()
