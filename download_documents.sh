#!/usr/bin/env bash
# Downloads the document collection: four arXiv papers on Retrieval-Augmented Generation.
# The PDFs are not committed to the repository; run this once before ingest.py.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
declare -A papers=(
    [2005.11401]="lewis2020-rag"
    [2310.11511]="asai2023-self-rag"
    [2401.15884]="yan2024-corrective-rag"
    [2404.16130]="edge2024-graphrag"
)
for arxiv_id in "${!papers[@]}"; do
    target="data/${papers[$arxiv_id]}.pdf"
    [[ -f "$target" ]] && { echo "exists: $target"; continue; }
    echo "downloading arXiv:$arxiv_id -> $target"
    curl -sSL --fail -o "$target" "https://arxiv.org/pdf/$arxiv_id"
done
