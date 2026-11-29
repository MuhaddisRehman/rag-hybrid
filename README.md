# rag-hybrid: Hybrid retrieval RAG (BM25 + dense, rank fusion, cross-encoder re-ranking)

CS591 Tools and Techniques for Data Science, Homework 4, Task 2 (implementation 2 of 2).
Muhaddis Rehman (MSCS26002), Information Technology University, Lahore.

This repository implements an **advanced RAG** pipeline (Gao et al., 2023) with a *hybrid* retriever.
Two retrievers with different strengths search the same chunks, their rankings are merged with
**Reciprocal Rank Fusion**, and a **cross-encoder** re-ranks the merged candidates before the best four go
to the LLM. It uses the same documents as the first implementation,
[rag-naive](https://github.com/MuhaddisRehman/rag-naive), so the two approaches can be compared on the same
questions.

## Quick start: web app

```bash
git clone https://github.com/MuhaddisRehman/rag-hybrid.git
cd rag-hybrid
uv run streamlit run app.py        # or double-click start.bat (Windows) / run ./start.sh
```

The browser opens at <http://localhost:8501>. On first start, click **Download and index the 4 sample
papers**, paste a free [Groq API key](https://console.groq.com/keys) in the sidebar (or put it in
`.env`), and ask a question. In the app you can:

- **Upload your own PDF, TXT or Markdown files** in the sidebar and either add them to the current
  documents or replace them. Both indexes (Chroma vectors and the BM25 chunk store) are updated, and
  each step is shown live.
- **Chat** with the documents. Every answer cites its sources as `[n]`. Under each answer, an expander
  shows **how the context was retrieved**:
  - a **rank journey** table: for every chunk sent to the LLM, its rank in dense search, BM25, rank
    fusion and the final re-ranking (`-` = that stage did not find it);
  - one tab per stage with that stage's top 10 and its scores;
  - the full text of the chunks the LLM saw.
- Change the model and the number of chunks sent to the LLM (top-k) in the sidebar.

`start.bat` / `start.sh` use [uv](https://docs.astral.sh/uv/) when it is installed and otherwise create
a virtual environment with pip from `requirements.txt` on the first run.

## Approach

```
                     ┌─► dense search: MiniLM embeddings + Chroma, top 20 ─┐
question ────────────┤                                                     ├─► RRF fusion ─► cross-encoder ─► top 4 ─► Groq LLM
                     └─► keyword search: BM25 over word tokens, top 20 ────┘   (ranks only)   re-rank (top 20)        answer + [n]
```

**Indexing (`ingest.py`).** The PDFs are loaded page by page and split into 500-character chunks (50
overlap). Each chunk gets a stable `chunk_id`. Two indexes are then built from the *same* chunks:
- a **dense index**: `all-MiniLM-L6-v2` embeddings stored in ChromaDB, with the chunk id as the Chroma id;
- a **sparse keyword index**: the chunk texts are saved to `chunks.json`, and `BM25Okapi` is built from
  them when `query.py` starts. This takes well under a second for a few thousand chunks.

**Retrieval (`retrievers.py`)** runs in three stages:

| Stage | Method | Why |
|---|---|---|
| 1a | **Dense search.** Cosine similarity between the question and chunk embeddings. | Finds paraphrases and chunks that are similar in *meaning*. |
| 1b | **BM25 keyword search** (Robertson & Zaragoza, 2009). Term frequency × inverse document frequency, normalised by chunk length. | Finds *exact* rare terms that embeddings blur: method names (`CRAG`, `RAG-Token`), acronyms, numbers. |
| 2 | **Reciprocal Rank Fusion** (Cormack et al., 2009): `score = Σ 1 / (60 + rank)` over both lists. | Uses ranks only, so unbounded BM25 scores and 0–1 cosine scores need no normalisation. Chunks ranked well by *both* retrievers rise to the top. |
| 3 | **Cross-encoder re-ranking** with `cross-encoder/ms-marco-MiniLM-L-6-v2` (Nogueira & Cho, 2019). | It reads the question and the chunk *together* and scores relevance directly. This is more accurate than comparing two separate vectors, but too slow for the whole collection, so it runs only on the 20 fused candidates. |

**Generation (`query.py`).** The top 4 re-ranked chunks are numbered and put into the same grounded prompt
as in rag-naive: answer only from the context, cite as `[n]`, say "I don't know" otherwise. The prompt is
sent to Groq with temperature 0. Run with `--stages` to print the ranking after every stage and see how
fusion and re-ranking change the order.

## How it differs from rag-naive

| | rag-naive | rag-hybrid |
|---|---|---|
| Retrievers | dense only | dense + BM25 |
| Merging | none | Reciprocal Rank Fusion |
| Second stage | none | cross-encoder re-ranker |
| Strong on | paraphrased questions | paraphrases **and** exact terms, names, numbers |
| Cost per query | 1 embedding + vector search | + BM25 + 20 cross-encoder passes (~1 s on CPU) |

## Document collection

The same four arXiv papers on RAG, downloaded by `download_documents.py` into `data/`. They are not
committed to the repository.

| File | Paper |
|---|---|
| `lewis2020-rag.pdf` | Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, arXiv:2005.11401 |
| `asai2023-self-rag.pdf` | Asai et al. (2023), *Self-RAG*, arXiv:2310.11511 |
| `yan2024-corrective-rag.pdf` | Yan et al. (2024), *Corrective Retrieval Augmented Generation*, arXiv:2401.15884 |
| `edge2024-graphrag.pdf` | Edge et al. (2024), *From Local to Global: A Graph RAG Approach*, arXiv:2404.16130 |

## Dependencies

Python 3.12 and [uv](https://docs.astral.sh/uv/). The packages are pinned in `uv.lock`:
`streamlit` (web app), `langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-huggingface`,
`langchain-groq`, `pypdf`, `sentence-transformers` (embeddings and cross-encoder), `rank-bm25`,
`torch` (CPU build), `python-dotenv`.

## Setup

```bash
git clone https://github.com/MuhaddisRehman/rag-hybrid.git
cd rag-hybrid
uv sync                         # creates .venv and installs the locked dependencies
cp .env.example .env            # then put your key in GROQ_API_KEY= (.env.local also works)
uv run python download_documents.py   # fetches the 4 PDFs into data/
```

A free Groq API key is available at <https://console.groq.com/keys>. Without a key, `query.py` still runs
all three retrieval stages and prints the chunks it selected.

Without uv: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

## Running from the command line

```bash
uv run python ingest.py                                    # download + build both indexes
uv run python query.py "Which retrieval evaluator does CRAG use?"
uv run python query.py --stages "What are reflection tokens in Self-RAG?"
uv run python query.py                                     # interactive mode, shows every stage
```

## Example run

```text
$ uv run python query.py --stages "Which retrieval evaluator does CRAG use?"
Stage 1a  dense (cosine similarity)
  1. #448  score=  0.7120  yan2024-corrective-rag.pdf p.5: that the efficacy of CRAG was easily affected by the accuracy of the retrieval evaluator. ...
  2. #492  score=  0.6843  yan2024-corrective-rag.pdf p.10: tasks. While we primarily proposed to improve the RAG framework from a corrective perspect...
  3. #491  score=  0.6677  yan2024-corrective-rag.pdf p.10: retrieval evaluator is to estimate and trigger three knowledge retrieval actions discrimin...
  4. #483  score=  0.6331  yan2024-corrective-rag.pdf p.9: CRAG on the PopQA dataset. It can be seen that the generation performance of Self-RAG and ...
  5. #482  score=  0.6222  yan2024-corrective-rag.pdf p.9: Self-CRAG 49.0 61.8 Self-RAG 29.0 54.9 Self-RAG w. web 24.9 57.9 Table 5: Comparison resul...

Stage 1b  BM25 keyword score
  1. #448  score= 10.0315  yan2024-corrective-rag.pdf p.5: that the efficacy of CRAG was easily affected by the accuracy of the retrieval evaluator. ...
  2. #492  score=  9.5071  yan2024-corrective-rag.pdf p.10: tasks. While we primarily proposed to improve the RAG framework from a corrective perspect...
  3. #404  score=  8.9595  yan2024-corrective-rag.pdf p.1: Generation (CRAG) to improve the robustness of generation. Specifically, a lightweight ret...
  4. #429  score=  8.7201  yan2024-corrective-rag.pdf p.3: 4 CRAG 4.1 Overview of Model Inference Figure 2 and Algorithm 1 present an overview of CRA...
  5. #479  score=  8.5977  yan2024-corrective-rag.pdf p.9: 5.5 Accuracy of the Retrieval Evaluator The quality of the retrieval evaluator significant...

Stage 2   reciprocal rank fusion
  1. #448  score=  0.0328  yan2024-corrective-rag.pdf p.5: that the efficacy of CRAG was easily affected by the accuracy of the retrieval evaluator. ...
  2. #492  score=  0.0323  yan2024-corrective-rag.pdf p.10: tasks. While we primarily proposed to improve the RAG framework from a corrective perspect...
  3. #491  score=  0.0308  yan2024-corrective-rag.pdf p.10: retrieval evaluator is to estimate and trigger three knowledge retrieval actions discrimin...
  4. #404  score=  0.0308  yan2024-corrective-rag.pdf p.1: Generation (CRAG) to improve the robustness of generation. Specifically, a lightweight ret...
  5. #429  score=  0.0299  yan2024-corrective-rag.pdf p.3: 4 CRAG 4.1 Overview of Model Inference Figure 2 and Algorithm 1 present an overview of CRA...

Stage 3   cross-encoder re-rank -> context for the LLM
  1. #404  score=  7.3997  yan2024-corrective-rag.pdf p.1: Generation (CRAG) to improve the robustness of generation. Specifically, a lightweight ret...
  2. #491  score=  6.9240  yan2024-corrective-rag.pdf p.10: retrieval evaluator is to estimate and trigger three knowledge retrieval actions discrimin...
  3. #413  score=  6.5280  yan2024-corrective-rag.pdf p.2: Generation (CRAG) is proposed to self-correct the results of retriever and improve the uti...
  4. #434  score=  6.0478  yan2024-corrective-rag.pdf p.4: Correction Generation Correct Ambiguous Incorrect x kin+ x kin+ Generator kex+ x kex+ Figu...

Answer (openai/gpt-oss-120b):
CRAG employs a lightweight retrieval evaluator that is built on a T5‑large model (Raffel et al.) to assess the relevance of the retrieved documents and estimate a confidence degree for triggering different retrieval actions[4].
```

Chunk #404 is the abstract sentence that actually answers the question ("a lightweight retrieval
evaluator is designed to assess the overall quality of retrieved documents"). Dense search alone does not
rank it in its top 5; BM25 finds it at rank 3 through the exact terms; fusion keeps it in the candidate
pool; and the cross-encoder, reading question and chunk together, moves it to rank 1.

## Project structure

```
rag-hybrid/
├── app.py                # Streamlit web app: upload, index, chat, inspect retrieval
├── download_documents.py # fetches the sample document collection
├── start.bat / start.sh  # one-click start (installs on first run)
├── settings.py             # paths, chunk size, models, candidate counts, RRF constant
├── ingest.py               # indexing: load -> chunk -> dense index + keyword index
├── retrievers.py           # BM25, dense search, reciprocal rank fusion, cross-encoder re-ranker
├── query.py                # pipeline + generation, --stages for inspection
├── pyproject.toml / uv.lock / requirements.txt
└── .env.example            # GROQ_API_KEY, GROQ_MODEL
```

## References

- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.
- Gao, Y., et al. (2023). Retrieval-augmented generation for large language models: A survey. arXiv:2312.10997.
- Nogueira, R., & Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 3(4).
