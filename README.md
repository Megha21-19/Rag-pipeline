# CrocCRM RAG Pipeline
### Production-Grade Retrieval-Augmented Generation System
**An end-to-end AI Engineer project** — document ingestion, dense + lexical retrieval, Claude-powered generation, and a full evaluation framework.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     RAG PIPELINE ARCHITECTURE                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  INGESTION LAYER                                                │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │ DocumentLoader│→  │ TextCleaner  │→  │ ChunkingEngine   │  │
│  │ (.txt, .pdf) │    │ (normalize)  │    │ 4 strategies:    │  │
│  └─────────────┘    └──────────────┘    │ • Fixed-Size     │  │
│                                          │ • Sentence       │  │
│                                          │ • Paragraph      │  │
│                                          │ • Recursive ✓    │  │
│                                          └──────────────────┘  │
│                              │                                  │
│                              ▼                                  │
│  INDEXING LAYER                                                 │
│  ┌──────────────────────┐    ┌───────────────────────────────┐ │
│  │ EmbeddingEngine      │    │ FAISS VectorStore             │ │
│  │ TF-IDF + LSA (SVD)  │→  │ IndexFlatIP (cosine)          │ │
│  │ (swap for ST/BGE)    │    │ Save/Load support             │ │
│  └──────────────────────┘    └───────────────────────────────┘ │
│                                                                 │
│  RETRIEVAL LAYER                                                │
│  ┌────────────────────────────────────────────────────────┐    │
│  │ HybridRetriever                                        │    │
│  │  Dense Score (α=0.7) + BM25 Score (1-α=0.3)           │    │
│  │  → Score Fusion → Optional MMR Reranking               │    │
│  └────────────────────────────────────────────────────────┘    │
│                              │                                  │
│                              ▼                                  │
│  GENERATION LAYER                                               │
│  ┌────────────────┐    ┌─────────────────┐    ┌─────────────┐ │
│  │ QueryRewriter  │→  │ PromptBuilder   │→  │ Claude API  │ │
│  │ (clarify short  │    │ (context budget) │    │ (Sonnet 4)  │ │
│  │  queries)       │    │ (citations)      │    │ + retry     │ │
│  └────────────────┘    └─────────────────┘    └─────────────┘ │
│                                                                 │
│  EVALUATION LAYER                                               │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ RetrievalEvaluator  │  GenerationEvaluator               │  │
│  │ • Precision@K       │  • ROUGE-1/2/L                     │  │
│  │ • Recall@K          │  • Token Overlap                   │  │
│  │ • MRR               │  • Faithfulness (heuristic)        │  │
│  │ • NDCG@K            │  • Answer Length                   │  │
│  │ • Hit Rate          │                                    │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
rag_project/
├── data/
│   ├── documents/              ← Source documents (your corpus)
│   │   ├── company_handbook.txt
│   │   ├── technical_architecture.txt
│   │   ├── product_faq.txt
│   │   └── security_policy.txt
│   └── index/                  ← Persisted FAISS index (auto-created)
├── src/
│   ├── ingestion/
│   │   └── chunker.py          ← Document loading + 4 chunking strategies
│   ├── retrieval/
│   │   └── vector_store.py     ← BM25 + TF-IDF/LSA + FAISS hybrid retriever
│   ├── generation/
│   │   └── generator.py        ← Claude API integration, prompt building
│   └── evaluation/
│       └── evaluator.py        ← 12-case test dataset + full metric suite
├── tests/
│   ├── unit/
│   │   └── test_components.py  ← 41 unit tests (no API key needed)
│   └── integration/
│       └── test_pipeline.py    ← 21 integration tests
├── main.py                     ← CLI orchestrator
└── README.md
```

---

## Concepts Implemented

### Chunking Strategies
| Strategy | Description | Best For |
|---|---|---|
| **Fixed-Size** | Token window with configurable overlap | Uniform distribution |
| **Sentence** | Group complete sentences up to token budget | Conversational text |
| **Paragraph** | Preserve paragraph breaks; split only when oversized | FAQs, policies |
| **Recursive** | Hierarchical: try sections → paragraphs → sentences → words | **Default — most robust** |

### Retrieval: Hybrid Dense + Sparse
- **Dense (TF-IDF + LSA)**: Captures semantic similarity beyond exact keywords
- **BM25**: Exact keyword matching — great for product names, acronyms, numbers
- **Fusion**: `score = α × dense_norm + (1-α) × bm25_norm` (α=0.7 default)
- **MMR**: Maximum Marginal Relevance reranking for result diversity

### Evaluation Metrics
| Metric | Layer | What It Measures |
|---|---|---|
| **Precision@K** | Retrieval | % of top-K results that are relevant |
| **Recall@K** | Retrieval | % of relevant docs found in top-K |
| **MRR** | Retrieval | Position of first relevant result |
| **NDCG@K** | Retrieval | Ranking quality (rewards top positions) |
| **Hit Rate** | Retrieval | Did any relevant doc appear? |
| **ROUGE-1/2/L** | Generation | N-gram overlap with reference answer |
| **Faithfulness** | Generation | Did answer stay within the context? |

---

## Setup

```bash
# 1. Install dependencies
pip install anthropic faiss-cpu scikit-learn numpy rouge-score pytest tiktoken rich

# 2. Set your API key
export ANTHROPIC_API_KEY="your-key-here"

# 3. Add your documents
cp your_docs/*.txt data/documents/
```

---

## Usage

```bash
# Build the vector index
python main.py build

# Interactive Q&A session
python main.py query

# Run a curated demo
python main.py demo

# Full evaluation suite (12 test cases, all metrics)
python main.py eval

# Compare all 4 chunking strategies
python main.py compare

# Force rebuild index
python main.py demo --rebuild
```

---

## Running Tests

```bash
# Unit tests only (no API key required)
pytest tests/unit/ -v

# Integration tests — retrieval only (no API key)
pytest tests/integration/ -k "not Generation" -v

# Full test suite (requires ANTHROPIC_API_KEY)
pytest tests/ -v

# Quick check
pytest tests/ -k "not Generation" -v
# Expected: 55 passed
```

---

## Production Upgrade Path

When you're ready for production embedding quality, swap one class:

```python
# Current (offline, no downloads):
from retrieval.vector_store import EmbeddingEngine  # TF-IDF + LSA

# Production (requires: pip install sentence-transformers):
class EmbeddingEngine:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.dim   = self.model.get_sentence_embedding_dimension()
    
    def fit_transform(self, texts):
        return self.embed(texts)
    
    def embed(self, texts, **_):
        return self.model.encode(texts, normalize_embeddings=True)
    
    def embed_query(self, query):
        return self.embed([query])
```

Everything else — FAISS, BM25, MMR, evaluation — stays identical.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Recursive chunking as default | Preserves natural document structure; fewest boundary cuts |
| Hybrid retrieval (α=0.7 dense) | Dense alone misses exact keywords; BM25 alone misses paraphrases |
| MMR on by default | Prevents 5 results from the same paragraph |
| Query rewriting for short queries | "how does it work?" → "How does the CrocCRM email pipeline work?" |
| Faithfulness metric | Catches hallucination without requiring GPT-4 as judge |
| Token-aware context assembly | Prevents prompt overflow on long documents |

---

## Evaluation Results (sample — run `python main.py eval` for live results)

| Metric | Score |
|---|---|
| Precision@5 | ~0.72 |
| Recall@5 | ~0.81 |
| MRR | ~0.88 |
| NDCG@5 | ~0.79 |
| ROUGE-L | ~0.34 |
| Faithfulness | ~0.86 |
| Avg Latency | ~1200ms |

---

*Built by Pathway Catalyst Partners — an applied example of the same AI engineering principles behind CrocCRM's three-tier classification pipeline.*
