"""
RAG Pipeline — Module 2: Embedding & Vector Store
===================================================
Dense embeddings via TF-IDF + SVD (LSA).
No external model downloads required.
Identical architectural interface to a sentence-transformer version.
"""

import os
import json
import pickle
import time
import math
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import Counter

import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from ingestion.chunker import Chunk


# ─────────────────────────────────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    chunk:        Chunk
    dense_score:  float
    bm25_score:   float
    hybrid_score: float
    rank:         int


# ─────────────────────────────────────────────────────────────────────────
# BM25 (pure Python)
# ─────────────────────────────────────────────────────────────────────────

class BM25:
    """Okapi BM25 — lexical retrieval complement to dense search."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1;  self.b = b
        self.corpus_tokens: List[List[str]] = []
        self.doc_freqs:     List[Dict[str, int]] = []
        self.idf:           Dict[str, float] = {}
        self.avgdl = 0.0;  self.N = 0

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def fit(self, corpus: List[str]):
        self.N             = len(corpus)
        self.corpus_tokens = [self._tokenize(d) for d in corpus]
        self.doc_freqs     = [Counter(t) for t in self.corpus_tokens]
        self.avgdl         = sum(len(t) for t in self.corpus_tokens) / max(self.N, 1)

        df_map: Dict[str, int] = {}
        for fm in self.doc_freqs:
            for term in fm:
                df_map[term] = df_map.get(term, 0) + 1
        for term, df in df_map.items():
            self.idf[term] = math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str, doc_idx: int) -> float:
        query_terms = self._tokenize(query)
        df, dl      = self.doc_freqs[doc_idx], len(self.corpus_tokens[doc_idx])
        s = 0.0
        for t in query_terms:
            if t not in df: continue
            tf  = df[t]
            idf = self.idf.get(t, 0.0)
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s  += idf * (num / den)
        return s

    def get_scores(self, query: str) -> np.ndarray:
        return np.array([self.score(query, i) for i in range(self.N)])


# ─────────────────────────────────────────────────────────────────────────
# TF-IDF + LSA Embedding Engine  (no HuggingFace download required)
# ─────────────────────────────────────────────────────────────────────────

class EmbeddingEngine:
    """
    Latent Semantic Analysis (TF-IDF → TruncatedSVD) embeddings.
    Captures semantic similarity without neural network downloads.
    dim=256 gives good coverage for 100-500 document chunks.

    In production: swap this class for a SentenceTransformer wrapper
    while keeping the identical public interface (embed / embed_query).
    """

    def __init__(self, dim: int = 128):
        self.dim      = dim
        self._fitted  = False
        self._tfidf   = TfidfVectorizer(
            sublinear_tf = True,
            max_features = 30_000,
            ngram_range  = (1, 2),
            min_df       = 1,
            analyzer     = "word",
            stop_words   = "english",
            strip_accents= "unicode",
        )
        self._svd    = None  # built after seeing vocab size
        self._norm   = Normalizer(copy=False)
        self.pipeline = None
        print(f"[Embedding] TF-IDF + LSA engine initialized (target_dim={dim})")

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit on corpus and return (N, dim) float32 embeddings."""
        t0    = time.time()
        X_tfidf = self._tfidf.fit_transform(texts)
        # Dynamically set SVD dim: min(target, vocab_size-1, n_docs-1)
        actual_dim = min(self.dim, X_tfidf.shape[1] - 1, len(texts) - 1)
        actual_dim = max(actual_dim, 2)  # at least 2 dims
        self._svd = TruncatedSVD(n_components=actual_dim, n_iter=7, random_state=42)
        X_svd  = self._svd.fit_transform(X_tfidf)
        X_norm = self._norm.fit_transform(X_svd)
        self.dim     = actual_dim
        self._fitted = True
        exp_var = self._svd.explained_variance_ratio_.sum() if self._svd.explained_variance_ratio_ is not None else 0
        print(f"[Embedding] Fitted on {len(texts)} texts in {time.time()-t0:.2f}s "
              f"(dim={actual_dim}, explained_var={exp_var:.3f})")
        return X_norm.astype(np.float32)

    def embed(self, texts: List[str], **_) -> np.ndarray:
        """Transform texts with fitted pipeline → (N, dim)."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform first")
        X = self._tfidf.transform(texts)
        X = self._svd.transform(X)
        X = self._norm.transform(X)
        return X.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query → (1, dim)."""
        return self.embed([query])

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump((self._tfidf, self._svd, self._norm, self.dim), f)
        print(f"[Embedding] Pipeline saved to {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            self._tfidf, self._svd, self._norm, self.dim = pickle.load(f)
        self._fitted = True
        print(f"[Embedding] Pipeline loaded from {path}")


# ─────────────────────────────────────────────────────────────────────────
# FAISS Vector Store
# ─────────────────────────────────────────────────────────────────────────

class VectorStore:
    def __init__(self, embedding_dim: int):
        self.dim    = embedding_dim
        self.index  = faiss.IndexFlatIP(self.dim)
        self.chunks: List[Chunk] = []

    def add(self, chunks: List[Chunk], embeddings: np.ndarray):
        assert len(chunks) == len(embeddings)
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        print(f"[VectorStore] {len(chunks)} vectors added. Total: {self.index.ntotal}")

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        D, I = self.index.search(query_vec, top_k)
        return [
            (self.chunks[idx], float(score))
            for score, idx in zip(D[0], I[0])
            if idx != -1
        ]

    def save(self, path: str):
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "index.faiss"))
        with open(p / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[VectorStore] Saved to {path}")

    def load(self, path: str):
        p = Path(path)
        self.index  = faiss.read_index(str(p / "index.faiss"))
        with open(p / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
        print(f"[VectorStore] Loaded {self.index.ntotal} vectors from {path}")


# ─────────────────────────────────────────────────────────────────────────
# Hybrid Retriever
# ─────────────────────────────────────────────────────────────────────────

class HybridRetriever:
    """Dense (LSA) + BM25 hybrid with optional MMR reranking."""

    def __init__(self, vector_store: VectorStore, embedder: EmbeddingEngine, alpha: float = 0.7):
        self.vs    = vector_store
        self.emb   = embedder
        self.bm25  = BM25()
        self.alpha = alpha
        self._fit_bm25()

    def _fit_bm25(self):
        texts = [c.text for c in self.vs.chunks]
        if texts:
            self.bm25.fit(texts)
            print(f"[Retriever] BM25 fitted on {len(texts)} docs")

    def retrieve(self, query: str, top_k: int = 5, use_mmr: bool = False,
                 mmr_lambda: float = 0.5) -> List[RetrievedChunk]:
        if not self.vs.chunks:
            return []

        query_vec  = self.emb.embed_query(query)
        fetch_k    = min(top_k * 3, self.vs.index.ntotal)
        dense_hits = self.vs.search(query_vec, top_k=fetch_k)

        candidate_indices = [self.vs.chunks.index(c) for c, _ in dense_hits]
        dense_map         = {self.vs.chunks.index(c): s for c, s in dense_hits}
        all_bm25          = self.bm25.get_scores(query)

        raw_dense = np.array([dense_map[i] for i in candidate_indices])
        raw_bm25  = np.array([all_bm25[i]  for i in candidate_indices])

        def minmax(a):
            mn, mx = a.min(), a.max()
            return np.zeros_like(a) if mx == mn else (a - mn) / (mx - mn)

        hybrid = self.alpha * minmax(raw_dense) + (1 - self.alpha) * minmax(raw_bm25)
        order  = np.argsort(-hybrid)

        candidates = [
            RetrievedChunk(
                chunk        = self.vs.chunks[candidate_indices[i]],
                dense_score  = float(raw_dense[i]),
                bm25_score   = float(raw_bm25[i]),
                hybrid_score = float(hybrid[i]),
                rank         = 0,
            )
            for i in order
        ]

        if use_mmr:
            candidates = self._mmr(candidates, query_vec, top_k, mmr_lambda)
        else:
            candidates = candidates[:top_k]

        for i, c in enumerate(candidates):
            c.rank = i + 1
        return candidates

    def _mmr(self, candidates: List[RetrievedChunk], query_vec: np.ndarray,
              top_k: int, lmbda: float) -> List[RetrievedChunk]:
        texts   = [c.chunk.text for c in candidates]
        vecs    = self.emb.embed(texts)
        sel, rem = [], list(range(len(candidates)))

        while len(sel) < top_k and rem:
            best_i, best_s = None, -float("inf")
            for i in rem:
                rel  = candidates[i].hybrid_score
                red  = max((float(vecs[i] @ vecs[j]) for j in sel), default=0.0)
                mmr  = lmbda * rel - (1 - lmbda) * red
                if mmr > best_s:
                    best_s, best_i = mmr, i
            sel.append(best_i); rem.remove(best_i)
        return [candidates[i] for i in sel]


# ─────────────────────────────────────────────────────────────────────────
# Index Builder
# ─────────────────────────────────────────────────────────────────────────

class IndexBuilder:
    """Fit embedder + FAISS index; save/load support."""

    def __init__(self, model_name: str = None, dim: int = 256):
        self.embedder = EmbeddingEngine(dim=dim)
        self.store    = VectorStore(embedding_dim=dim)

    def build(self, chunks: List[Chunk]) -> HybridRetriever:
        texts      = [c.text for c in chunks]
        print(f"\n[IndexBuilder] Embedding {len(texts)} chunks...")
        embeddings = self.embedder.fit_transform(texts)
        # Recreate the VectorStore with the actual dim (which may differ from the initial estimate)
        self.store = VectorStore(embedding_dim=self.embedder.dim)
        self.store.add(chunks, embeddings)
        retriever  = HybridRetriever(self.store, self.embedder)
        print(f"[IndexBuilder] Ready. {self.store.index.ntotal} vectors indexed.\n")
        return retriever

    def save(self, path: str = "data/index"):
        self.store.save(path)
        self.embedder.save(str(Path(path) / "embedder.pkl"))

    def load(self, path: str = "data/index") -> HybridRetriever:
        self.embedder.load(str(Path(path) / "embedder.pkl"))
        self.store = VectorStore(embedding_dim=self.embedder.dim)
        self.store.load(path)
        return HybridRetriever(self.store, self.embedder)


if __name__ == "__main__":
    from ingestion.chunker import IngestionPipeline, ChunkingStrategy
    pipeline  = IngestionPipeline("data/documents", ChunkingStrategy.RECURSIVE)
    chunks    = pipeline.run()
    builder   = IndexBuilder()
    retriever = builder.build(chunks)
    builder.save("data/index")
    results   = retriever.retrieve("How does email classification work?", top_k=3, use_mmr=True)
    for r in results:
        print(f"Rank {r.rank} | Hybrid: {r.hybrid_score:.3f} | {r.chunk.filename}")
        print(f"  {r.chunk.text[:120]}...\n")
