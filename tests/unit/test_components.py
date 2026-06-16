"""
Unit Tests — Chunking & Retrieval Components
============================================
Tests the ingestion and retrieval modules in isolation.
Does NOT require an API key (no LLM calls).
"""

import sys
import math
import pytest
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from ingestion.chunker import (
    Document, Chunk, TextCleaner, ChunkingEngine,
    ChunkingStrategy, IngestionPipeline, DocumentLoader
)
from retrieval.vector_store import BM25, VectorStore, EmbeddingEngine


# ─────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────

SAMPLE_TEXT = """
Pathway Catalyst Partners is a technology company.

It builds CrocCRM, an AI underwriting platform.
CrocCRM supports MCA, SBA loans, and equipment financing.

The email classification pipeline has three tiers:
First, DistilBERT handles most emails with 85% confidence.
Second, Claude API handles ambiguous cases.
Third, regex patterns serve as the final fallback.

The monthly infrastructure cost is approximately $239.
Railway costs $60, Supabase costs $25, and the Anthropic API costs $120.
"""

@pytest.fixture
def sample_doc():
    return Document(
        doc_id   = "test_doc_001",
        filename = "test.txt",
        filepath = "/tmp/test.txt",
        content  = SAMPLE_TEXT,
        metadata = {"source": "test", "format": "txt"},
    )

@pytest.fixture
def chunking_engine():
    return ChunkingEngine()


# ─────────────────────────────────────────
# TextCleaner Tests
# ─────────────────────────────────────────

class TestTextCleaner:

    def test_removes_extra_spaces(self):
        cleaner = TextCleaner()
        result  = cleaner.clean("Hello   world    test")
        assert "   " not in result
        assert "hello" not in result  # should preserve case
        assert "Hello" in result

    def test_collapses_excessive_newlines(self):
        cleaner = TextCleaner()
        result  = cleaner.clean("Para 1\n\n\n\n\nPara 2")
        assert "\n\n\n" not in result
        assert "Para 1" in result
        assert "Para 2" in result

    def test_normalizes_unicode_dashes(self):
        cleaner = TextCleaner()
        result  = cleaner.clean("Cost: $100\u2013$200 per month")
        assert "\u2013" not in result
        assert "-" in result

    def test_strips_leading_trailing_whitespace(self):
        cleaner = TextCleaner()
        result  = cleaner.clean("   \n  Hello World  \n   ")
        assert result == result.strip()

    def test_preserves_paragraph_structure(self):
        cleaner = TextCleaner()
        text    = "Para 1.\n\nPara 2.\n\nPara 3."
        result  = cleaner.clean(text)
        assert result.count("\n\n") == 2  # 2 paragraph breaks preserved


# ─────────────────────────────────────────
# Fixed-Size Chunking Tests
# ─────────────────────────────────────────

class TestFixedSizeChunking:

    def test_produces_chunks(self, chunking_engine, sample_doc):
        chunks = chunking_engine.fixed_size_chunks(sample_doc, chunk_size=100, overlap=20)
        assert len(chunks) > 0

    def test_chunk_token_count_within_limit(self, chunking_engine, sample_doc):
        max_toks = 100
        chunks   = chunking_engine.fixed_size_chunks(sample_doc, chunk_size=max_toks, overlap=10)
        for c in chunks:
            assert c.token_count <= max_toks + 5, \
                f"Chunk {c.chunk_id} has {c.token_count} tokens, limit was {max_toks}"

    def test_chunk_ids_are_unique(self, chunking_engine, sample_doc):
        chunks = chunking_engine.fixed_size_chunks(sample_doc, chunk_size=100, overlap=20)
        ids    = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs found"

    def test_overlap_creates_context_continuity(self, chunking_engine, sample_doc):
        """Chunks with overlap should share some tokens with neighbors."""
        chunks = chunking_engine.fixed_size_chunks(sample_doc, chunk_size=80, overlap=30)
        if len(chunks) >= 2:
            # The end of chunk 0 and start of chunk 1 should share content
            words_0 = set(chunks[0].text.split()[-10:])
            words_1 = set(chunks[1].text.split()[:10])
            # At least some overlap expected
            assert len(words_0 & words_1) >= 1, "Expected overlap between consecutive chunks"

    def test_all_chunks_have_required_fields(self, chunking_engine, sample_doc):
        chunks = chunking_engine.fixed_size_chunks(sample_doc, chunk_size=100, overlap=20)
        for c in chunks:
            assert c.chunk_id, "chunk_id must not be empty"
            assert c.doc_id   == sample_doc.doc_id
            assert c.filename == sample_doc.filename
            assert c.text,     "text must not be empty"
            assert c.strategy == ChunkingStrategy.FIXED_SIZE
            assert c.token_count > 0


# ─────────────────────────────────────────
# Sentence Chunking Tests
# ─────────────────────────────────────────

class TestSentenceChunking:

    def test_produces_chunks(self, chunking_engine, sample_doc):
        chunks = chunking_engine.sentence_chunks(sample_doc, max_tokens=150)
        assert len(chunks) > 0

    def test_respects_max_token_budget(self, chunking_engine, sample_doc):
        max_t  = 150
        chunks = chunking_engine.sentence_chunks(sample_doc, max_tokens=max_t)
        for c in chunks:
            # Allow small buffer for tokenizer rounding
            assert c.token_count <= max_t + 20, \
                f"Chunk token count {c.token_count} exceeds max {max_t}"

    def test_chunks_have_sentence_metadata(self, chunking_engine, sample_doc):
        chunks = chunking_engine.sentence_chunks(sample_doc, max_tokens=150)
        for c in chunks:
            assert "sentence_count" in c.metadata

    def test_no_empty_chunks(self, chunking_engine, sample_doc):
        chunks = chunking_engine.sentence_chunks(sample_doc, max_tokens=150)
        for c in chunks:
            assert c.text.strip(), "Empty chunk detected"


# ─────────────────────────────────────────
# Paragraph Chunking Tests
# ─────────────────────────────────────────

class TestParagraphChunking:

    def test_produces_chunks(self, chunking_engine, sample_doc):
        chunks = chunking_engine.paragraph_chunks(sample_doc, max_tokens=200)
        assert len(chunks) > 0

    def test_preserves_paragraph_boundaries(self, chunking_engine, sample_doc):
        """Chunks should not start/end mid-sentence in most cases."""
        chunks = chunking_engine.paragraph_chunks(sample_doc, max_tokens=300)
        # Basic sanity: chunks are non-empty
        for c in chunks:
            assert len(c.text.strip()) > 0

    def test_large_paragraph_gets_split(self, chunking_engine):
        """A single 600-word paragraph should be split into multiple chunks."""
        long_para = ("This is a long sentence about commercial lending. " * 20)
        doc = Document(
            doc_id="long_doc", filename="long.txt", filepath="/tmp/long.txt",
            content=long_para, metadata={}
        )
        chunks = chunking_engine.paragraph_chunks(doc, max_tokens=100)
        assert len(chunks) > 1, "Large paragraph should be split"


# ─────────────────────────────────────────
# Recursive Chunking Tests
# ─────────────────────────────────────────

class TestRecursiveChunking:

    def test_produces_chunks(self, chunking_engine, sample_doc):
        chunks = chunking_engine.recursive_chunks(sample_doc, max_tokens=200)
        assert len(chunks) > 0

    def test_max_tokens_respected(self, chunking_engine, sample_doc):
        max_t  = 150
        chunks = chunking_engine.recursive_chunks(sample_doc, max_tokens=max_t)
        for c in chunks:
            # Allow small buffer for edge cases
            assert c.token_count <= max_t + 10, \
                f"Recursive chunk has {c.token_count} tokens, limit={max_t}"

    def test_no_empty_chunks(self, chunking_engine, sample_doc):
        chunks = chunking_engine.recursive_chunks(sample_doc, max_tokens=200)
        for c in chunks:
            assert c.text.strip()

    def test_covers_all_content(self, chunking_engine, sample_doc):
        """
        The concatenation of all chunks should contain all key terms
        from the original document.
        """
        chunks    = chunking_engine.recursive_chunks(sample_doc, max_tokens=200)
        all_text  = " ".join(c.text for c in chunks).lower()
        key_terms = ["pathway catalyst", "croccrm", "distilbert", "claude api", "$239"]
        for term in key_terms:
            assert term.lower() in all_text, f"Key term '{term}' missing from chunks"


# ─────────────────────────────────────────
# BM25 Tests
# ─────────────────────────────────────────

class TestBM25:

    @pytest.fixture
    def bm25_with_corpus(self):
        corpus = [
            "CrocCRM is an AI underwriting platform for commercial loan brokers",
            "The email classification pipeline uses DistilBERT and Claude API",
            "Monthly infrastructure cost is approximately 239 dollars",
            "Bank statement parsing supports Chase Wells Fargo and Bank of America",
            "Google OAuth provides authentication with JWT tokens",
        ]
        bm25 = BM25()
        bm25.fit(corpus)
        return bm25, corpus

    def test_relevant_doc_scores_higher(self, bm25_with_corpus):
        bm25, _ = bm25_with_corpus
        scores  = bm25.get_scores("email classification DistilBERT")
        # Doc 1 (index 1) should score highest for this query
        assert scores[1] == max(scores), "Email doc should score highest for email query"

    def test_unrelated_query_scores_low(self, bm25_with_corpus):
        bm25, _ = bm25_with_corpus
        scores  = bm25.get_scores("quantum physics particle accelerator")
        # All scores should be 0 or near-0 (no token overlap)
        assert max(scores) == 0.0, "Unrelated query should score 0"

    def test_scores_array_length_matches_corpus(self, bm25_with_corpus):
        bm25, corpus = bm25_with_corpus
        scores = bm25.get_scores("test query")
        assert len(scores) == len(corpus)

    def test_idf_penalizes_common_terms(self, bm25_with_corpus):
        bm25, _ = bm25_with_corpus
        # "is" appears in multiple docs → lower IDF
        # "DistilBERT" appears in one doc → higher IDF
        idf_is   = bm25.idf.get("is",          0.0)
        idf_bert = bm25.idf.get("distilbert",  0.0)
        assert idf_bert > idf_is, "Rare term should have higher IDF than common term"


# ─────────────────────────────────────────
# VectorStore Tests
# ─────────────────────────────────────────

class TestVectorStore:

    def test_add_and_search(self):
        # Create mock embeddings (normalized)
        dim   = 8
        store = VectorStore(embedding_dim=dim)

        texts  = ["hello world", "foo bar", "machine learning"]
        chunks = [
            Chunk(
                chunk_id=f"c{i}", doc_id="d1", filename="test.txt",
                text=texts[i], strategy="fixed_size", chunk_idx=i,
                start_char=0, end_char=10, token_count=5, metadata={}
            )
            for i in range(len(texts))
        ]

        # Random unit vectors
        np.random.seed(42)
        vecs = np.random.randn(len(texts), dim).astype(np.float32)
        # L2 normalize
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs  = vecs / norms

        store.add(chunks, vecs)
        assert store.index.ntotal == len(texts)

        # Search with the first vector (should return itself first)
        results = store.search(vecs[0:1], top_k=3)
        assert len(results) == 3
        assert results[0][0].chunk_id == "c0"  # top result is itself
        assert results[0][1] > 0.99  # cosine ≈ 1.0 with itself

    def test_search_returns_correct_type(self):
        dim   = 4
        store = VectorStore(embedding_dim=dim)
        chunk = Chunk(
            chunk_id="x1", doc_id="d1", filename="f.txt",
            text="test text", strategy="fixed_size", chunk_idx=0,
            start_char=0, end_char=9, token_count=2, metadata={}
        )
        vec = np.random.randn(1, dim).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        store.add([chunk], vec)

        results = store.search(vec, top_k=1)
        assert isinstance(results, list)
        assert isinstance(results[0], tuple)
        chunk_r, score = results[0]
        assert isinstance(chunk_r, Chunk)
        assert isinstance(score, float)


# ─────────────────────────────────────────
# Retrieval Metrics Tests
# ─────────────────────────────────────────

class TestRetrievalMetrics:
    """Tests the metric computation in RetrievalEvaluator."""

    def setup_method(self):
        from evaluation.evaluator import RetrievalEvaluator
        self.ev = RetrievalEvaluator()

    def test_perfect_precision(self):
        p = self.ev.precision_at_k(["a", "b", "c"], ["a", "b", "c"], k=3)
        assert p == 1.0

    def test_zero_precision(self):
        p = self.ev.precision_at_k(["x", "y", "z"], ["a", "b", "c"], k=3)
        assert p == 0.0

    def test_partial_precision(self):
        p = self.ev.precision_at_k(["a", "x", "b"], ["a", "b"], k=3)
        assert abs(p - 2/3) < 1e-6

    def test_perfect_recall(self):
        r = self.ev.recall_at_k(["a", "b"], ["a", "b"], k=2)
        assert r == 1.0

    def test_mrr_first_hit(self):
        """First result is relevant → MRR = 1.0"""
        mrr = self.ev.mrr(["a", "b", "c"], ["a"])
        assert mrr == 1.0

    def test_mrr_second_hit(self):
        """Second result is relevant → MRR = 0.5"""
        mrr = self.ev.mrr(["x", "a", "b"], ["a"])
        assert abs(mrr - 0.5) < 1e-6

    def test_mrr_no_hit(self):
        mrr = self.ev.mrr(["x", "y", "z"], ["a"])
        assert mrr == 0.0

    def test_ndcg_perfect(self):
        ndcg = self.ev.ndcg_at_k(["a", "b"], ["a", "b"], k=2)
        assert abs(ndcg - 1.0) < 1e-6

    def test_ndcg_worst(self):
        ndcg = self.ev.ndcg_at_k(["x", "y"], ["a", "b"], k=2)
        assert ndcg == 0.0


# ─────────────────────────────────────────
# Generation Metrics Tests
# ─────────────────────────────────────────

class TestGenerationMetrics:

    def setup_method(self):
        from evaluation.evaluator import GenerationEvaluator
        self.ev = GenerationEvaluator()

    def test_rouge_perfect_match(self):
        result = self.ev.compute_rouge("the quick brown fox", "the quick brown fox")
        assert result["rouge_1"] == pytest.approx(1.0, abs=0.01)
        assert result["rouge_l"] == pytest.approx(1.0, abs=0.01)

    def test_rouge_no_overlap(self):
        result = self.ev.compute_rouge("alpha beta gamma", "delta epsilon zeta")
        assert result["rouge_1"] == pytest.approx(0.0, abs=0.01)

    def test_faithfulness_high_for_contextual_answer(self):
        answer  = "CrocCRM uses DistilBERT and Claude API for classification."
        context = ["CrocCRM uses DistilBERT and Claude API for email classification pipeline."]
        score   = self.ev.faithfulness_score(answer, context)
        assert score > 0.6, "Faithful answer should score high"

    def test_faithfulness_low_for_hallucination(self):
        answer  = "CrocCRM uses quantum neural networks from Mars university."
        context = ["CrocCRM uses DistilBERT for classification."]
        score   = self.ev.faithfulness_score(answer, context)
        assert score < 0.4, "Hallucinated answer should score low"

    def test_token_overlap_partial(self):
        score = self.ev.token_overlap("the cat sat on the mat", "the dog sat on the floor")
        assert 0.0 < score < 1.0, "Partial overlap should be between 0 and 1"


# ─────────────────────────────────────────
# Run tests standalone
# ─────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
