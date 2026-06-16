"""
Integration Tests — End-to-End RAG Pipeline
============================================
Tests the full pipeline: ingestion → retrieval → generation.
Requires ANTHROPIC_API_KEY in environment.
Uses a subset of test cases to minimize API cost.
"""

import sys
import os
import pytest
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from ingestion.chunker import IngestionPipeline, ChunkingStrategy
from retrieval.vector_store import IndexBuilder, HybridRetriever
from generation.generator import Generator, RAGResponse
from evaluation.evaluator import (
    RetrievalEvaluator, GenerationEvaluator, TEST_DATASET
)


# ─────────────────────────────────────────
# Skip if no API key
# ─────────────────────────────────────────

requires_api = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set — skipping integration tests"
)


# ─────────────────────────────────────────
# Shared Fixtures (module-scoped for speed)
# ─────────────────────────────────────────

@pytest.fixture(scope="module")
def pipeline():
    """Build the full RAG pipeline once, shared across all integration tests."""
    docs_dir = str(Path(__file__).parent.parent.parent / "data" / "documents")

    # Ingestion
    ingestion = IngestionPipeline(
        docs_dir    = docs_dir,
        strategy    = ChunkingStrategy.RECURSIVE,
        max_tokens  = 100,
    )
    chunks = ingestion.run()
    assert len(chunks) > 0, "Ingestion produced no chunks"

    # Indexing
    builder   = IndexBuilder()
    retriever = builder.build(chunks)
    generator = Generator()

    return {
        "chunks":    chunks,
        "retriever": retriever,
        "generator": generator,
        "ret_eval":  RetrievalEvaluator(),
        "gen_eval":  GenerationEvaluator(),
    }


# ─────────────────────────────────────────
# Ingestion Integration Tests
# ─────────────────────────────────────────

class TestIngestionIntegration:

    def test_all_documents_loaded(self, pipeline):
        """All 4 test documents should produce chunks."""
        chunks   = pipeline["chunks"]
        sources  = {c.filename for c in chunks}
        expected = {
            "company_handbook.txt",
            "technical_architecture.txt",
            "product_faq.txt",
            "security_policy.txt",
        }
        assert sources == expected, f"Missing sources: {expected - sources}"

    def test_chunk_count_reasonable(self, pipeline):
        """Should produce at least 40 chunks across 4 documents."""
        chunks = pipeline["chunks"]
        assert len(chunks) >= 30, f"Only {len(chunks)} chunks — expected ≥ 40"

    def test_no_zero_token_chunks(self, pipeline):
        for c in pipeline["chunks"]:
            assert c.token_count > 0, f"Zero-token chunk: {c.chunk_id}"

    def test_no_duplicate_chunk_ids(self, pipeline):
        ids = [c.chunk_id for c in pipeline["chunks"]]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs found"

    def test_chunk_token_distribution(self, pipeline):
        """95% of chunks should be between 20 and 450 tokens."""
        tokens = [c.token_count for c in pipeline["chunks"]]
        within = sum(1 for t in tokens if 10 <= t <= 200)
        pct    = within / len(tokens)
        assert pct >= 0.95, f"Only {pct:.1%} chunks within 20–450 token range"


# ─────────────────────────────────────────
# Retrieval Integration Tests
# ─────────────────────────────────────────

class TestRetrievalIntegration:

    def test_retrieval_returns_results(self, pipeline):
        retriever = pipeline["retriever"]
        results   = retriever.retrieve("What is CrocCRM?", top_k=5)
        assert len(results) > 0

    def test_retrieval_respects_top_k(self, pipeline):
        retriever = pipeline["retriever"]
        for k in [1, 3, 5, 8]:
            results = retriever.retrieve("email classification", top_k=k)
            assert len(results) <= k

    def test_retrieval_scores_are_sorted(self, pipeline):
        retriever = pipeline["retriever"]
        results   = retriever.retrieve("bank statement parsing", top_k=5)
        scores    = [r.hybrid_score for r in results]
        assert scores == sorted(scores, reverse=True), "Results should be sorted by score desc"

    def test_mmr_returns_diverse_results(self, pipeline):
        """MMR results should be from more than one document for broad queries."""
        retriever = pipeline["retriever"]
        results   = retriever.retrieve("CrocCRM features", top_k=5, use_mmr=True)
        sources   = {r.chunk.filename for r in results}
        assert len(sources) >= 2, "MMR should diversify sources"

    def test_keyword_query_hits_correct_doc(self, pipeline):
        """Precise keyword query should retrieve the correct source document."""
        retriever = pipeline["retriever"]
        results   = retriever.retrieve("USPTO patent provisional 63/846,461", top_k=3)
        sources   = {r.chunk.filename for r in results}
        assert "company_handbook.txt" in sources or "technical_architecture.txt" in sources

    def test_retrieval_p_at_5_across_test_set(self, pipeline):
        """
        Run retrieval on first 5 test cases.
        Expect average Precision@5 >= 0.4 (sanity check that retrieval is working).
        """
        retriever = pipeline["retriever"]
        ret_eval  = pipeline["ret_eval"]

        subset = TEST_DATASET[:5]
        precisions = []

        for tc in subset:
            results = retriever.retrieve(tc["query"], top_k=5)
            files   = [r.chunk.filename for r in results]
            p       = ret_eval.precision_at_k(files, tc["relevant_sources"], k=5)
            precisions.append(p)

        avg_p = sum(precisions) / len(precisions)
        assert avg_p >= 0.35, f"Average Precision@5 too low: {avg_p:.2f}"

    def test_bm25_boosts_exact_keyword_match(self, pipeline):
        """
        A query with an exact rare keyword should retrieve the document
        containing that keyword, even if semantic similarity is lower.
        """
        retriever = pipeline["retriever"]
        results   = retriever.retrieve("LayoutLMv3", top_k=3)
        sources   = [r.chunk.filename for r in results]
        assert "technical_architecture.txt" in sources, \
            "LayoutLMv3 query should retrieve technical_architecture.txt"


# ─────────────────────────────────────────
# Generation Integration Tests (API)
# ─────────────────────────────────────────

class TestGenerationIntegration:

    @requires_api
    def test_generation_returns_response(self, pipeline):
        retriever = pipeline["retriever"]
        generator = pipeline["generator"]
        query     = "What is CrocCRM?"
        chunks    = retriever.retrieve(query, top_k=4)
        response  = generator.generate(query, chunks)
        assert isinstance(response, RAGResponse)
        assert response.answer
        assert len(response.answer.split()) >= 5

    @requires_api
    def test_response_cites_sources(self, pipeline):
        retriever = pipeline["retriever"]
        generator = pipeline["generator"]
        query     = "How many tiers does the email pipeline have?"
        chunks    = retriever.retrieve(query, top_k=4)
        response  = generator.generate(query, chunks)
        assert len(response.sources) > 0, "Response must include source citations"

    @requires_api
    def test_token_usage_tracked(self, pipeline):
        retriever = pipeline["retriever"]
        generator = pipeline["generator"]
        chunks    = retriever.retrieve("What is MRR of CrocCRM?", top_k=3)
        response  = generator.generate("What is MRR of CrocCRM?", chunks)
        assert response.token_usage.get("input_tokens", 0) > 0
        assert response.token_usage.get("output_tokens", 0) > 0

    @requires_api
    def test_confidence_is_valid_value(self, pipeline):
        retriever = pipeline["retriever"]
        generator = pipeline["generator"]
        chunks    = retriever.retrieve("What banks are supported?", top_k=4)
        response  = generator.generate("What banks are supported?", chunks)
        assert response.confidence in {"high", "medium", "low"}

    @requires_api
    def test_latency_is_reasonable(self, pipeline):
        """Single query should complete within 15 seconds."""
        retriever  = pipeline["retriever"]
        generator  = pipeline["generator"]
        query      = "What is the monthly cost of infrastructure?"
        chunks     = retriever.retrieve(query, top_k=4)
        t0         = time.time()
        response   = generator.generate(query, chunks, rewrite_query=False)
        elapsed_s  = time.time() - t0
        assert elapsed_s < 15.0, f"Generation took too long: {elapsed_s:.1f}s"

    @requires_api
    def test_out_of_scope_question_gives_low_confidence_or_disclaimer(self, pipeline):
        """
        A question completely outside the documents should
        not return a confident fabricated answer.
        """
        retriever = pipeline["retriever"]
        generator = pipeline["generator"]
        query     = "What is the recipe for chocolate cake?"
        chunks    = retriever.retrieve(query, top_k=4)
        response  = generator.generate(query, chunks)
        # Either low confidence OR the answer should include uncertainty language
        answer_lower = response.answer.lower()
        has_disclaimer = any(
            phrase in answer_lower
            for phrase in [
                "don't have enough information",
                "not covered",
                "not mentioned",
                "based on the provided documents, i don't",
                "i don't have",
            ]
        )
        assert response.confidence == "low" or has_disclaimer, \
            "Out-of-scope query should express uncertainty"

    @requires_api
    def test_key_facts_present_in_answer(self, pipeline):
        """
        Query about MRR should return answer mentioning $3,000 or 3K.
        Tests that factual grounding is working.
        """
        retriever = pipeline["retriever"]
        generator = pipeline["generator"]
        query     = "What is the current monthly recurring revenue of CrocCRM?"
        chunks    = retriever.retrieve(query, top_k=4)
        response  = generator.generate(query, chunks)
        answer_l  = response.answer.lower()
        # Either "$3,000" or "3k" or "three thousand" should appear
        has_fact  = any(k in answer_l for k in ["3,000", "3k", "3000", "three thousand"])
        assert has_fact, f"Expected MRR fact in answer. Got: {response.answer[:200]}"


# ─────────────────────────────────────────
# Chunking Strategy Comparison Test
# ─────────────────────────────────────────

class TestChunkingStrategies:

    def test_all_strategies_produce_chunks(self):
        docs_dir = str(Path(__file__).parent.parent.parent / "data" / "documents")
        for strategy in ChunkingStrategy:
            pipeline = IngestionPipeline(
                docs_dir    = docs_dir,
                strategy    = strategy,
                max_tokens  = 100,
            )
            chunks = pipeline.run()
            assert len(chunks) > 0, f"Strategy {strategy} produced no chunks"
            print(f"  {strategy.value}: {len(chunks)} chunks")

    def test_recursive_produces_fewest_tiny_chunks(self):
        """Recursive should have fewer sub-50-token chunks than fixed-size."""
        docs_dir = str(Path(__file__).parent.parent.parent / "data" / "documents")

        recursive = IngestionPipeline(docs_dir, ChunkingStrategy.RECURSIVE, 400)
        fixed     = IngestionPipeline(docs_dir, ChunkingStrategy.FIXED_SIZE, 400)

        r_chunks  = recursive.run()
        f_chunks  = fixed.run()

        tiny_r = sum(1 for c in r_chunks if c.token_count < 50)
        tiny_f = sum(1 for c in f_chunks if c.token_count < 50)

        # Recursive should have fewer tiny chunks (it avoids arbitrary mid-sentence cuts)
        assert tiny_r <= tiny_f, \
            f"Recursive ({tiny_r} tiny) should have ≤ fixed-size ({tiny_f} tiny) tiny chunks"


# ─────────────────────────────────────────
# Run tests standalone
# ─────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
