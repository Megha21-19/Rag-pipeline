"""
RAG Pipeline — Module 4: Evaluation Framework
===============================================
Evaluates the RAG system using multiple metrics:
  - Retrieval: Precision@K, Recall@K, MRR, NDCG
  - Generation: ROUGE-L, BERTScore (approx), Faithfulness, Answer Relevance
  - End-to-end: Full pipeline latency and quality

Uses a labeled test dataset for ground-truth comparison.
"""

import os
import json
import re
import time
import math
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict

import numpy as np
from rouge_score import rouge_scorer

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from generation.generator import RAGResponse


# ─────────────────────────────────────────
# Test Dataset
# ─────────────────────────────────────────

# Ground-truth QA pairs for CrocCRM documents
# Each entry: query, reference_answer, relevant_sources (list of filenames)
TEST_DATASET = [
    {
        "id": "q01",
        "query": "What are the five types of commercial loans CrocCRM supports?",
        "reference_answer": "CrocCRM supports Merchant Cash Advance (MCA), SBA loans (7a and 504), Invoice Factoring, Equipment Financing, and Real Estate Cash-Out Refinancing.",
        "relevant_sources": ["company_handbook.txt", "product_faq.txt"],
        "difficulty": "easy",
        "category": "product",
    },
    {
        "id": "q02",
        "query": "How does the three-tier email classification pipeline work?",
        "reference_answer": "The pipeline uses three tiers: first a fine-tuned DistilBERT model with a 0.85 confidence threshold, then the Claude API for ambiguous cases, and finally a regex fallback library of 200+ patterns.",
        "relevant_sources": ["technical_architecture.txt", "product_faq.txt"],
        "difficulty": "medium",
        "category": "technical",
    },
    {
        "id": "q03",
        "query": "What is the monthly infrastructure cost for CrocCRM?",
        "reference_answer": "The current COGS is approximately $239 per month, broken down as Railway ($60), Supabase ($25), Anthropic API ($120), and miscellaneous costs ($34).",
        "relevant_sources": ["technical_architecture.txt"],
        "difficulty": "medium",
        "category": "business",
    },
    {
        "id": "q04",
        "query": "What data does CrocCRM extract from bank statements?",
        "reference_answer": "CrocCRM extracts Average Daily Balance, Net Monthly Deposits, NSF/Overdraft count per month, Beginning and Ending Balance, Revenue Consistency Score (0-100), and Deposit Velocity Trend.",
        "relevant_sources": ["technical_architecture.txt", "product_faq.txt"],
        "difficulty": "medium",
        "category": "technical",
    },
    {
        "id": "q05",
        "query": "Who are the co-founders of Pathway Catalyst Partners and what is their equity split?",
        "reference_answer": "The company was co-founded by Maheedhar (CTO) and Thomas Chillemi (CEO) with a 50-50 equity structure.",
        "relevant_sources": ["company_handbook.txt"],
        "difficulty": "easy",
        "category": "company",
    },
    {
        "id": "q06",
        "query": "What is the patent pending technology used in CrocCRM?",
        "reference_answer": "CrocCRM holds USPTO Provisional Patent #63/846,461 for a recipient-specific PDF watermarking system with multi-channel beacon tracking via HTTP pixel, DNS lookup, and SMB/UNC path.",
        "relevant_sources": ["company_handbook.txt", "technical_architecture.txt", "product_faq.txt"],
        "difficulty": "hard",
        "category": "legal",
    },
    {
        "id": "q07",
        "query": "What authentication method does CrocCRM use?",
        "reference_answer": "CrocCRM uses Google OAuth 2.0 for user authentication, with JWT tokens that expire after 24 hours.",
        "relevant_sources": ["technical_architecture.txt", "security_policy.txt", "product_faq.txt"],
        "difficulty": "easy",
        "category": "security",
    },
    {
        "id": "q08",
        "query": "What is the data retention policy for audit logs?",
        "reference_answer": "Audit logs are retained for 7 years for financial services compliance.",
        "relevant_sources": ["security_policy.txt"],
        "difficulty": "medium",
        "category": "compliance",
    },
    {
        "id": "q09",
        "query": "What banks have native parsers in CrocCRM?",
        "reference_answer": "CrocCRM has native parsers for Chase, Wells Fargo, Bank of America, and PNC.",
        "relevant_sources": ["technical_architecture.txt", "product_faq.txt"],
        "difficulty": "easy",
        "category": "technical",
    },
    {
        "id": "q10",
        "query": "What is CrocCRM's monthly recurring revenue and growth rate?",
        "reference_answer": "CrocCRM has approximately $3,000 in MRR with approximately 50% month-over-month growth and zero churn.",
        "relevant_sources": ["company_handbook.txt"],
        "difficulty": "easy",
        "category": "business",
    },
    {
        "id": "q11",
        "query": "What compliance frameworks does CrocCRM support?",
        "reference_answer": "CrocCRM is designed to support compliance with the Gramm-Leach-Bliley Act (GLBA), California Consumer Privacy Act (CCPA), and SOC 2 Type II (in progress, target Q4 2025).",
        "relevant_sources": ["security_policy.txt"],
        "difficulty": "hard",
        "category": "compliance",
    },
    {
        "id": "q12",
        "query": "What is the rate limit for API access in CrocCRM?",
        "reference_answer": "The API rate limit is 100 requests per minute per tenant.",
        "relevant_sources": ["technical_architecture.txt", "security_policy.txt"],
        "difficulty": "medium",
        "category": "technical",
    },
]


# ─────────────────────────────────────────
# Retrieval Metrics
# ─────────────────────────────────────────

@dataclass
class RetrievalMetrics:
    precision_at_k: float
    recall_at_k:    float
    f1_at_k:        float
    mrr:            float   # Mean Reciprocal Rank
    ndcg_at_k:      float   # Normalized Discounted Cumulative Gain
    hit_rate:       float   # Did relevant doc appear at all?
    k:              int


class RetrievalEvaluator:
    """Evaluates retrieval quality against ground-truth relevant sources."""

    def precision_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        """Fraction of top-k retrieved that are relevant."""
        top_k = retrieved[:k]
        hits  = sum(1 for r in top_k if r in relevant)
        return hits / k if k > 0 else 0.0

    def recall_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        """Fraction of relevant docs found in top-k."""
        top_k = retrieved[:k]
        hits  = sum(1 for r in relevant if r in top_k)
        return hits / len(relevant) if relevant else 0.0

    def mrr(self, retrieved: List[str], relevant: List[str]) -> float:
        """Mean Reciprocal Rank — position of first relevant result."""
        for i, r in enumerate(retrieved):
            if r in relevant:
                return 1.0 / (i + 1)
        return 0.0

    def ndcg_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        """
        NDCG: rewards relevant results appearing earlier in the ranking.
        Binary relevance: 1 if relevant, 0 otherwise.
        """
        top_k = retrieved[:k]
        dcg   = sum(
            (1.0 / math.log2(i + 2)) for i, r in enumerate(top_k) if r in relevant
        )
        # Ideal DCG: all relevant docs at top positions
        ideal = sum(
            (1.0 / math.log2(i + 2)) for i in range(min(len(relevant), k))
        )
        return dcg / ideal if ideal > 0 else 0.0

    def evaluate(self, retrieved_files: List[str], relevant_files: List[str], k: int) -> RetrievalMetrics:
        p   = self.precision_at_k(retrieved_files, relevant_files, k)
        r   = self.recall_at_k(retrieved_files, relevant_files, k)
        f1  = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        mrr = self.mrr(retrieved_files, relevant_files)
        ndcg = self.ndcg_at_k(retrieved_files, relevant_files, k)
        hit  = 1.0 if any(f in relevant_files for f in retrieved_files[:k]) else 0.0
        return RetrievalMetrics(p, r, f1, mrr, ndcg, hit, k)


# ─────────────────────────────────────────
# Generation Metrics
# ─────────────────────────────────────────

@dataclass
class GenerationMetrics:
    rouge_1:       float  # Unigram overlap
    rouge_2:       float  # Bigram overlap
    rouge_l:       float  # Longest Common Subsequence
    token_overlap:  float  # Simple token-level precision
    faithfulness:  float  # Did answer stay in context? (heuristic)
    answer_length: int


class GenerationEvaluator:
    """
    Evaluates generated answer quality.
    Uses ROUGE and lightweight faithfulness checking.
    (BERTScore requires GPU; we use ROUGE as the open-source proxy.)
    """

    def __init__(self):
        self.rouge = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )

    def compute_rouge(self, hypothesis: str, reference: str) -> Dict[str, float]:
        scores = self.rouge.score(reference, hypothesis)
        return {
            "rouge_1": scores['rouge1'].fmeasure,
            "rouge_2": scores['rouge2'].fmeasure,
            "rouge_l": scores['rougeL'].fmeasure,
        }

    def token_overlap(self, hypothesis: str, reference: str) -> float:
        """Simple unigram precision without stemming."""
        hyp_toks = set(hypothesis.lower().split())
        ref_toks = set(reference.lower().split())
        if not hyp_toks:
            return 0.0
        return len(hyp_toks & ref_toks) / len(hyp_toks)

    def faithfulness_score(self, answer: str, context_chunks: List[str]) -> float:
        """
        Heuristic faithfulness: fraction of answer n-grams that
        appear in the retrieved context. A fully faithful answer
        should only contain information from the context.
        """
        answer_words = set(answer.lower().split())
        # Filter stopwords (rough)
        stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'it', 'this',
            'that', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'be', 'been', 'has', 'have',
            'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'shall', 'can', 'not', 'no', 'its', 'their',
            'our', 'we', 'i', 'you', 'he', 'she', 'they', 'which', 'who',
            'what', 'how', 'when', 'where', 'why',
        }
        content_words = answer_words - stopwords
        if not content_words:
            return 1.0

        context_text = ' '.join(context_chunks).lower()
        found = sum(1 for w in content_words if w in context_text)
        return found / len(content_words)

    def evaluate(
        self,
        response:   RAGResponse,
        reference:  str,
        context:    List[str],
    ) -> GenerationMetrics:
        rouge  = self.compute_rouge(response.answer, reference)
        overlap = self.token_overlap(response.answer, reference)
        faith  = self.faithfulness_score(response.answer, context)
        return GenerationMetrics(
            rouge_1       = rouge["rouge_1"],
            rouge_2       = rouge["rouge_2"],
            rouge_l       = rouge["rouge_l"],
            token_overlap = overlap,
            faithfulness  = faith,
            answer_length = len(response.answer.split()),
        )


# ─────────────────────────────────────────
# Full Evaluation Suite
# ─────────────────────────────────────────

@dataclass
class EvalResult:
    query_id:      str
    query:         str
    difficulty:    str
    category:      str
    retrieval:     RetrievalMetrics
    generation:    GenerationMetrics
    latency_ms:    int
    confidence:    str
    answer:        str
    reference:     str


class EvaluationSuite:
    """
    Runs the full RAG pipeline on the test dataset and
    computes aggregate metrics across all test cases.
    """

    def __init__(self, retriever, generator, k: int = 5):
        self.retriever = retriever
        self.generator = generator
        self.k         = k
        self.ret_eval  = RetrievalEvaluator()
        self.gen_eval  = GenerationEvaluator()

    def run(
        self,
        test_cases: List[Dict] = None,
        verbose:    bool = True,
    ) -> Tuple[List[EvalResult], Dict]:
        """
        Runs all test cases and returns (results_list, aggregate_metrics).
        """
        test_cases = test_cases or TEST_DATASET
        results    = []

        print(f"\n{'═'*65}")
        print(f"  EVALUATION SUITE  —  {len(test_cases)} test cases  (top-{self.k})")
        print(f"{'═'*65}\n")

        for i, tc in enumerate(test_cases):
            print(f"[{i+1:2d}/{len(test_cases)}] {tc['id']}: {tc['query'][:55]}...")
            result = self._evaluate_single(tc)
            results.append(result)

            if verbose:
                r, g = result.retrieval, result.generation
                print(f"         Retrieval  P@{self.k}={r.precision_at_k:.2f}  R@{self.k}={r.recall_at_k:.2f}  "
                      f"MRR={r.mrr:.2f}  NDCG={r.ndcg_at_k:.2f}  Hit={r.hit_rate:.0f}")
                print(f"         Generation ROUGE-L={g.rouge_l:.2f}  Faith={g.faithfulness:.2f}  "
                      f"Conf={result.confidence.upper()}  {result.latency_ms}ms")
            print()

        aggregates = self._aggregate(results)
        self._print_report(aggregates, results)
        return results, aggregates

    def _evaluate_single(self, tc: Dict) -> EvalResult:
        # Retrieve
        chunks = self.retriever.retrieve(
            tc["query"], top_k=self.k, use_mmr=True
        )
        retrieved_files = [c.chunk.filename for c in chunks]

        # Generate
        response = self.generator.generate(tc["query"], chunks, rewrite_query=True)

        # Retrieval metrics
        ret = self.ret_eval.evaluate(retrieved_files, tc["relevant_sources"], self.k)

        # Generation metrics
        context_texts = [c.chunk.text for c in chunks]
        gen = self.gen_eval.evaluate(response, tc["reference_answer"], context_texts)

        return EvalResult(
            query_id   = tc["id"],
            query      = tc["query"],
            difficulty = tc.get("difficulty", "unknown"),
            category   = tc.get("category", "unknown"),
            retrieval  = ret,
            generation = gen,
            latency_ms = response.latency_ms,
            confidence = response.confidence,
            answer     = response.answer,
            reference  = tc["reference_answer"],
        )

    def _aggregate(self, results: List[EvalResult]) -> Dict:
        """Compute mean metrics across all test cases."""
        def mean(vals):
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        ret_metrics = [r.retrieval for r in results]
        gen_metrics = [r.generation for r in results]

        # By difficulty
        by_diff = defaultdict(list)
        for r in results:
            by_diff[r.difficulty].append(r)

        # By category
        by_cat = defaultdict(list)
        for r in results:
            by_cat[r.category].append(r)

        return {
            "overall": {
                "num_queries":    len(results),
                "precision_at_k": mean([r.precision_at_k for r in ret_metrics]),
                "recall_at_k":    mean([r.recall_at_k for r in ret_metrics]),
                "f1_at_k":        mean([r.f1_at_k for r in ret_metrics]),
                "mrr":            mean([r.mrr for r in ret_metrics]),
                "ndcg_at_k":      mean([r.ndcg_at_k for r in ret_metrics]),
                "hit_rate":       mean([r.hit_rate for r in ret_metrics]),
                "rouge_1":        mean([g.rouge_1 for g in gen_metrics]),
                "rouge_2":        mean([g.rouge_2 for g in gen_metrics]),
                "rouge_l":        mean([g.rouge_l for g in gen_metrics]),
                "token_overlap":  mean([g.token_overlap for g in gen_metrics]),
                "faithfulness":   mean([g.faithfulness for g in gen_metrics]),
                "avg_latency_ms": mean([r.latency_ms for r in results]),
                "avg_answer_len": mean([g.answer_length for g in gen_metrics]),
            },
            "by_difficulty": {
                diff: {
                    "count":          len(group),
                    "precision_at_k": mean([r.retrieval.precision_at_k for r in group]),
                    "rouge_l":        mean([r.generation.rouge_l for r in group]),
                    "faithfulness":   mean([r.generation.faithfulness for r in group]),
                    "avg_latency_ms": mean([r.latency_ms for r in group]),
                }
                for diff, group in by_diff.items()
            },
            "by_category": {
                cat: {
                    "count":          len(group),
                    "precision_at_k": mean([r.retrieval.precision_at_k for r in group]),
                    "rouge_l":        mean([r.generation.rouge_l for r in group]),
                }
                for cat, group in by_cat.items()
            },
            "confidence_distribution": {
                "high":   sum(1 for r in results if r.confidence == "high"),
                "medium": sum(1 for r in results if r.confidence == "medium"),
                "low":    sum(1 for r in results if r.confidence == "low"),
            },
        }

    def _print_report(self, agg: Dict, results: List[EvalResult]):
        o = agg["overall"]
        print(f"\n{'═'*65}")
        print(f"  EVALUATION REPORT")
        print(f"{'═'*65}")
        print(f"\n  RETRIEVAL METRICS (top-{self.k})")
        print(f"  {'─'*45}")
        print(f"  Precision@{self.k}  : {o['precision_at_k']:.4f}")
        print(f"  Recall@{self.k}     : {o['recall_at_k']:.4f}")
        print(f"  F1@{self.k}         : {o['f1_at_k']:.4f}")
        print(f"  MRR          : {o['mrr']:.4f}")
        print(f"  NDCG@{self.k}       : {o['ndcg_at_k']:.4f}")
        print(f"  Hit Rate     : {o['hit_rate']:.4f}")

        print(f"\n  GENERATION METRICS")
        print(f"  {'─'*45}")
        print(f"  ROUGE-1      : {o['rouge_1']:.4f}")
        print(f"  ROUGE-2      : {o['rouge_2']:.4f}")
        print(f"  ROUGE-L      : {o['rouge_l']:.4f}")
        print(f"  Token Overlap: {o['token_overlap']:.4f}")
        print(f"  Faithfulness : {o['faithfulness']:.4f}")

        print(f"\n  SYSTEM PERFORMANCE")
        print(f"  {'─'*45}")
        print(f"  Avg Latency  : {o['avg_latency_ms']:.0f}ms")
        print(f"  Avg Answer   : {o['avg_answer_len']:.0f} words")
        conf = agg["confidence_distribution"]
        print(f"  Confidence   : {conf['high']}H / {conf['medium']}M / {conf['low']}L")

        print(f"\n  BY DIFFICULTY")
        print(f"  {'─'*45}")
        for diff, m in sorted(agg["by_difficulty"].items()):
            print(f"  {diff.upper():8s} (n={m['count']}): "
                  f"P@K={m['precision_at_k']:.2f}  "
                  f"ROUGE-L={m['rouge_l']:.2f}  "
                  f"Faith={m['faithfulness']:.2f}  "
                  f"{m['avg_latency_ms']:.0f}ms")

        print(f"\n  BY CATEGORY")
        print(f"  {'─'*45}")
        for cat, m in sorted(agg["by_category"].items()):
            print(f"  {cat.upper():12s} (n={m['count']}): "
                  f"P@K={m['precision_at_k']:.2f}  "
                  f"ROUGE-L={m['rouge_l']:.2f}")

        print(f"\n{'═'*65}\n")
