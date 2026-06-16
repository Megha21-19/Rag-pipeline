"""
RAG Pipeline — Module 3: Generation (Claude API)
==================================================
Constructs prompts from retrieved context and calls
the Anthropic Claude API. Implements:
  - Context window management (token budget)
  - Structured citation formatting
  - Query rewriting for better retrieval
  - Confidence self-assessment
"""

import os
import json
import time
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

import anthropic

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from retrieval.vector_store import RetrievedChunk


# ─────────────────────────────────────────
# Response Model
# ─────────────────────────────────────────

@dataclass
class RAGResponse:
    """Full structured response from the RAG pipeline."""
    query:          str
    rewritten_query: Optional[str]
    answer:         str
    sources:        List[Dict]       # [{filename, chunk_id, snippet}]
    confidence:     str              # "high" | "medium" | "low"
    latency_ms:     int
    token_usage:    Dict             # {input_tokens, output_tokens, total}
    model:          str
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "query":            self.query,
            "rewritten_query":  self.rewritten_query,
            "answer":           self.answer,
            "sources":          self.sources,
            "confidence":       self.confidence,
            "latency_ms":       self.latency_ms,
            "token_usage":      self.token_usage,
            "model":            self.model,
        }

    def pretty_print(self):
        print(f"\n{'═'*65}")
        print(f"QUERY   : {self.query}")
        if self.rewritten_query and self.rewritten_query != self.query:
            print(f"REWRITE : {self.rewritten_query}")
        print(f"{'─'*65}")
        print(f"ANSWER  :\n{self.answer}")
        print(f"{'─'*65}")
        print(f"SOURCES :")
        for s in self.sources:
            print(f"  • [{s['filename']}] — {s['snippet'][:80]}...")
        print(f"{'─'*65}")
        print(f"CONFIDENCE : {self.confidence.upper()}")
        print(f"LATENCY    : {self.latency_ms}ms")
        print(f"TOKENS     : {self.token_usage.get('input_tokens',0)} in / "
              f"{self.token_usage.get('output_tokens',0)} out")
        print(f"{'═'*65}")


# ─────────────────────────────────────────
# Prompt Builder
# ─────────────────────────────────────────

class PromptBuilder:
    """
    Builds structured prompts for the LLM.
    Key principles:
      1. Clear system role with citation instructions
      2. Context blocks labeled with source metadata
      3. Explicit instruction to say "I don't know" when context is insufficient
      4. Confidence self-assessment request
    """

    SYSTEM_PROMPT = """You are an expert assistant for Pathway Catalyst Partners and their product CrocCRM.
You answer questions using ONLY the provided context documents.

RULES:
1. Answer based solely on the context provided. Do NOT use prior knowledge.
2. If the context does not contain enough information, say: "Based on the provided documents, I don't have enough information to answer this question."
3. Always cite your sources using [Source: filename] format inline.
4. End your answer with a confidence assessment: **Confidence: High/Medium/Low** and one sentence explaining why.
5. Be concise and accurate. Prefer bullet points for multi-part answers.
6. Do not hallucinate facts, numbers, or names not present in the context."""

    def build(
        self,
        query:   str,
        chunks:  List[RetrievedChunk],
        max_context_tokens: int = 3000,
    ) -> Tuple[str, List[Dict]]:
        """
        Builds the full user prompt with context.
        Returns (prompt_string, sources_list).
        Token-aware: will truncate least-relevant chunks if budget exceeded.
        """
        context_blocks = []
        sources        = []
        token_budget   = max_context_tokens

        for r in chunks:
            chunk_text   = r.chunk.text
            approx_toks  = len(chunk_text.split()) * 1.3  # rough estimate
            if approx_toks > token_budget:
                # Truncate this chunk
                allowed_words = int(token_budget / 1.3)
                chunk_text    = ' '.join(chunk_text.split()[:allowed_words]) + " [truncated]"
            if token_budget <= 0:
                break

            block = (
                f"[CONTEXT {r.rank}]\n"
                f"Source: {r.chunk.filename} | Relevance: {r.hybrid_score:.2f}\n"
                f"{'─'*50}\n"
                f"{chunk_text}\n"
            )
            context_blocks.append(block)
            sources.append({
                "filename": r.chunk.filename,
                "chunk_id": r.chunk.chunk_id,
                "snippet":  r.chunk.text[:120],
                "score":    r.hybrid_score,
            })
            token_budget -= approx_toks

        context_str = "\n".join(context_blocks)
        prompt = f"""Here are the relevant document sections:

{context_str}

{'─'*60}
USER QUESTION: {query}

Please answer the question using only the context above. Follow all rules from your system instructions."""

        return prompt, sources


# ─────────────────────────────────────────
# Query Rewriter
# ─────────────────────────────────────────

class QueryRewriter:
    """
    Uses Claude to rewrite ambiguous or short queries
    into clearer, more retrieval-friendly forms.

    Example:
      "how does it work?" → "How does the CrocCRM email classification pipeline work?"
    Only invoked for short queries (< 8 words).
    """

    def __init__(self, client: anthropic.Anthropic, model: str):
        self.client = client
        self.model  = model

    def rewrite(self, query: str, conversation_history: List[Dict] = None) -> str:
        """Returns a rewritten query, or the original if rewriting isn't needed."""
        word_count = len(query.split())
        if word_count >= 8 and not conversation_history:
            return query  # Detailed enough, skip rewriting

        context = ""
        if conversation_history:
            recent = conversation_history[-3:]  # Last 3 turns for context
            context = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent)
            context = f"\nConversation context:\n{context}\n"

        prompt = f"""You are a query optimizer for a document retrieval system.{context}
Rewrite this user query to be more specific and retrieval-friendly.
Keep it as a single question. Do NOT answer the question.
If the query is already clear and specific, return it unchanged.

Original query: {query}
Rewritten query:"""

        try:
            response = self.client.messages.create(
                model      = self.model,
                max_tokens = 100,
                messages   = [{"role": "user", "content": prompt}],
            )
            rewritten = response.content[0].text.strip()
            # Safety: if response is too long, it's probably an answer, not a rewrite
            if len(rewritten.split()) > 30:
                return query
            return rewritten
        except Exception:
            return query


# ─────────────────────────────────────────
# Generator (Main LLM caller)
# ─────────────────────────────────────────

class Generator:
    """
    Calls Claude to generate an answer given retrieved context.
    Handles:
      - API calls with retry on rate limit
      - Response parsing (answer + confidence extraction)
      - Token usage tracking
    """

    MODEL = "claude-sonnet-4-20250514"

    def __init__(self, model: str = None):
        self.client  = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.model   = model or self.MODEL
        self.builder = PromptBuilder()
        self.rewriter = QueryRewriter(self.client, self.model)

    def generate(
        self,
        query:          str,
        chunks:         List[RetrievedChunk],
        rewrite_query:  bool  = True,
        max_tokens:     int   = 1024,
        conversation_history: List[Dict] = None,
    ) -> RAGResponse:
        """
        Full generation pipeline:
          1. Optionally rewrite query
          2. Build prompt from context
          3. Call Claude
          4. Parse response
        """
        t0 = time.time()

        # Step 1: Query rewriting
        rewritten = None
        if rewrite_query:
            rewritten = self.rewriter.rewrite(query, conversation_history)
            effective_query = rewritten
        else:
            effective_query = query

        # Step 2: Build prompt
        prompt, sources = self.builder.build(effective_query, chunks)

        # Step 3: Prepare messages (multi-turn aware)
        messages = []
        if conversation_history:
            messages.extend(conversation_history[-6:])  # last 3 turns (user+assistant)
        messages.append({"role": "user", "content": prompt})

        # Step 4: Call API with simple retry
        response = self._call_with_retry(messages, max_tokens)

        # Step 5: Parse
        answer_text = response.content[0].text
        confidence  = self._extract_confidence(answer_text)
        clean_answer = self._clean_answer(answer_text)

        latency = int((time.time() - t0) * 1000)

        return RAGResponse(
            query            = query,
            rewritten_query  = rewritten if rewritten != query else None,
            answer           = clean_answer,
            sources          = sources,
            confidence       = confidence,
            latency_ms       = latency,
            token_usage      = {
                "input_tokens":  response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total":         response.usage.input_tokens + response.usage.output_tokens,
            },
            model            = self.model,
            retrieved_chunks = chunks,
        )

    def _call_with_retry(
        self,
        messages:   List[Dict],
        max_tokens: int,
        retries:    int = 3,
    ):
        for attempt in range(retries):
            try:
                return self.client.messages.create(
                    model      = self.model,
                    max_tokens = max_tokens,
                    system     = PromptBuilder.SYSTEM_PROMPT,
                    messages   = messages,
                )
            except anthropic.RateLimitError:
                wait = 2 ** attempt
                print(f"[Generator] Rate limited. Retrying in {wait}s...")
                time.sleep(wait)
            except anthropic.APIError as e:
                print(f"[Generator] API error: {e}")
                raise
        raise RuntimeError("Max retries exceeded on Claude API call")

    def _extract_confidence(self, text: str) -> str:
        """Parse the confidence level from the response."""
        text_lower = text.lower()
        if "confidence: high" in text_lower:
            return "high"
        elif "confidence: medium" in text_lower:
            return "medium"
        elif "confidence: low" in text_lower:
            return "low"
        # Default based on hedging language
        if any(w in text_lower for w in ["unclear", "not enough", "don't have", "uncertain"]):
            return "low"
        return "medium"

    def _clean_answer(self, text: str) -> str:
        """Light cleanup: strip leading/trailing whitespace."""
        return text.strip()


# ─────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────

if __name__ == "__main__":
    from ingestion.chunker import IngestionPipeline, ChunkingStrategy
    from retrieval.vector_store import IndexBuilder

    pipeline = IngestionPipeline("data/documents", ChunkingStrategy.RECURSIVE)
    chunks   = pipeline.run()

    builder   = IndexBuilder()
    retriever = builder.build(chunks)

    gen   = Generator()
    query = "What is the monthly cost of running CrocCRM infrastructure?"
    hits  = retriever.retrieve(query, top_k=4, use_mmr=True)
    resp  = gen.generate(query, hits)
    resp.pretty_print()
