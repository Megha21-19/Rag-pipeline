"""
RAG Pipeline — Main Orchestrator
==================================
Ties together all modules:
  Ingestion → Indexing → Retrieval → Generation → Evaluation

Run modes:
  python main.py build     — Build and persist the index
  python main.py query     — Interactive Q&A loop
  python main.py eval      — Run full evaluation suite
  python main.py demo      — Run a curated demo
  python main.py compare   — Compare chunking strategies
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

# ── Ensure src is on the path ───────────────────────────────────────────
ROOT    = Path(__file__).parent
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from ingestion.chunker import IngestionPipeline, ChunkingStrategy
from retrieval.vector_store import IndexBuilder, HybridRetriever
from generation.generator import Generator
from evaluation.evaluator import EvaluationSuite, TEST_DATASET

# ── Rich for terminal output ─────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.progress import track
    from rich import print as rprint
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    console = None


# ─────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────

CONFIG = {
    "docs_dir":       str(ROOT / "data" / "documents"),
    "index_dir":      str(ROOT / "data" / "index"),
    "strategy":       ChunkingStrategy.RECURSIVE,
    "max_tokens":     400,
    "overlap":        80,
    "top_k":          5,
    "use_mmr":        True,
    "mmr_lambda":     0.5,
    "alpha":          0.7,   # hybrid weight (dense vs BM25)
    "model":          "claude-sonnet-4-20250514",
    "embed_model":    "all-MiniLM-L6-v2",
}


# ─────────────────────────────────────────
# Pipeline Builder
# ─────────────────────────────────────────

def build_index(save: bool = True) -> tuple:
    """Build the full index from scratch."""
    print_header("BUILDING RAG INDEX")

    # Step 1: Ingest
    print_step("1/3", "Ingesting documents")
    ingestion = IngestionPipeline(
        docs_dir    = CONFIG["docs_dir"],
        strategy    = CONFIG["strategy"],
        max_tokens  = CONFIG["max_tokens"],
        overlap     = CONFIG["overlap"],
    )
    chunks = ingestion.run()

    # Step 2: Embed + Index
    print_step("2/3", f"Embedding {len(chunks)} chunks")
    builder = IndexBuilder(model_name=CONFIG["embed_model"])
    retriever = builder.build(chunks)

    if save:
        builder.save(CONFIG["index_dir"])
        print(f"\n  ✓ Index saved to {CONFIG['index_dir']}")

    # Step 3: Generator
    print_step("3/3", "Initializing generator")
    generator = Generator(model=CONFIG["model"])

    print("\n  ✓ RAG pipeline ready\n")
    return retriever, generator, builder


def load_or_build(rebuild: bool = False) -> tuple:
    """Load cached index or rebuild if not found."""
    index_dir = Path(CONFIG["index_dir"])
    if not rebuild and (index_dir / "index.faiss").exists():
        print_header("LOADING CACHED INDEX")
        builder   = IndexBuilder(model_name=CONFIG["embed_model"])
        retriever = builder.load(CONFIG["index_dir"])
        generator = Generator(model=CONFIG["model"])
        print(f"  ✓ Loaded {retriever.vs.index.ntotal} vectors from cache\n")
        return retriever, generator, builder
    else:
        return build_index(save=True)


# ─────────────────────────────────────────
# Interactive Q&A
# ─────────────────────────────────────────

def interactive_loop(retriever: HybridRetriever, generator: Generator):
    """Run an interactive question-answering REPL."""
    print_header("INTERACTIVE Q&A  |  Type 'quit' to exit, 'sources' to toggle")

    show_sources = True
    history      = []

    while True:
        print()
        try:
            query = input("  ASK > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  Goodbye!\n")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("\n  Goodbye!\n")
            break
        if query.lower() == "sources":
            show_sources = not show_sources
            print(f"  Source display: {'ON' if show_sources else 'OFF'}")
            continue
        if query.lower() == "clear":
            history = []
            print("  Conversation history cleared.")
            continue

        # Retrieve
        results = retriever.retrieve(
            query,
            top_k      = CONFIG["top_k"],
            use_mmr    = CONFIG["use_mmr"],
            mmr_lambda = CONFIG["mmr_lambda"],
        )

        # Generate
        response = generator.generate(query, results, conversation_history=history)

        # Display
        print(f"\n  {'─'*60}")
        print(f"  ANSWER ({response.confidence.upper()} confidence, {response.latency_ms}ms):")
        print(f"  {'─'*60}")
        for line in response.answer.split('\n'):
            print(f"  {line}")

        if show_sources and response.sources:
            print(f"\n  SOURCES:")
            for s in response.sources[:3]:
                print(f"    • [{s['filename']}] {s['snippet'][:70]}...")

        # Update conversation history for multi-turn
        history.append({"role": "user",      "content": query})
        history.append({"role": "assistant",  "content": response.answer})
        if len(history) > 12:
            history = history[-12:]  # Keep last 6 turns


# ─────────────────────────────────────────
# Demo Mode
# ─────────────────────────────────────────

DEMO_QUERIES = [
    "What product types does CrocCRM support?",
    "How does the three-tier email classification pipeline work?",
    "What is the current monthly infrastructure cost?",
    "What is CrocCRM's patent-pending technology?",
    "What data retention policy applies to audit logs?",
    "What are the RBAC roles in the platform?",
]

def run_demo(retriever: HybridRetriever, generator: Generator):
    """Run a preset demo with curated questions."""
    print_header("RAG PIPELINE DEMO")
    total_latency = 0
    total_tokens  = 0

    for i, query in enumerate(DEMO_QUERIES, 1):
        print(f"\n  [{i}/{len(DEMO_QUERIES)}] {query}")
        print(f"  {'·'*60}")

        results  = retriever.retrieve(query, top_k=4, use_mmr=True)
        response = generator.generate(query, results)

        total_latency += response.latency_ms
        total_tokens  += response.token_usage.get("total", 0)

        print(f"\n  {response.answer[:400]}{'...' if len(response.answer) > 400 else ''}")
        print(f"\n  → Confidence: {response.confidence.upper()}  |  "
              f"Latency: {response.latency_ms}ms  |  "
              f"Sources: {', '.join(s['filename'] for s in response.sources[:2])}")
        time.sleep(0.5)

    print(f"\n  {'─'*60}")
    print(f"  DEMO SUMMARY")
    print(f"  {'─'*60}")
    print(f"  Queries run     : {len(DEMO_QUERIES)}")
    print(f"  Total latency   : {total_latency}ms  (avg {total_latency//len(DEMO_QUERIES)}ms)")
    print(f"  Total tokens    : {total_tokens:,}")
    print(f"  Est. API cost   : ${total_tokens * 0.000003:.4f}")
    print()


# ─────────────────────────────────────────
# Chunking Strategy Comparison
# ─────────────────────────────────────────

def compare_strategies():
    """Compare all 4 chunking strategies on a sample document."""
    print_header("CHUNKING STRATEGY COMPARISON")

    ingestion = IngestionPipeline(
        docs_dir    = CONFIG["docs_dir"],
        strategy    = ChunkingStrategy.RECURSIVE,
        max_tokens  = 400,
    )
    results = ingestion.compare_strategies("technical_architecture.txt")

    print(f"\n  Document: technical_architecture.txt")
    print(f"\n  {'Strategy':<20} {'Chunks':>7} {'Avg Tok':>8} {'Min':>6} {'Max':>6} {'Total':>8}")
    print(f"  {'─'*60}")
    for strategy, m in results.items():
        print(f"  {strategy:<20} {m['num_chunks']:>7} {m['avg_tokens']:>8.1f} "
              f"{m['min_tokens']:>6} {m['max_tokens']:>6} {m['total_tokens']:>8}")
    print()


# ─────────────────────────────────────────
# Full Evaluation
# ─────────────────────────────────────────

def run_evaluation(retriever: HybridRetriever, generator: Generator, subset: int = None):
    """Run the full evaluation suite."""
    test_cases = TEST_DATASET[:subset] if subset else TEST_DATASET
    suite      = EvaluationSuite(retriever, generator, k=CONFIG["top_k"])
    results, aggregates = suite.run(test_cases, verbose=True)

    # Save report to JSON
    report_path = ROOT / "data" / "eval_report.json"
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        # Serialize (convert dataclasses to dicts)
        serializable = {
            "config":     CONFIG.copy(),
            "aggregates": aggregates,
            "per_query": [
                {
                    "id":          r.query_id,
                    "query":       r.query,
                    "difficulty":  r.difficulty,
                    "category":    r.category,
                    "latency_ms":  r.latency_ms,
                    "confidence":  r.confidence,
                    "precision_at_k": r.retrieval.precision_at_k,
                    "recall_at_k":    r.retrieval.recall_at_k,
                    "mrr":            r.retrieval.mrr,
                    "ndcg":           r.retrieval.ndcg_at_k,
                    "rouge_l":        r.generation.rouge_l,
                    "faithfulness":   r.generation.faithfulness,
                    "answer":     r.answer[:300],
                    "reference":  r.reference,
                }
                for r in results
            ]
        }
        # Convert non-serializable
        serializable["config"]["strategy"] = str(serializable["config"]["strategy"])
        json.dump(serializable, f, indent=2)

    print(f"  ✓ Eval report saved to {report_path}")
    return results, aggregates


# ─────────────────────────────────────────
# Print Helpers
# ─────────────────────────────────────────

def print_header(title: str):
    border = "═" * 65
    print(f"\n  {border}")
    print(f"  {title}")
    print(f"  {border}")

def print_step(step: str, desc: str):
    print(f"\n  [{step}] {desc}...")


# ─────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CrocCRM RAG Pipeline — AI Engineer Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  build    Build and cache the vector index
  query    Interactive Q&A session
  eval     Run full evaluation suite (requires API key)
  demo     Run a curated demo (requires API key)
  compare  Compare chunking strategies (no API key needed)
        """
    )
    parser.add_argument("mode", choices=["build", "query", "eval", "demo", "compare"],
                        nargs="?", default="demo")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild index from scratch")
    parser.add_argument("--subset", type=int, default=None,
                        help="Limit eval to first N test cases")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve")
    args = parser.parse_args()

    CONFIG["top_k"] = args.top_k

    # Check API key for modes that need it
    api_modes = {"query", "eval", "demo"}
    if args.mode in api_modes and not os.getenv("ANTHROPIC_API_KEY"):
        print(f"\n  ERROR: ANTHROPIC_API_KEY environment variable not set.")
        print(f"  Set it with: export ANTHROPIC_API_KEY='your-key-here'\n")
        sys.exit(1)

    if args.mode == "compare":
        compare_strategies()
        return

    if args.mode == "build":
        build_index(save=True)
        return

    # All other modes need the full pipeline
    retriever, generator, _ = load_or_build(rebuild=args.rebuild)

    if args.mode == "query":
        interactive_loop(retriever, generator)
    elif args.mode == "demo":
        run_demo(retriever, generator)
    elif args.mode == "eval":
        run_evaluation(retriever, generator, subset=args.subset)


if __name__ == "__main__":
    main()
