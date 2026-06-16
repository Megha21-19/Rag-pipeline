"""
RAG Pipeline — Module 1: Document Ingestion & Chunking
========================================================
Handles loading documents, cleaning text, and applying
multiple chunking strategies: fixed-size, sentence-based,
paragraph-based, and recursive hierarchical chunking.

Token counting: lightweight word-level approximation.
"""

import os
import re
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum


# ─────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────

class ChunkingStrategy(str, Enum):
    FIXED_SIZE = "fixed_size"
    SENTENCE   = "sentence"
    PARAGRAPH  = "paragraph"
    RECURSIVE  = "recursive"


@dataclass
class Document:
    doc_id:   str
    filename: str
    filepath: str
    content:  str
    metadata: Dict = field(default_factory=dict)

    @property
    def word_count(self) -> int:
        return len(self.content.split())

    @property
    def char_count(self) -> int:
        return len(self.content)


@dataclass
class Chunk:
    chunk_id:   str
    doc_id:     str
    filename:   str
    text:       str
    strategy:   str
    chunk_idx:  int
    start_char: int
    end_char:   int
    token_count: int
    metadata:   Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────
# Lightweight Tokenizer (no external downloads)
# ─────────────────────────────────────────

class SimpleTokenizer:
    """
    Word-level tokenizer. Approximates BPE token counts reasonably well
    for English text (BPE tokens ≈ 1.3x word count for technical text).
    No network downloads required.
    """

    def count(self, text: str) -> int:
        """Approximate token count: word count * 1.3 for subword inflation."""
        words = text.split()
        return max(1, int(len(words) * 1.3))

    def encode(self, text: str) -> List[str]:
        """Tokenize to words (for fixed-size chunking)."""
        return text.split()

    def decode(self, tokens: List[str]) -> str:
        return ' '.join(tokens)


# ─────────────────────────────────────────
# Text Cleaner
# ─────────────────────────────────────────

class TextCleaner:
    @staticmethod
    def clean(text: str) -> str:
        text = text.replace('\u2013', '-').replace('\u2014', '-')
        text = text.replace('\u201c', '"').replace('\u201d', '"')
        text = text.replace('\u2018', "'").replace('\u2019', "'")
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        return text.strip()


# ─────────────────────────────────────────
# Chunking Engine
# ─────────────────────────────────────────

class ChunkingEngine:
    """
    Four chunking strategies, all token-budget-aware.
    Uses SimpleTokenizer (no external downloads).
    """

    def __init__(self):
        self.tok     = SimpleTokenizer()
        self.cleaner = TextCleaner()

    def count_tokens(self, text: str) -> int:
        return self.tok.count(text)

    def _make_chunk_id(self, doc_id: str, idx: int, text: str) -> str:
        raw = f"{doc_id}:{idx}:{text[:50]}"
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    # ── Strategy 1: Fixed-Size ────────────────────────────────────────────
    def fixed_size_chunks(self, doc: Document, chunk_size: int = 300, overlap: int = 60) -> List[Chunk]:
        text   = self.cleaner.clean(doc.content)
        words  = self.tok.encode(text)
        chunks = []
        step   = max(1, chunk_size - overlap)
        idx    = 0

        for start in range(0, len(words), step):
            end        = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text  = self.tok.decode(chunk_words)
            start_char  = len(self.tok.decode(words[:start]))
            end_char    = start_char + len(chunk_text)

            chunks.append(Chunk(
                chunk_id    = self._make_chunk_id(doc.doc_id, idx, chunk_text),
                doc_id      = doc.doc_id,
                filename    = doc.filename,
                text        = chunk_text,
                strategy    = ChunkingStrategy.FIXED_SIZE,
                chunk_idx   = idx,
                start_char  = start_char,
                end_char    = end_char,
                token_count = self.count_tokens(chunk_text),
                metadata    = {**doc.metadata, "chunk_size": chunk_size, "overlap": overlap},
            ))
            idx += 1
            if end == len(words):
                break

        return chunks

    # ── Strategy 2: Sentence ─────────────────────────────────────────────
    def sentence_chunks(self, doc: Document, max_tokens: int = 300, min_tokens: int = 30) -> List[Chunk]:
        text      = self.cleaner.clean(doc.content)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks, current, current_tok, idx, pos = [], [], 0, 0, 0

        for sent in sentences:
            sent_tok = self.count_tokens(sent)
            if current and current_tok + sent_tok > max_tokens:
                chunk_text = ' '.join(current)
                if self.count_tokens(chunk_text) >= min_tokens:
                    chunks.append(Chunk(
                        chunk_id    = self._make_chunk_id(doc.doc_id, idx, chunk_text),
                        doc_id      = doc.doc_id, filename=doc.filename, text=chunk_text,
                        strategy    = ChunkingStrategy.SENTENCE, chunk_idx=idx,
                        start_char  = pos - len(chunk_text), end_char=pos,
                        token_count = self.count_tokens(chunk_text),
                        metadata    = {**doc.metadata, "sentence_count": len(current)},
                    ))
                    idx += 1
                current, current_tok = [], 0
            current.append(sent)
            current_tok += sent_tok
            pos += len(sent) + 1

        if current:
            chunk_text = ' '.join(current)
            chunks.append(Chunk(
                chunk_id    = self._make_chunk_id(doc.doc_id, idx, chunk_text),
                doc_id      = doc.doc_id, filename=doc.filename, text=chunk_text,
                strategy    = ChunkingStrategy.SENTENCE, chunk_idx=idx,
                start_char  = pos - len(chunk_text), end_char=pos,
                token_count = self.count_tokens(chunk_text),
                metadata    = {**doc.metadata, "sentence_count": len(current)},
            ))
        return chunks

    # ── Strategy 3: Paragraph ────────────────────────────────────────────
    def paragraph_chunks(self, doc: Document, max_tokens: int = 400) -> List[Chunk]:
        text       = self.cleaner.clean(doc.content)
        paragraphs = [p.strip() for p in re.split(r'\n\n+', text) if p.strip()]
        chunks, buffer, buf_tok, idx, pos = [], [], 0, 0, 0

        for para in paragraphs:
            para_tok = self.count_tokens(para)

            if para_tok > max_tokens:
                if buffer:
                    ct = '\n\n'.join(buffer)
                    chunks.append(Chunk(
                        chunk_id=self._make_chunk_id(doc.doc_id, idx, ct),
                        doc_id=doc.doc_id, filename=doc.filename, text=ct,
                        strategy=ChunkingStrategy.PARAGRAPH, chunk_idx=idx,
                        start_char=0, end_char=len(ct),
                        token_count=self.count_tokens(ct), metadata={**doc.metadata},
                    ))
                    idx += 1
                    buffer, buf_tok = [], 0

                sentences = re.split(r'(?<=[.!?])\s+', para)
                sb, st = [], 0
                for sent in sentences:
                    s_tok = self.count_tokens(sent)
                    if sb and st + s_tok > max_tokens:
                        ct = ' '.join(sb)
                        chunks.append(Chunk(
                            chunk_id=self._make_chunk_id(doc.doc_id, idx, ct),
                            doc_id=doc.doc_id, filename=doc.filename, text=ct,
                            strategy=ChunkingStrategy.PARAGRAPH, chunk_idx=idx,
                            start_char=0, end_char=len(ct),
                            token_count=self.count_tokens(ct),
                            metadata={**doc.metadata, "split_from_large_para": True},
                        ))
                        idx += 1
                        sb, st = [], 0
                    sb.append(sent); st += s_tok
                if sb:
                    ct = ' '.join(sb)
                    chunks.append(Chunk(
                        chunk_id=self._make_chunk_id(doc.doc_id, idx, ct),
                        doc_id=doc.doc_id, filename=doc.filename, text=ct,
                        strategy=ChunkingStrategy.PARAGRAPH, chunk_idx=idx,
                        start_char=0, end_char=len(ct),
                        token_count=self.count_tokens(ct), metadata={**doc.metadata},
                    ))
                    idx += 1
                continue

            if buf_tok + para_tok > max_tokens and buffer:
                ct = '\n\n'.join(buffer)
                chunks.append(Chunk(
                    chunk_id=self._make_chunk_id(doc.doc_id, idx, ct),
                    doc_id=doc.doc_id, filename=doc.filename, text=ct,
                    strategy=ChunkingStrategy.PARAGRAPH, chunk_idx=idx,
                    start_char=pos - len(ct), end_char=pos,
                    token_count=self.count_tokens(ct), metadata={**doc.metadata},
                ))
                idx += 1
                buffer, buf_tok = [], 0

            buffer.append(para); buf_tok += para_tok; pos += len(para) + 2

        if buffer:
            ct = '\n\n'.join(buffer)
            chunks.append(Chunk(
                chunk_id=self._make_chunk_id(doc.doc_id, idx, ct),
                doc_id=doc.doc_id, filename=doc.filename, text=ct,
                strategy=ChunkingStrategy.PARAGRAPH, chunk_idx=idx,
                start_char=pos - len(ct), end_char=pos,
                token_count=self.count_tokens(ct), metadata={**doc.metadata},
            ))
        return chunks

    # ── Strategy 4: Recursive ────────────────────────────────────────────
    def recursive_chunks(self, doc: Document, max_tokens: int = 300) -> List[Chunk]:
        text       = self.cleaner.clean(doc.content)
        separators = ['\n\n\n', '\n\n', '\n', '. ', ' ']

        def _split(piece: str, depth: int = 0) -> List[str]:
            if self.count_tokens(piece) <= max_tokens:
                return [piece.strip()]
            if depth >= len(separators):
                words = piece.split()
                wsize = int(max_tokens / 1.3)
                return [' '.join(words[i:i+wsize]) for i in range(0, len(words), wsize)]
            sep    = separators[depth]
            parts  = piece.split(sep)
            result = []
            buf    = ""
            for part in parts:
                candidate = (buf + sep + part).strip() if buf else part.strip()
                if self.count_tokens(candidate) <= max_tokens:
                    buf = candidate
                else:
                    if buf:
                        result.extend(_split(buf, depth + 1))
                    buf = part.strip()
            if buf:
                result.extend(_split(buf, depth + 1))
            return result

        raw_splits = _split(text)
        chunks, pos = [], 0
        for idx, sp in enumerate(raw_splits):
            if not sp.strip():
                continue
            chunks.append(Chunk(
                chunk_id    = self._make_chunk_id(doc.doc_id, idx, sp),
                doc_id      = doc.doc_id, filename=doc.filename, text=sp.strip(),
                strategy    = ChunkingStrategy.RECURSIVE, chunk_idx=idx,
                start_char  = pos, end_char=pos + len(sp),
                token_count = self.count_tokens(sp),
                metadata    = {**doc.metadata},
            ))
            pos += len(sp) + 1
        return chunks


# ─────────────────────────────────────────
# Document Loader
# ─────────────────────────────────────────

class DocumentLoader:
    def __init__(self, docs_dir: str):
        self.docs_dir = Path(docs_dir)

    def load_all(self) -> List[Document]:
        docs = []
        for fpath in sorted(self.docs_dir.glob("*.txt")):
            docs.append(self._load_txt(fpath))
        print(f"[Loader] Loaded {len(docs)} documents from {self.docs_dir}")
        return docs

    def _load_txt(self, fpath: Path) -> Document:
        content = fpath.read_text(encoding="utf-8")
        doc_id  = hashlib.md5(str(fpath).encode()).hexdigest()[:12]
        return Document(
            doc_id=doc_id, filename=fpath.name, filepath=str(fpath),
            content=content, metadata={"source": str(fpath), "format": "txt"},
        )


# ─────────────────────────────────────────
# Ingestion Pipeline
# ─────────────────────────────────────────

class IngestionPipeline:
    def __init__(self, docs_dir: str, strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
                 max_tokens: int = 300, overlap: int = 60):
        self.loader     = DocumentLoader(docs_dir)
        self.engine     = ChunkingEngine()
        self.strategy   = strategy
        self.max_tokens = max_tokens
        self.overlap    = overlap

    def run(self) -> List[Chunk]:
        documents  = self.loader.load_all()
        all_chunks = []
        for doc in documents:
            chunks = self._chunk(doc)
            all_chunks.extend(chunks)
            avg_t = sum(c.token_count for c in chunks) // max(len(chunks), 1)
            print(f"  [{doc.filename}] → {len(chunks)} chunks (strategy={self.strategy}, avg_tokens={avg_t})")
        print(f"\n[Ingestion] Total chunks: {len(all_chunks)}")
        return all_chunks

    def _chunk(self, doc: Document) -> List[Chunk]:
        if self.strategy == ChunkingStrategy.FIXED_SIZE:
            return self.engine.fixed_size_chunks(doc, self.max_tokens, self.overlap)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            return self.engine.sentence_chunks(doc, self.max_tokens)
        elif self.strategy == ChunkingStrategy.PARAGRAPH:
            return self.engine.paragraph_chunks(doc, self.max_tokens)
        else:
            return self.engine.recursive_chunks(doc, self.max_tokens)

    def compare_strategies(self, doc_filename: str) -> Dict:
        docs = self.loader.load_all()
        doc  = next((d for d in docs if d.filename == doc_filename), None)
        if not doc:
            return {}
        results = {}
        for strat in ChunkingStrategy:
            self.strategy = strat
            chunks = self._chunk(doc)
            toks   = [c.token_count for c in chunks]
            results[strat.value] = {
                "num_chunks": len(chunks),
                "avg_tokens": round(sum(toks)/max(len(toks),1), 1),
                "min_tokens": min(toks, default=0),
                "max_tokens": max(toks, default=0),
                "total_tokens": sum(toks),
            }
        return results


if __name__ == "__main__":
    pipeline = IngestionPipeline("data/documents", ChunkingStrategy.RECURSIVE)
    chunks   = pipeline.run()
    print(f"\nSample chunk:\n{'─'*60}")
    print(f"ID     : {chunks[0].chunk_id}")
    print(f"Source : {chunks[0].filename}")
    print(f"Tokens : {chunks[0].token_count}")
    print(f"Text   :\n{chunks[0].text[:300]}...")
