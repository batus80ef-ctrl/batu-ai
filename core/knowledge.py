"""Yerel bilgi bankası indeksleme ve RAG (Vektör + BM25 yedek arama) motoru."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import (
    API_KEY_PLACEHOLDER,
    EMBEDDING_FALLBACK_MODELS,
    EMBEDDING_MODEL,
    KNOWLEDGE_BASE_DIR,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_MIN_BM25_SCORE,
    RAG_MIN_VECTOR_SCORE,
    RAG_TOP_K,
    RETRY_BASE_DELAY,
    RETRY_STATUS_CODES,
    VECTOR_STORE_FILE,
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md", ".py"})
_TOKEN_RE = re.compile(r"[0-9a-zA-ZçğıöşüÇĞİÖŞÜ_]+", re.UNICODE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "ve",
        "ile",
        "bir",
        "bu",
        "şu",
        "o",
        "da",
        "de",
        "ki",
        "mi",
        "mı",
        "mu",
        "mü",
        "için",
        "gibi",
        "daha",
        "en",
        "ne",
        "nedir",
        "nasıl",
        "neden",
        "hangi",
        "var",
        "yok",
        "ama",
        "fakat",
        "ancak",
        "veya",
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "of",
        "to",
        "for",
        "and",
        "or",
        "what",
        "how",
    }
)


class KnowledgeBaseError(Exception):
    """Bilgi bankası okuma veya indeksleme hatası."""


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """İndekslenmiş tek bir belge özeti."""

    source: str
    file_type: str
    chunk_count: int
    has_embeddings: bool
    updated_at: str


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Arama sonucunda dönen bağlam parçası."""

    source: str
    chunk_index: int
    content: str
    score: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    """RAG arama sonucunu ve kullanılan yöntemi taşır."""

    chunks: list[RetrievedChunk]
    used_keyword_fallback: bool = False

    @property
    def sources(self) -> list[str]:
        """Yinelenmeden sıralı kaynak dosya listesini döndürür."""
        seen: list[str] = []
        for chunk in self.chunks:
            if chunk.source not in seen:
                seen.append(chunk.source)
        return seen


@dataclass(frozen=True, slots=True)
class IndexSyncReport:
    """İndeksleme işlemi raporu."""

    total_documents: int
    total_chunks: int
    reindexed_documents: int
    removed_documents: int
    embeddings_ready: bool


class KnowledgeBase:
    """Yerel belgeleri okur, parçalara ayırır ve hibrit/yedekli RAG araması sağlar."""

    def __init__(
        self,
        api_key: str = "",
        *,
        knowledge_dir: Path | str = KNOWLEDGE_BASE_DIR,
        vector_store_file: Path | str = VECTOR_STORE_FILE,
        embedding_model: str = EMBEDDING_MODEL,
        embedding_fallback_models: Sequence[str] | None = None,
        chunk_size: int = RAG_CHUNK_SIZE,
        chunk_overlap: int = RAG_CHUNK_OVERLAP,
        min_vector_score: float = RAG_MIN_VECTOR_SCORE,
        min_bm25_score: float = RAG_MIN_BM25_SCORE,
        max_retries: int = 1,
        retry_base_delay: float = RETRY_BASE_DELAY,
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_file = Path(vector_store_file)
        self.vector_store_file.parent.mkdir(parents=True, exist_ok=True)

        self.embedding_model = embedding_model
        self.embedding_fallback_models = (
            list(embedding_fallback_models)
            if embedding_fallback_models is not None
            else list(EMBEDDING_FALLBACK_MODELS)
        )
        self.chunk_size = max(200, chunk_size)
        self.chunk_overlap = max(0, min(chunk_overlap, self.chunk_size // 2))
        self.min_vector_score = min_vector_score
        self.min_bm25_score = min_bm25_score
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)

        cleaned_key = (api_key or "").strip()
        self._client: genai.Client | None = (
            genai.Client(api_key=cleaned_key)
            if cleaned_key and cleaned_key != API_KEY_PLACEHOLDER
            else None
        )

        self._lock = threading.RLock()
        self._store: dict[str, Any] = self._load_store()
        self.active_embedding_model: str = str(
            self._store.get("embedding_model") or self.embedding_model
        )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens = _TOKEN_RE.findall(text.casefold())
        return [tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS]

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(65536), b""):
                digest.update(block)
        return digest.hexdigest()

    def _load_store(self) -> dict[str, Any]:
        if not self.vector_store_file.exists():
            return {"version": 1, "embedding_model": self.embedding_model, "documents": {}}
        try:
            raw = json.loads(self.vector_store_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("documents"), dict):
                return raw
        except (OSError, json.JSONDecodeError):
            pass
        return {"version": 1, "embedding_model": self.embedding_model, "documents": {}}

    def _save_store(self) -> None:
        tmp_path = self.vector_store_file.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(
                json.dumps(self._store, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.vector_store_file)
        except OSError as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise KnowledgeBaseError(
                f"Vektör indeksi kaydedilemedi: {exc}"
            ) from exc

    @staticmethod
    def _read_document_text(file_path: Path) -> str:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            import pypdf

            reader = pypdf.PdfReader(str(file_path))
            pages: list[str] = []
            for idx, page in enumerate(reader.pages, start=1):
                extracted = (page.extract_text() or "").strip()
                if extracted:
                    pages.append(f"[Sayfa {idx}]\n{extracted}")
            return "\n\n".join(pages)
        return file_path.read_text(encoding="utf-8", errors="replace")

    def chunk_text(self, text: str) -> list[str]:
        """Metni anlamlı paragraf/satır sınırlarına dikkat ederek parçalara ayırır."""
        cleaned = text.strip()
        if not cleaned:
            return []

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        chunks: list[str] = []
        current = ""

        def _flush_with_overlap(chunk_text: str) -> str:
            chunks.append(chunk_text)
            if self.chunk_overlap <= 0 or len(chunk_text) <= self.chunk_overlap:
                return ""
            return chunk_text[-self.chunk_overlap :].lstrip()

        for para in paragraphs:
            if len(para) > self.chunk_size:
                if current:
                    current = _flush_with_overlap(current)
                step = max(1, self.chunk_size - self.chunk_overlap)
                for start in range(0, len(para), step):
                    piece = para[start : start + self.chunk_size].strip()
                    if piece:
                        chunks.append(piece)
                current = ""
                continue

            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                current = _flush_with_overlap(current)
                combined = f"{current}\n\n{para}".strip() if current else para
                if len(combined) <= self.chunk_size:
                    current = combined
                else:
                    chunks.append(para)
                    current = ""

        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _is_retryable(exc: genai_errors.APIError) -> bool:
        code = getattr(exc, "code", None)
        status = (getattr(exc, "status", None) or "").upper()
        if code in RETRY_STATUS_CODES or status in {
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
        }:
            return True
        text = str(exc).upper()
        return "503" in text or "429" in text

    def _build_embedding_chain(
        self, preferred_model: str | None = None
    ) -> list[str]:
        chain: list[str] = []
        candidates = (
            (preferred_model,) if preferred_model else ()
        ) + (self.embedding_model, *self.embedding_fallback_models)
        for model_name in candidates:
            cleaned = (model_name or "").strip()
            if cleaned and cleaned not in chain:
                chain.append(cleaned)
        return chain

    def _embed_texts(
        self,
        texts: Sequence[str],
        *,
        task_type: str,
        preferred_model: str | None = None,
    ) -> list[list[float]] | None:
        if not texts or self._client is None:
            return None

        model_chain = self._build_embedding_chain(preferred_model)
        batch_size = 32

        for model_name in model_chain:
            all_vectors: list[list[float]] = []
            model_failed = False

            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                config = types.EmbedContentConfig(task_type=task_type)
                vectors_for_batch: list[list[float]] | None = None

                for attempt in range(self.max_retries + 1):
                    try:
                        response = self._client.models.embed_content(
                            model=model_name,
                            contents=batch,
                            config=config,
                        )
                        embeddings = getattr(response, "embeddings", None) or []
                        extracted = [
                            list(item.values)
                            for item in embeddings
                            if getattr(item, "values", None)
                        ]
                        if len(extracted) == len(batch):
                            vectors_for_batch = extracted
                        break
                    except genai_errors.APIError as exc:
                        if self._is_retryable(exc) and attempt < self.max_retries:
                            delay = self.retry_base_delay * (2**attempt)
                            if delay > 0:
                                time.sleep(delay)
                            continue
                        break
                    except Exception:
                        break

                if vectors_for_batch is None:
                    model_failed = True
                    break
                all_vectors.extend(vectors_for_batch)

            if not model_failed and len(all_vectors) == len(texts):
                self.active_embedding_model = model_name
                return all_vectors

        return None

    def _discover_files(self) -> list[Path]:
        if not self.knowledge_dir.exists():
            return []
        files = [
            path
            for path in self.knowledge_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        files.sort(key=lambda p: p.relative_to(self.knowledge_dir).as_posix())
        return files

    def sync_index(
        self,
        *,
        force: bool = False,
        allow_remote_embeddings: bool = True,
    ) -> IndexSyncReport:
        """knowledge_base/ içindeki belgeleri tarar ve yerel indeksi günceller."""
        with self._lock:
            files = self._discover_files()
            documents: dict[str, Any] = self._store.setdefault("documents", {})
            active_sources: set[str] = set()
            reindexed_count = 0
            embeddings_ready = True
            changed = False

            for file_path in files:
                source = file_path.relative_to(self.knowledge_dir).as_posix()
                active_sources.add(source)
                stat = file_path.stat()
                existing_doc = documents.get(source)

                if (
                    not force
                    and isinstance(existing_doc, dict)
                    and existing_doc.get("mtime_ns") == stat.st_mtime_ns
                    and existing_doc.get("size") == stat.st_size
                ):
                    chunks_meta = existing_doc.get("chunks", [])
                    has_missing_emb = any(
                        not c.get("embedding") for c in chunks_meta
                    )
                    if not has_missing_emb or self._client is None or not allow_remote_embeddings:
                        if has_missing_emb:
                            embeddings_ready = False
                        continue

                file_hash = self._compute_file_hash(file_path)
                if (
                    not force
                    and isinstance(existing_doc, dict)
                    and existing_doc.get("sha256") == file_hash
                ):
                    chunks_meta = existing_doc.get("chunks", [])
                    if chunks_meta and any(not c.get("embedding") for c in chunks_meta):
                        if self._client is not None and allow_remote_embeddings:
                            chunk_texts = [c["content"] for c in chunks_meta]
                            vectors = self._embed_texts(
                                chunk_texts, task_type="RETRIEVAL_DOCUMENT"
                            )
                            if vectors is not None:
                                for chunk_item, vec in zip(chunks_meta, vectors):
                                    chunk_item["embedding"] = vec
                                existing_doc["updated_at"] = self._now_iso()
                                reindexed_count += 1
                                changed = True
                            else:
                                embeddings_ready = False
                        else:
                            embeddings_ready = False
                    existing_doc["mtime_ns"] = stat.st_mtime_ns
                    existing_doc["size"] = stat.st_size
                    continue

                try:
                    raw_text = self._read_document_text(file_path)
                except Exception:
                    continue

                text_chunks = self.chunk_text(raw_text)
                if not text_chunks:
                    continue

                vectors = (
                    self._embed_texts(
                        text_chunks, task_type="RETRIEVAL_DOCUMENT"
                    )
                    if allow_remote_embeddings
                    else None
                )
                if vectors is None:
                    embeddings_ready = False

                serialized_chunks: list[dict[str, Any]] = []
                for idx, chunk_text in enumerate(text_chunks):
                    serialized_chunks.append(
                        {
                            "chunk_index": idx,
                            "content": chunk_text,
                            "embedding": vectors[idx] if vectors is not None else None,
                        }
                    )

                documents[source] = {
                    "source": source,
                    "file_type": file_path.suffix.lower().lstrip("."),
                    "sha256": file_hash,
                    "mtime_ns": stat.st_mtime_ns,
                    "size": stat.st_size,
                    "updated_at": self._now_iso(),
                    "chunks": serialized_chunks,
                }
                reindexed_count += 1
                changed = True

            removed_keys = [src for src in list(documents) if src not in active_sources]
            for src in removed_keys:
                del documents[src]
                changed = True

            self._store["embedding_model"] = self.active_embedding_model
            if changed or not self.vector_store_file.exists():
                self._save_store()

            total_chunks = sum(
                len(doc.get("chunks", [])) for doc in documents.values()
            )
            return IndexSyncReport(
                total_documents=len(documents),
                total_chunks=total_chunks,
                reindexed_documents=reindexed_count,
                removed_documents=len(removed_keys),
                embeddings_ready=embeddings_ready and total_chunks > 0,
            )

    def list_documents(self) -> list[IndexedDocument]:
        """İndekslenmiş belgelerin listesini döndürür."""
        with self._lock:
            documents = self._store.get("documents", {})
            results: list[IndexedDocument] = []
            for source in sorted(documents):
                doc = documents[source]
                chunks = doc.get("chunks", [])
                has_emb = bool(chunks) and all(
                    bool(chunk.get("embedding")) for chunk in chunks
                )
                results.append(
                    IndexedDocument(
                        source=source,
                        file_type=str(doc.get("file_type", "-")),
                        chunk_count=len(chunks),
                        has_embeddings=has_emb,
                        updated_at=str(doc.get("updated_at", "")),
                    )
                )
            return results

    def _collect_all_chunks(self) -> list[tuple[str, int, str, list[float] | None]]:
        documents = self._store.get("documents", {})
        all_chunks: list[tuple[str, int, str, list[float] | None]] = []
        for source in sorted(documents):
            doc = documents[source]
            for chunk in doc.get("chunks", []):
                content = str(chunk.get("content", "")).strip()
                if not content:
                    continue
                all_chunks.append(
                    (
                        source,
                        int(chunk.get("chunk_index", 0)),
                        content,
                        chunk.get("embedding"),
                    )
                )
        return all_chunks

    def _vector_search(
        self,
        query_vector: list[float],
        all_chunks: Sequence[tuple[str, int, str, list[float] | None]],
        top_k: int,
    ) -> list[RetrievedChunk]:
        embedded_items = [
            (src, idx, content, vec)
            for src, idx, content, vec in all_chunks
            if isinstance(vec, list) and len(vec) == len(query_vector)
        ]
        if not embedded_items:
            return []

        import numpy as np

        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return []
        q_unit = q_arr / q_norm

        matrix = np.asarray(
            [item[3] for item in embedded_items], dtype=np.float32
        )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        normalized_matrix = matrix / norms

        scores = normalized_matrix @ q_unit
        ranked_indices = np.argsort(scores)[::-1]

        results: list[RetrievedChunk] = []
        for pos in ranked_indices[:top_k]:
            score = float(scores[pos])
            if score < self.min_vector_score:
                continue
            src, chunk_idx, content, _ = embedded_items[int(pos)]
            results.append(
                RetrievedChunk(
                    source=src,
                    chunk_index=chunk_idx,
                    content=content,
                    score=score,
                )
            )
        return results

    def _bm25_search(
        self,
        query: str,
        all_chunks: Sequence[tuple[str, int, str, list[float] | None]],
        top_k: int,
    ) -> list[RetrievedChunk]:
        query_tokens = self._tokenize(query)
        if not query_tokens or not all_chunks:
            return []

        doc_tokens_list = [self._tokenize(item[2]) for item in all_chunks]
        num_docs = len(doc_tokens_list)
        avg_dl = sum(len(t) for t in doc_tokens_list) / max(1, num_docs)
        if avg_dl == 0:
            return []

        df: Counter[str] = Counter()
        for tokens in doc_tokens_list:
            for unique_tok in set(tokens):
                df[unique_tok] += 1

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, int]] = []

        for doc_idx, tokens in enumerate(doc_tokens_list):
            if not tokens:
                continue
            tf = Counter(tokens)
            dl = len(tokens)
            score = 0.0
            for q_tok in query_tokens:
                freq = tf.get(q_tok, 0)
                if freq == 0:
                    continue
                doc_freq = df.get(q_tok, 0)
                idf = math.log((num_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            if score >= self.min_bm25_score:
                scored.append((score, doc_idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[RetrievedChunk] = []
        for score, doc_idx in scored[:top_k]:
            src, chunk_idx, content, _ = all_chunks[doc_idx]
            results.append(
                RetrievedChunk(
                    source=src,
                    chunk_index=chunk_idx,
                    content=content,
                    score=float(score),
                )
            )
        return results

    def search(
        self,
        query: str,
        *,
        top_k: int = RAG_TOP_K,
        auto_sync: bool = True,
        allow_remote_embeddings: bool = True,
    ) -> SearchResult:
        """Sorguya en alakalı bilgi parçalarını vektör araması veya BM25 yedek aramayla getirir."""
        cleaned = query.strip()
        if not cleaned:
            return SearchResult(chunks=[])

        with self._lock:
            if auto_sync:
                self.sync_index(allow_remote_embeddings=allow_remote_embeddings)

            all_chunks = self._collect_all_chunks()
            if not all_chunks:
                return SearchResult(chunks=[])

            has_any_embeddings = any(item[3] is not None for item in all_chunks)
            if (
                allow_remote_embeddings
                and has_any_embeddings
                and self._client is not None
            ):
                query_vectors = self._embed_texts(
                    [cleaned],
                    task_type="RETRIEVAL_QUERY",
                    preferred_model=self.active_embedding_model,
                )
                if query_vectors:
                    vector_hits = self._vector_search(
                        query_vectors[0], all_chunks, top_k
                    )
                    if vector_hits:
                        return SearchResult(
                            chunks=vector_hits, used_keyword_fallback=False
                        )
                    # Tam teknik terim/dosya adı sorguları için BM25 güvenlik ağı
                    bm25_hits = self._bm25_search(cleaned, all_chunks, top_k)
                    return SearchResult(
                        chunks=bm25_hits, used_keyword_fallback=bool(bm25_hits)
                    )

            bm25_hits = self._bm25_search(cleaned, all_chunks, top_k)
            return SearchResult(chunks=bm25_hits, used_keyword_fallback=True)
