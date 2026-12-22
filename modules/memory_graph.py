"""SQLite tabanlı kalıcı bellek ve çevrimdışı TF-IDF (kelime + karakter n-gram) semantik arama katmanı."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from config import LONG_TERM_MEMORY_FILE, MEMORY_GRAPH_DB_FILE
from core.long_term_memory import LongTermMemory, MemoryFact

_TOKEN_RE = re.compile(r"[0-9a-zA-ZçğıöşüÇĞİÖŞÜ_]+", re.UNICODE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "ve",
        "ile",
        "bir",
        "bu",
        "şu",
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
        "the",
        "a",
        "an",
        "is",
        "are",
        "in",
        "of",
        "to",
        "for",
        "and",
    }
)

_LOCAL_DECISION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "proje",
        re.compile(
            r"(?:projem|geliştiriyorum|üzerinde çalışıyorum|inşa ediyorum)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tercih",
        re.compile(
            r"(?:tercih ederim|kullanıyorum|sevmem|istemiyorum|varsayılan olarak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hedef",
        re.compile(
            r"(?:hedefim|amacım|planlıyorum)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class GraphMemoryRecord:
    """SQLite bellek grafiğinde saklanan tek bir kayıt."""

    id: str
    category: str
    fact: str
    tags: str
    weight: float
    created_at: str


@dataclass(frozen=True, slots=True)
class MemoryMatch:
    """Semantik arama sonucunda dönen puanlı bellek kaydı."""

    record: GraphMemoryRecord
    score: float


class MemoryGraph:
    """Çevrimdışı TF-IDF semantik aramalı kalıcı bellek yöneticisi."""

    def __init__(
        self,
        *,
        db_file: Path | str = MEMORY_GRAPH_DB_FILE,
        long_term_memory: LongTermMemory | None = None,
        json_memory_file: Path | str = LONG_TERM_MEMORY_FILE,
    ) -> None:
        self.db_file = Path(db_file)
        self.db_file.parent.mkdir(parents=True, exist_ok=True)
        self._ltm = long_term_memory or LongTermMemory(
            memory_file=json_memory_file
        )
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_file), check_same_thread=False
        )
        self._init_schema()
        self.sync_from_long_term_memory()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    norm_fact TEXT NOT NULL UNIQUE,
                    tags TEXT NOT NULL DEFAULT '',
                    weight REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Veritabanı bağlantısını güvenli kapatır."""
        with self._lock:
            self._conn.close()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @staticmethod
    def _normalize_text(text: str) -> str:
        cleaned = re.sub(r"[^\w\sçğıöşüÇĞİÖŞÜ]", " ", text.casefold())
        return " ".join(cleaned.split())

    @classmethod
    def _extract_features(cls, text: str) -> list[str]:
        """Kelime tokenları ile 3-4 karakterlik n-gram özniteliklerini çıkarır."""
        words = [
            tok
            for tok in _TOKEN_RE.findall(text.casefold())
            if len(tok) > 1 and tok not in _STOPWORDS
        ]
        features: list[str] = list(words)
        for word in words:
            padded = f"<{word}>"
            if len(word) >= 3:
                for n in (3, 4):
                    if len(padded) >= n:
                        features.extend(
                            padded[i : i + n] for i in range(len(padded) - n + 1)
                        )
        return features

    def sync_from_long_term_memory(self) -> int:
        """LongTermMemory JSON dosyasındaki mevcut kayıtları SQLite grafiğine senkronize eder."""
        facts = self._ltm.list_facts()
        added = 0
        with self._lock:
            for item in facts:
                if self._insert_sqlite_only(
                    item.fact,
                    category=item.category,
                    fact_id=item.id,
                    created_at=item.created_at,
                ):
                    added += 1
        return added

    def _insert_sqlite_only(
        self,
        fact: str,
        *,
        category: str = "genel",
        tags: Sequence[str] | None = None,
        weight: float = 1.0,
        fact_id: str | None = None,
        created_at: str | None = None,
    ) -> GraphMemoryRecord | None:
        cleaned_fact = " ".join(fact.split())
        norm = self._normalize_text(cleaned_fact)
        if not norm:
            return None

        cleaned_cat = (category or "genel").strip().lower()
        tags_str = ", ".join(t.strip() for t in (tags or []) if t.strip())
        rec_id = fact_id or uuid.uuid4().hex[:8]
        ts = created_at or self._now_iso()

        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM memories WHERE norm_fact = ?",
                (norm,),
            ).fetchone()
            if existing is not None:
                return None

            self._conn.execute(
                """
                INSERT INTO memories (id, category, fact, norm_fact, tags, weight, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (rec_id, cleaned_cat, cleaned_fact, norm, tags_str, weight, ts),
            )
            self._conn.commit()
            return GraphMemoryRecord(
                id=rec_id,
                category=cleaned_cat,
                fact=cleaned_fact,
                tags=tags_str,
                weight=weight,
                created_at=ts,
            )

    def add_memory(
        self,
        fact: str,
        *,
        category: str = "genel",
        tags: Sequence[str] | None = None,
        weight: float = 1.0,
    ) -> GraphMemoryRecord | None:
        """Yeni kalıcı bilgiyi hem SQLite grafiğine hem LongTermMemory JSON'a ekler."""
        cleaned_fact = " ".join(fact.split())
        if not cleaned_fact:
            return None

        cleaned_cat = (category or "genel").strip().lower()
        with self._lock:
            ltm_entry: MemoryFact | None = self._ltm.add_fact(
                cleaned_fact, category=cleaned_cat
            )
            rec_id = ltm_entry.id if ltm_entry else uuid.uuid4().hex[:8]
            created_at = ltm_entry.created_at if ltm_entry else self._now_iso()
            return self._insert_sqlite_only(
                cleaned_fact,
                category=cleaned_cat,
                tags=tags,
                weight=weight,
                fact_id=rec_id,
                created_at=created_at,
            )

    def list_memories(self) -> list[GraphMemoryRecord]:
        """Kayıtlı tüm bellek düğümlerini kronolojik sırayla döndürür."""
        self.sync_from_long_term_memory()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, category, fact, tags, weight, created_at
                FROM memories
                ORDER BY created_at ASC, rowid ASC
                """
            ).fetchall()
        return [
            GraphMemoryRecord(
                id=row[0],
                category=row[1],
                fact=row[2],
                tags=row[3],
                weight=float(row[4]),
                created_at=row[5],
            )
            for row in rows
        ]

    def clear(self) -> int:
        """Hem SQLite grafiğini hem LongTermMemory JSON deposunu temizler."""
        with self._lock:
            count_row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
            sqlite_count = int(count_row[0]) if count_row else 0
            self._conn.execute("DELETE FROM memories")
            self._conn.commit()
            ltm_count = self._ltm.clear()
            return max(sqlite_count, ltm_count)

    def capture_local_decisions(self, user_message: str) -> list[GraphMemoryRecord]:
        """Çevrimdışı modda açık tercih/proje/karar cümlelerini hafif kurallarla yakalar."""
        cleaned = " ".join(user_message.split())
        if len(cleaned) < 12 or cleaned.endswith("?"):
            return []

        captured: list[GraphMemoryRecord] = []
        for category, pattern in _LOCAL_DECISION_PATTERNS:
            if pattern.search(cleaned):
                saved = self.add_memory(cleaned, category=category)
                if saved is not None:
                    captured.append(saved)
                break
        return captured

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.05,
    ) -> list[MemoryMatch]:
        """Yerel TF-IDF + karakter n-gram kosinüs benzerliğiyle en alakalı kayıtları döndürür."""
        records = self.list_memories()
        if not records:
            return []

        q_features = self._extract_features(query)
        if not q_features:
            return [
                MemoryMatch(record=rec, score=0.0)
                for rec in records[:top_k]
            ]

        doc_features_list = [
            self._extract_features(f"{rec.category} {rec.fact} {rec.tags}")
            for rec in records
        ]

        vocab: dict[str, int] = {}
        for feat in q_features:
            if feat not in vocab:
                vocab[feat] = len(vocab)
        for feats in doc_features_list:
            for feat in feats:
                if feat not in vocab:
                    vocab[feat] = len(vocab)

        if not vocab:
            return []

        import numpy as np

        num_docs = len(records)
        df: Counter[str] = Counter()
        for feats in doc_features_list:
            for unique_f in set(feats):
                df[unique_f] += 1

        idf = np.ones(len(vocab), dtype=np.float32)
        for term, idx in vocab.items():
            idf[idx] = math.log((num_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0

        def _vectorize(feats: Sequence[str]) -> np.ndarray:
            vec = np.zeros(len(vocab), dtype=np.float32)
            counts = Counter(feats)
            for feat, cnt in counts.items():
                idx = vocab.get(feat)
                if idx is not None:
                    vec[idx] = (1.0 + math.log(cnt)) * idf[idx]
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 0 else vec

        q_vec = _vectorize(q_features)
        if float(np.linalg.norm(q_vec)) == 0.0:
            return []

        matches: list[MemoryMatch] = []
        for rec, feats in zip(records, doc_features_list):
            d_vec = _vectorize(feats)
            cosine = float(np.dot(q_vec, d_vec))
            weighted = cosine * max(0.1, rec.weight)
            if weighted >= min_score:
                matches.append(MemoryMatch(record=rec, score=weighted))

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:top_k]

    def format_top_k_for_prompt(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_chars: int = 800,
    ) -> str:
        """Sorguyla en alakalı top-k bellek kaydını bağlam sınırını aşmadan biçimlendirir."""
        records = self.list_memories()
        if not records:
            return ""

        matches = self.search(query, top_k=top_k)
        selected: list[GraphMemoryRecord] = [m.record for m in matches]

        # Sorguyla eşleşme azsa temel kimlik/hedef kayıtlarını da koru
        if len(selected) < top_k:
            selected_ids = {r.id for r in selected}
            for rec in records:
                if rec.id not in selected_ids and rec.category in {
                    "kimlik",
                    "hedef",
                    "teknik",
                }:
                    selected.append(rec)
                    selected_ids.add(rec.id)
                    if len(selected) >= top_k:
                        break

        if not selected:
            selected = records[:top_k]

        lines = [
            "## Semantik Uzun Süreli Bellek (İlgili Kayıtlar)",
        ]
        used_chars = len(lines[0])
        for rec in selected[:top_k]:
            line = f"- [{rec.category}] {rec.fact}"
            if used_chars + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used_chars += len(line) + 1

        return "\n".join(lines) if len(lines) > 1 else ""
