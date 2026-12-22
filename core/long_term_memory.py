"""Kullanıcı hakkında kalıcı gerçekleri yöneten uzun süreli bellek modülü."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openai import OpenAI

from config import (
    API_KEY_PLACEHOLDER,
    DEFAULT_MODEL,
    FALLBACK_MODELS,
    LONG_TERM_MEMORY_FILE,
    MEMORY_EXTRACTOR_MODEL,
    RETRY_BASE_DELAY,
    RETRY_STATUS_CODES,
)

_EXTRACTION_SYSTEM_INSTRUCTION = """Sen bir uzun süreli bellek çıkarım modülüsün.
Görevin, kullanıcının mesajından KALICI ve uzun vadede geçerli kişisel gerçekleri çıkarmaktır.

Çıkarılacak Bilgi Türleri:
- İsim, unvan, rol veya uzmanlık alanı
- Devam eden projeler, ürün adları, kullanılan teknolojiler
- Kalıcı teknik hedefler, çalışma tarzı ve dil/format tercihleri

Kurallar:
1. Yalnızca uzun vadede geçerli kalıcı gerçekleri çıkar. Selamlaşma, tek seferlik soru veya geçici görevleri EKLEME.
2. Mevcut hafızada zaten aynı anlamı taşıyan bir gerçek varsa tekrar EKLEME.
3. Yeni bilgi eski bir gerçeği güncelliyor veya geçersiz kılıyorsa `replaces_id` alanına eski gerçeğin ID'sini yaz.
4. Yeni kalıcı bilgi yoksa `{"new_facts": []}` döndür.
5. Yanıtı yalnızca geçerli JSON olarak ver:
{
  "new_facts": [
    {
      "category": "kimlik | tercih | proje | hedef | teknik",
      "fact": "Kısa, üçüncü tekil şahıs veya net olgu cümlesi",
      "replaces_id": null
    }
  ]
}"""

_PUNCT_SPACE_RE = re.compile(r"[^\w\sçğıöşüÇĞİÖŞÜ]", re.UNICODE)


class LongTermMemoryError(Exception):
    """Uzun süreli bellek işlemleri sırasında oluşan hata."""


@dataclass(frozen=True, slots=True)
class MemoryFact:
    """Kalıcı bellekte saklanan tek bir bilgi birimi."""

    id: str
    category: str
    fact: str
    created_at: str


class LongTermMemory:
    """Kalıcı kullanıcı bilgilerini JSON dosyasında saklar ve arka planda günceller."""

    def __init__(
        self,
        api_key: str = "",
        *,
        memory_file: Path | str = LONG_TERM_MEMORY_FILE,
        extractor_model: str = MEMORY_EXTRACTOR_MODEL,
        fallback_models: Sequence[str] | None = None,
        max_retries: int = 1,
        retry_base_delay: float = RETRY_BASE_DELAY,
    ) -> None:
        self.memory_file = Path(memory_file)
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.extractor_model = extractor_model
        self.fallback_models = (
            list(fallback_models)
            if fallback_models is not None
            else list(FALLBACK_MODELS)
        )
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)

        cleaned_key = (api_key or "").strip()
        self._client: genai.Client | None = (
            genai.Client(api_key=cleaned_key)
            if cleaned_key and cleaned_key != API_KEY_PLACEHOLDER
            else None
        )

        self._lock = threading.RLock()
        self._threads_lock = threading.Lock()
        self._pending_threads: set[threading.Thread] = set()
        self._facts: list[MemoryFact] = self._load_from_disk()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @staticmethod
    def _normalize_text(text: str) -> str:
        cleaned = _PUNCT_SPACE_RE.sub(" ", text.casefold())
        return " ".join(cleaned.split())

    @classmethod
    def _is_duplicate_fact(
        cls,
        candidate: str,
        existing_facts: Sequence[MemoryFact],
    ) -> bool:
        norm_candidate = cls._normalize_text(candidate)
        if not norm_candidate:
            return True

        candidate_tokens = set(norm_candidate.split())
        for existing in existing_facts:
            norm_existing = cls._normalize_text(existing.fact)
            if norm_candidate == norm_existing:
                return True
            existing_tokens = set(norm_existing.split())
            if not candidate_tokens or not existing_tokens:
                continue
            union = candidate_tokens | existing_tokens
            jaccard = len(candidate_tokens & existing_tokens) / len(union)
            if jaccard >= 0.82:
                return True
        return False

    def _load_from_disk(self) -> list[MemoryFact]:
        if not self.memory_file.exists():
            return []
        try:
            raw = json.loads(self.memory_file.read_text(encoding="utf-8"))
            facts: list[MemoryFact] = []
            for item in raw.get("facts", []):
                fact_text = str(item.get("fact", "")).strip()
                if not fact_text:
                    continue
                facts.append(
                    MemoryFact(
                        id=str(item.get("id") or uuid.uuid4().hex[:8]),
                        category=str(item.get("category") or "genel").strip(),
                        fact=fact_text,
                        created_at=str(item.get("created_at") or self._now_iso()),
                    )
                )
            return facts
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return []

    def _save_to_disk(self) -> None:
        payload: dict[str, Any] = {
            "version": 1,
            "updated_at": self._now_iso(),
            "facts": [
                {
                    "id": item.id,
                    "category": item.category,
                    "fact": item.fact,
                    "created_at": item.created_at,
                }
                for item in self._facts
            ],
        }
        tmp_path = self.memory_file.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.memory_file)
        except OSError as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise LongTermMemoryError(
                f"Uzun süreli bellek kaydedilemedi: {exc}"
            ) from exc

    def list_facts(self) -> list[MemoryFact]:
        """Kayıtlı tüm kalıcı bilgileri döndürür."""
        with self._lock:
            return list(self._facts)

    def add_fact(
        self,
        fact: str,
        *,
        category: str = "genel",
        replaces_id: str | None = None,
    ) -> MemoryFact | None:
        """Tekrar kontrolü yaparak yeni bir kalıcı bilgi ekler veya günceller."""
        cleaned_fact = " ".join(fact.split())
        if not cleaned_fact:
            return None

        cleaned_category = (category or "genel").strip().lower()
        with self._lock:
            if replaces_id:
                self._facts = [f for f in self._facts if f.id != replaces_id]

            if self._is_duplicate_fact(cleaned_fact, self._facts):
                return None

            new_entry = MemoryFact(
                id=uuid.uuid4().hex[:8],
                category=cleaned_category,
                fact=cleaned_fact,
                created_at=self._now_iso(),
            )
            self._facts.append(new_entry)
            self._save_to_disk()
            return new_entry

    def clear(self) -> int:
        """Tüm kalıcı belleği temizler ve silinen kayıt sayısını döndürür."""
        with self._lock:
            count = len(self._facts)
            self._facts = []
            self._save_to_disk()
            return count

    def format_for_system_instruction(self) -> str:
        """Sistem talimatına enjekte edilecek kalıcı bellek metnini üretir."""
        with self._lock:
            if not self._facts:
                return ""
            lines = [
                "## Kullanıcı Hakkında Uzun Süreli Kalıcı Bellek",
                "Aşağıdaki bilgiler önceki oturumlardan öğrenilmiştir; yanıtlarını bu bağlama uygun üret:",
            ]
            for item in self._facts:
                lines.append(f"- [{item.category}] {item.fact}")
            return "\n".join(lines)

    def _build_extractor_chain(self) -> list[str]:
        chain: list[str] = []
        for model_name in (
            self.extractor_model,
            *self.fallback_models,
            DEFAULT_MODEL,
        ):
            cleaned = model_name.strip()
            if cleaned and cleaned not in chain:
                chain.append(cleaned)
        return chain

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

    def _call_extractor(self, user_message: str, existing: Sequence[MemoryFact]) -> dict[str, Any]:
        if self._client is None:
            return {"new_facts": []}

        existing_json = json.dumps(
            [
                {"id": f.id, "category": f.category, "fact": f.fact}
                for f in existing
            ],
            ensure_ascii=False,
        )
        prompt = (
            f"Mevcut Kalıcı Bellek:\n{existing_json}\n\n"
            f"Yeni Kullanıcı Mesajı:\n{user_message}"
        )
        config = types.GenerateContentConfig(
            system_instruction=_EXTRACTION_SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
        )

        for model_name in self._build_extractor_chain():
            for attempt in range(self.max_retries + 1):
                try:
                    response = self._client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=config,
                    )
                    raw_text = (getattr(response, "text", None) or "").strip()
                    if not raw_text:
                        return {"new_facts": []}
                    parsed = json.loads(raw_text)
                    return parsed if isinstance(parsed, dict) else {"new_facts": []}
                except genai_errors.APIError as exc:
                    if self._is_retryable(exc) and attempt < self.max_retries:
                        delay = self.retry_base_delay * (2**attempt)
                        if delay > 0:
                            time.sleep(delay)
                        continue
                    if self._is_retryable(exc):
                        break
                    return {"new_facts": []}
                except (json.JSONDecodeError, Exception):
                    return {"new_facts": []}

        return {"new_facts": []}

    def _call_local_extractor(
        self,
        user_message: str,
        existing: Sequence[MemoryFact],
        *,
        local_url: str,
        local_model: str,
    ) -> dict[str, Any]:
        existing_json = json.dumps(
            [
                {"id": f.id, "category": f.category, "fact": f.fact}
                for f in existing
            ],
            ensure_ascii=False,
        )
        prompt = (
            f"Mevcut Kalıcı Bellek:\n{existing_json}\n\n"
            f"Yeni Kullanıcı Mesajı:\n{user_message}"
        )
        try:
            client = OpenAI(base_url=local_url, api_key="ollama", timeout=20.0)
            completion = client.chat.completions.create(
                model=local_model,
                messages=[
                    {"role": "system", "content": _EXTRACTION_SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            raw_text = (completion.choices[0].message.content or "").strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`")
                if raw_text.lower().startswith("json"):
                    raw_text = raw_text[4:].strip()
            if not raw_text:
                return {"new_facts": []}
            parsed = json.loads(raw_text)
            return parsed if isinstance(parsed, dict) else {"new_facts": []}
        except Exception:
            return {"new_facts": []}

    def extract_and_merge(
        self,
        user_message: str,
        *,
        use_local: bool = False,
        local_url: str = "",
        local_model: str = "",
    ) -> list[MemoryFact]:
        """Kullanıcı mesajından yeni kalıcı gerçekleri çıkarıp mevcut bellekle birleştirir."""
        cleaned = user_message.strip()
        if not cleaned:
            return []
        if not use_local and self._client is None:
            return []

        existing_snapshot = self.list_facts()
        if use_local and local_url and local_model:
            extracted = self._call_local_extractor(
                cleaned,
                existing_snapshot,
                local_url=local_url,
                local_model=local_model,
            )
        else:
            extracted = self._call_extractor(cleaned, existing_snapshot)
        items = extracted.get("new_facts", [])
        if not isinstance(items, list):
            return []

        added: list[MemoryFact] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            fact_text = str(entry.get("fact", "")).strip()
            category = str(entry.get("category", "genel")).strip() or "genel"
            replaces_id = entry.get("replaces_id")
            replaces_str = str(replaces_id).strip() if replaces_id else None
            saved = self.add_fact(
                fact_text,
                category=category,
                replaces_id=replaces_str,
            )
            if saved is not None:
                added.append(saved)
        return added

    def extract_and_merge_background(
        self,
        user_message: str,
        *,
        use_local: bool = False,
        local_url: str = "",
        local_model: str = "",
    ) -> threading.Thread | None:
        """Çıkarım ve birleştirme işlemini arka plan iş parçacığında başlatır."""
        cleaned = user_message.strip()
        if not cleaned:
            return None
        if not use_local and self._client is None:
            return None

        def _worker() -> None:
            try:
                self.extract_and_merge(
                    cleaned,
                    use_local=use_local,
                    local_url=local_url,
                    local_model=local_model,
                )
            except Exception:
                pass
            finally:
                current = threading.current_thread()
                with self._threads_lock:
                    self._pending_threads.discard(current)

        thread = threading.Thread(
            target=_worker,
            name="long-term-memory-extractor",
            daemon=True,
        )
        with self._threads_lock:
            self._pending_threads.add(thread)
        thread.start()
        return thread

    def wait_for_pending(self, timeout: float = 3.0) -> None:
        """Devam eden arka plan bellek çıkarımlarının tamamlanmasını bekler."""
        with self._threads_lock:
            threads = list(self._pending_threads)
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)
