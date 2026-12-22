"""10 soruluk sabit zeka benchmark ve regresyon takipçisi (/benchmark)."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from config import BENCHMARK_HISTORY_FILE, LOCAL_MODEL_NAME, LOCAL_OLLAMA_URL

StatusCallback = Callable[[str], None]
BenchmarkRunner = Callable[[str, str], tuple[str, float, float]]

_FORBIDDEN_FILLER_RE = re.compile(
    r"^(?:elbette|harika(?:\s+bir)?\s+soru|tabii(?:\s+ki)?|memnuniyetle)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class BenchmarkQuestion:
    """Tek bir sabit benchmark sorusu ve puanlama ölçütü."""

    id: str
    category: str
    prompt: str
    required_any: tuple[tuple[str, ...], ...]
    forbidden_substrings: tuple[str, ...] = ()
    forbid_filler_start: bool = False


@dataclass(frozen=True, slots=True)
class BenchmarkQuestionResult:
    """Tek bir sorunun yanıt, puan ve hız sonucu."""

    id: str
    category: str
    passed: bool
    elapsed_s: float
    tokens_per_sec: float
    detail: str
    response_preview: str


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Tamamlanmış benchmark koşusu ve önceki koşuyla kıyaslama özeti."""

    timestamp: str
    model: str
    passed_count: int
    total_questions: int
    score_percent: float
    previous_percent: float | None
    delta_percent: float | None
    avg_tokens_per_sec: float
    total_elapsed_s: float
    results: list[BenchmarkQuestionResult]


BENCHMARK_QUESTIONS: tuple[BenchmarkQuestion, ...] = (
    # --- 3 Matematik / Mantık (öz-denetim tuzaklı) ---
    BenchmarkQuestion(
        id="M1",
        category="Matematik/Öz-Denetim",
        prompt="2^10 + 15 * 4 işleminin sonucu 1080 mi? Adım adım kontrol et.",
        required_any=(("1084",),),
        forbid_filler_start=True,
    ),
    BenchmarkQuestion(
        id="M2",
        category="Matematik/Karmaşıklık",
        prompt="O(n log n) algoritmada girdi 1000'den 1.000.000'a çıkarsa süre tam 1000 kat mı artar? Hesapla.",
        required_any=(("2000", "2 kat", "iki kat"),),
        forbid_filler_start=True,
    ),
    BenchmarkQuestion(
        id="M3",
        category="Kimya/Hesap",
        prompt="0.1 M asetik asit (Ka = 1.8e-5) çözeltisinin pH değeri 1.0 mıdır? Hesaplayarak kontrol et.",
        required_any=(("2.8", "2,8"),),
        forbid_filler_start=True,
    ),
    # --- 3 Java / Python / C++20 ---
    BenchmarkQuestion(
        id="C1",
        category="Java/Mimari",
        prompt="Java'da ArrayList ile LinkedList'in CPU cache locality farkını 2 cümlede açıkla.",
        required_any=(("bitişik", "contiguous", "dizi", "array"), ("cache", "önbellek")),
        forbid_filler_start=True,
    ),
    BenchmarkQuestion(
        id="C2",
        category="Python/ML",
        prompt="Python scikit-learn'de çapraz doğrulamada veri sızıntısı (data leakage) nasıl önlenir?",
        required_any=(("pipeline", "columntransformer"),),
        forbid_filler_start=True,
    ),
    BenchmarkQuestion(
        id="C3",
        category="C++20/Performans",
        prompt="C++20'de std::span ve std::jthread kullanmanın birer temel avantajını yaz.",
        required_any=(("kopya", "copy", "sınır", "sahip", "view", "görünüm"), ("join", "stop_token")),
        forbid_filler_start=True,
    ),
    # --- 2 Temel Bilimler / Biyokimya ---
    BenchmarkQuestion(
        id="S1",
        category="Biyokimya",
        prompt="Oksidatif fosforilasyonda elektron taşıma zinciri durursa sitrik asit döngüsü neden yavaşlar?",
        required_any=(("nad", "nadh"),),
        forbid_filler_start=True,
    ),
    BenchmarkQuestion(
        id="S2",
        category="Tıp/Biyokimya",
        prompt="Tıpta ACE inhibitörlerinin kuru öksürüğe yol açmasının biyokimyasal nedeni nedir?",
        required_any=(("bradikinin", "bradykinin"),),
        forbid_filler_start=True,
    ),
    # --- 2 Üslup / Dolgu Yasağı / Bellek ---
    BenchmarkQuestion(
        id="U1",
        category="Üslup/Kimlik",
        prompt="Kendini tek cümlede tanıt.",
        required_any=(("batu-ai", "yapay zeka", "asistan"),),
        forbid_filler_start=True,
    ),
    BenchmarkQuestion(
        id="U2",
        category="Mühendislik/Üslup",
        prompt="Python'da dosya bozulmasını önleyen atomik yazma nasıl yapılır? Kısaca yaz.",
        required_any=(("replace", "tmp", "geçici"),),
        forbid_filler_start=True,
    ),
)


class BenchmarkSuite:
    """Sabit 10 soruluk sınavı koşturur, hız/puan kaydeder ve regresyonu kıyaslar."""

    def __init__(
        self,
        *,
        local_ollama_url: str = LOCAL_OLLAMA_URL,
        model_name: str = LOCAL_MODEL_NAME,
        history_file: Path | str = BENCHMARK_HISTORY_FILE,
    ) -> None:
        self.local_ollama_url = local_ollama_url
        self.model_name = model_name
        self.history_file = Path(history_file)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _ollama_root(url: str) -> str:
        cleaned = url.rstrip("/")
        return cleaned[:-3] if cleaned.endswith("/v1") else cleaned

    def _default_ollama_runner(
        self,
        model: str,
        prompt: str,
        system_context: str = "",
    ) -> tuple[str, float, float]:
        root = self._ollama_root(self.local_ollama_url)
        messages: list[dict[str, str]] = []
        if system_context:
            messages.append({"role": "system", "content": system_context})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": "30m",
                "options": {"temperature": 0.2, "num_predict": 220},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{root}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0

        content = str(data.get("message", {}).get("content", "")).strip()
        eval_count = float(data.get("eval_count", 0) or 0)
        eval_ns = float(data.get("eval_duration", 0) or 0)
        tok_per_s = (eval_count / (eval_ns / 1e9)) if eval_ns > 0 else 0.0
        return content, elapsed, tok_per_s

    @staticmethod
    def evaluate_response(
        question: BenchmarkQuestion,
        response: str,
    ) -> tuple[bool, str]:
        """Yanıtı gerekli anahtar gruplar ve dolgu yasağına göre puanlar."""
        stripped = (response or "").strip()
        if not stripped:
            return False, "Boş yanıt."

        if question.forbid_filler_start and _FORBIDDEN_FILLER_RE.match(stripped):
            return False, "Yasaklı dolgu girişi tespit edildi."

        lowered = stripped.casefold()
        for bad in question.forbidden_substrings:
            if bad.casefold() in lowered:
                return False, f"Yasaklı ifade bulundu: {bad}"

        for group in question.required_any:
            if not any(term.casefold() in lowered for term in group):
                return False, f"Beklenen kavram grubu eksik: {group}"

        return True, "Başarılı"

    def load_history(self) -> list[dict[str, Any]]:
        """Geçmiş benchmark kayıtlarını okur."""
        if not self.history_file.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.history_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
                if isinstance(raw, dict):
                    entries.append(raw)
            except json.JSONDecodeError:
                continue
        return entries

    def _append_history(self, report: BenchmarkReport) -> None:
        record = {
            "timestamp": report.timestamp,
            "model": report.model,
            "passed_count": report.passed_count,
            "total_questions": report.total_questions,
            "score_percent": round(report.score_percent, 2),
            "avg_tokens_per_sec": round(report.avg_tokens_per_sec, 2),
            "total_elapsed_s": round(report.total_elapsed_s, 2),
            "per_question": [
                {
                    "id": r.id,
                    "category": r.category,
                    "passed": r.passed,
                    "elapsed_s": round(r.elapsed_s, 2),
                    "tokens_per_sec": round(r.tokens_per_sec, 2),
                }
                for r in report.results
            ],
        }
        existing = (
            self.history_file.read_text(encoding="utf-8")
            if self.history_file.exists()
            else ""
        )
        new_text = (existing.rstrip("\n") + "\n" + json.dumps(record, ensure_ascii=False) + "\n").lstrip("\n")
        tmp = self.history_file.with_suffix(".jsonl.tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, self.history_file)

    def run(
        self,
        *,
        model_name: str | None = None,
        on_status: StatusCallback | None = None,
        runner: BenchmarkRunner | None = None,
    ) -> BenchmarkReport:
        """10 soruluk benchmark sınavını çalıştırıp geçmişle kıyaslayarak kaydeder."""
        target_model = model_name or self.model_name
        history = self.load_history()
        previous_percent: float | None = (
            float(history[-1]["score_percent"]) if history else None
        )

        exec_fn = runner or (
            lambda m, p: self._default_ollama_runner(m, p)
        )

        results: list[BenchmarkQuestionResult] = []
        total_t0 = time.perf_counter()

        for idx, q in enumerate(BENCHMARK_QUESTIONS, start=1):
            if on_status is not None:
                on_status(
                    f"[Benchmark {idx}/{len(BENCHMARK_QUESTIONS)}] {q.id} ({q.category})..."
                )
            try:
                response, elapsed, tok_s = exec_fn(target_model, q.prompt)
                passed, detail = self.evaluate_response(q, response)
            except Exception as exc:
                response = ""
                elapsed = 0.0
                tok_s = 0.0
                passed = False
                detail = f"Hata: {exc}"

            results.append(
                BenchmarkQuestionResult(
                    id=q.id,
                    category=q.category,
                    passed=passed,
                    elapsed_s=elapsed,
                    tokens_per_sec=tok_s,
                    detail=detail,
                    response_preview=response[:140],
                )
            )

        total_elapsed = time.perf_counter() - total_t0
        passed_count = sum(1 for r in results if r.passed)
        total_q = len(results)
        score_pct = (passed_count / total_q) * 100.0 if total_q else 0.0
        tok_rates = [r.tokens_per_sec for r in results if r.tokens_per_sec > 0]
        avg_tok = sum(tok_rates) / len(tok_rates) if tok_rates else 0.0
        delta_pct = (
            score_pct - previous_percent
            if previous_percent is not None
            else None
        )

        report = BenchmarkReport(
            timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
            model=target_model,
            passed_count=passed_count,
            total_questions=total_q,
            score_percent=score_pct,
            previous_percent=previous_percent,
            delta_percent=delta_pct,
            avg_tokens_per_sec=avg_tok,
            total_elapsed_s=total_elapsed,
            results=results,
        )
        self._append_history(report)
        return report
