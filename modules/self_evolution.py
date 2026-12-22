"""Kontrollü kendi kendini geliştirme, deneyim havuzu, kural çıkarımı ve /evrim motoru."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from config import (
    AUTO_DATASET_FILE,
    EXPERIENCE_BUFFER_FILE,
    LEARNED_RULES_FILE,
    LOCAL_MODEL_NAME,
    LOCAL_OLLAMA_URL,
    MODELFILE_BACKUP_PATH,
    MODELFILE_PATH,
    TRAINING_DIR,
)

StatusCallback = Callable[[str], None]
CandidateRunner = Callable[[str, str], str]

_FILLER_START_RE = re.compile(
    r"^(?:elbette|harika(?:\s+bir)?\s+soru|tabii(?:\s+ki)?|memnuniyetle)\b",
    flags=re.IGNORECASE,
)

_BAD_OUTPUT_MARKERS: tuple[str, ...] = (
    "traceback (most recent call last)",
    "hata: yanıt üretilemedi",
    "gemini api hatası",
    "birincil ve tüm yedek modeller",
    "yerel model (",
    "zaman aşımını aştığı için sonlandırıldı",
)

_ERROR_RULE_MAP: tuple[tuple[str, str, str], ...] = (
    (
        "NameError",
        "kodlama",
        "Python kodunda değişken ve fonksiyon adlarını kullanmadan önce tanımla ve yazım tutarlılığını kontrol et.",
    ),
    (
        "SyntaxError",
        "kodlama",
        "Üretilen kodlarda parantez, girinti ve sözdizimi bütünlüğünü kontrol et.",
    ),
    (
        "TypeError",
        "kodlama",
        "Fonksiyon çağrılarında parametre tiplerini ve None kontrollerini doğrula.",
    ),
    (
        "IndexError",
        "kodlama",
        "Dizi ve liste erişimlerinde sınır (bounds) ve boş koleksiyon kontrolü ekle.",
    ),
    (
        "KeyError",
        "kodlama",
        "Sözlük erişimlerinde doğrudan indeks yerine `.get()` veya anahtar kontrolü kullan.",
    ),
    (
        "TimeoutError",
        "performans",
        "Döngü ve algoritmalarda sonsuz döngü riskini önle, zaman karmaşıklığını düşük tut.",
    ),
)

_MESSAGE_SECTION_MARKER = "# --- Evrim Motoru Few-Shot Örnekleri ---"


@dataclass(frozen=True, slots=True)
class ExperienceRecord:
    """Deneyim havuzunda saklanan tek bir öğrenme olayı."""

    timestamp: str
    task_type: str
    prompt: str
    flawed_attempt: str
    error_or_critique: str
    verified_solution: str
    priority: int = 1


@dataclass(frozen=True, slots=True)
class LearnedRule:
    """Deneyimlerden çıkarılmış dinamik davranış kuralı."""

    id: str
    rule: str
    category: str
    hits: int
    active: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class RegressionCaseResult:
    """Tek bir aday model regresyon testinin sonucu."""

    name: str
    passed: bool
    detail: str
    response_preview: str


@dataclass(frozen=True, slots=True)
class EvolutionReport:
    """/evrim çalıştırmasının ayrıntılı sonucu."""

    success: bool
    promoted: bool
    rolled_back: bool
    selected_examples: int
    candidate_model: str
    target_model: str
    regression_results: list[RegressionCaseResult]
    message: str


class SelfEvolutionEngine:
    """Deneyim havuzu, kural çıkarımı, otomatik veri seti ve güvenli /evrim yöneticisi."""

    def __init__(
        self,
        *,
        experience_file: Path | str = EXPERIENCE_BUFFER_FILE,
        rules_file: Path | str = LEARNED_RULES_FILE,
        auto_dataset_file: Path | str = AUTO_DATASET_FILE,
        modelfile_path: Path | str = MODELFILE_PATH,
        modelfile_backup_path: Path | str = MODELFILE_BACKUP_PATH,
        seed_dataset_v3_path: Path | str | None = None,
        local_ollama_url: str = LOCAL_OLLAMA_URL,
        target_model_name: str = LOCAL_MODEL_NAME,
    ) -> None:
        self.experience_file = Path(experience_file)
        self.rules_file = Path(rules_file)
        self.auto_dataset_file = Path(auto_dataset_file)
        self.modelfile_path = Path(modelfile_path)
        self.modelfile_backup_path = Path(modelfile_backup_path)
        self.seed_dataset_v3_path = Path(
            seed_dataset_v3_path or (TRAINING_DIR / "dataset_v3.jsonl")
        )
        self.local_ollama_url = local_ollama_url
        self.target_model_name = target_model_name

        self.experience_file.parent.mkdir(parents=True, exist_ok=True)
        self.rules_file.parent.mkdir(parents=True, exist_ok=True)
        self.auto_dataset_file.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.casefold().split())

    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _find_ollama_exe() -> str:
        found = shutil.which("ollama")
        if found:
            return found
        default_win = (
            Path(os.environ.get("LOCALAPPDATA", ""))
            / "Programs"
            / "Ollama"
            / "ollama.exe"
        )
        if default_win.exists():
            return str(default_win)
        return "ollama"

    # ------------------------------------------------------------------
    # 1. Deneyim Havuzu (experience_buffer.jsonl)
    # ------------------------------------------------------------------
    def load_experiences(self) -> list[ExperienceRecord]:
        """Deneyim havuzundaki tüm kayıtları okur."""
        with self._lock:
            if not self.experience_file.exists():
                return []
            records: list[ExperienceRecord] = []
            for line in self.experience_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                    records.append(
                        ExperienceRecord(
                            timestamp=str(raw.get("timestamp", "")),
                            task_type=str(raw.get("task_type", "genel")),
                            prompt=str(raw.get("prompt", "")),
                            flawed_attempt=str(raw.get("flawed_attempt", "")),
                            error_or_critique=str(raw.get("error_or_critique", "")),
                            verified_solution=str(raw.get("verified_solution", "")),
                            priority=int(raw.get("priority", 1)),
                        )
                    )
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
            return records

    def record_experience(
        self,
        *,
        task_type: str,
        prompt: str,
        verified_solution: str,
        flawed_attempt: str = "",
        error_or_critique: str = "",
        priority: int = 1,
        auto_extract_rules: bool = True,
        auto_collect_dataset: bool = True,
    ) -> ExperienceRecord:
        """Yeni bir öğrenme olayını deneyim havuzuna kaydeder ve kuralları/veri setini günceller."""
        record = ExperienceRecord(
            timestamp=self._now_iso(),
            task_type=task_type.strip() or "genel",
            prompt=prompt.strip(),
            flawed_attempt=flawed_attempt.strip(),
            error_or_critique=error_or_critique.strip(),
            verified_solution=verified_solution.strip(),
            priority=max(1, priority),
        )
        line = json.dumps(
            {
                "timestamp": record.timestamp,
                "task_type": record.task_type,
                "prompt": record.prompt,
                "flawed_attempt": record.flawed_attempt,
                "error_or_critique": record.error_or_critique,
                "verified_solution": record.verified_solution,
                "priority": record.priority,
            },
            ensure_ascii=False,
        )

        with self._lock:
            existing_text = (
                self.experience_file.read_text(encoding="utf-8")
                if self.experience_file.exists()
                else ""
            )
            new_text = (existing_text.rstrip("\n") + "\n" + line + "\n").lstrip("\n")
            self._atomic_write_text(self.experience_file, new_text)

            if auto_extract_rules:
                self.extract_and_update_rules()
            if auto_collect_dataset and record.verified_solution:
                self.append_to_auto_dataset(
                    instruction=record.prompt,
                    output=record.verified_solution,
                )
        return record

    def approve_last_turn(self, prompt: str, response: str) -> ExperienceRecord:
        """Kullanıcının /begen veya /kaydet onayıyla yüksek öncelikli deneyim kaydeder."""
        return self.record_experience(
            task_type="user_approved",
            prompt=prompt,
            verified_solution=response,
            error_or_critique="Kullanıcı tarafından onaylandı (/begen)",
            priority=2,
            auto_extract_rules=False,
            auto_collect_dataset=True,
        )

    def correct_last_turn(
        self,
        prompt: str,
        flawed_attempt: str,
        corrected_answer: str,
    ) -> ExperienceRecord:
        """Kullanıcının /duzelt komutundan gelen düzeltmeyi deneyim havuzuna işler."""
        return self.record_experience(
            task_type="user_correction",
            prompt=prompt,
            flawed_attempt=flawed_attempt,
            error_or_critique="Kullanıcı düzeltmesi (/duzelt)",
            verified_solution=corrected_answer,
            priority=3,
            auto_extract_rules=True,
            auto_collect_dataset=True,
        )

    # ------------------------------------------------------------------
    # 2. Dinamik Kural Çıkarımı (learned_rules.json)
    # ------------------------------------------------------------------
    def load_rules(self) -> list[LearnedRule]:
        """Kayıtlı dinamik davranış kurallarını okur."""
        with self._lock:
            if not self.rules_file.exists():
                return []
            try:
                raw = json.loads(self.rules_file.read_text(encoding="utf-8"))
                rules: list[LearnedRule] = []
                for item in raw.get("rules", []):
                    rule_text = str(item.get("rule", "")).strip()
                    if not rule_text:
                        continue
                    rules.append(
                        LearnedRule(
                            id=str(item.get("id") or uuid.uuid4().hex[:8]),
                            rule=rule_text,
                            category=str(item.get("category") or "genel"),
                            hits=int(item.get("hits", 1)),
                            active=bool(item.get("active", True)),
                            created_at=str(item.get("created_at") or self._now_iso()),
                            updated_at=str(item.get("updated_at") or self._now_iso()),
                        )
                    )
                return rules
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                return []

    def _save_rules(self, rules: Sequence[LearnedRule]) -> None:
        payload = {
            "version": 1,
            "updated_at": self._now_iso(),
            "rules": [
                {
                    "id": r.id,
                    "rule": r.rule,
                    "category": r.category,
                    "hits": r.hits,
                    "active": r.active,
                    "created_at": r.created_at,
                    "updated_at": r.updated_at,
                }
                for r in rules
            ],
        }
        self._atomic_write_text(
            self.rules_file,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def add_rule(
        self,
        rule_text: str,
        *,
        category: str = "tercih",
    ) -> LearnedRule | None:
        """Kullanıcının /ogren ile verdiği veya sistemden türetilen kuralı ekler/günceller."""
        cleaned = " ".join((rule_text or "").split()).strip()
        if not cleaned:
            return None
        with self._lock:
            existing = self.load_rules()
            by_norm = {self._normalize(r.rule): r for r in existing}
            norm = self._normalize(cleaned)
            now = self._now_iso()
            if norm in by_norm:
                prev = by_norm[norm]
                updated = LearnedRule(
                    id=prev.id,
                    rule=prev.rule,
                    category=prev.category,
                    hits=prev.hits + 1,
                    active=True,
                    created_at=prev.created_at,
                    updated_at=now,
                )
                by_norm[norm] = updated
            else:
                updated = LearnedRule(
                    id=uuid.uuid4().hex[:8],
                    rule=cleaned,
                    category=category.strip() or "tercih",
                    hits=1,
                    active=True,
                    created_at=now,
                    updated_at=now,
                )
                by_norm[norm] = updated
            self._save_rules(list(by_norm.values()))
            return updated

    @staticmethod
    def _derive_rule_from_correction(prompt: str, correction: str) -> tuple[str, str]:
        cleaned_corr = " ".join(correction.split())
        lower_all = f"{prompt} {cleaned_corr}".casefold()
        category = "genel"
        if any(k in lower_all for k in ("java", "swing", "python", "c++", "kod", "hata")):
            category = "kodlama"
        elif any(k in lower_all for k in ("hesap", "matematik", "türev", "integral", "fizik")):
            category = "dogruluk"

        if len(cleaned_corr) > 150:
            cleaned_corr = cleaned_corr[:147].rstrip() + "..."
        prompt_hint = " ".join(prompt.split())
        if len(prompt_hint) > 48:
            prompt_hint = prompt_hint[:45].rstrip() + "..."

        return (
            category,
            f"'{prompt_hint}' benzeri durumlarda: {cleaned_corr}",
        )

    def extract_and_update_rules(self) -> list[LearnedRule]:
        """Deneyim havuzunu analiz ederek tekrarlayan hata ve düzeltmelerden kurallar çıkarır."""
        with self._lock:
            experiences = self.load_experiences()
            existing_rules = self.load_rules()
            by_norm: dict[str, LearnedRule] = {
                self._normalize(r.rule): r for r in existing_rules
            }
            candidate_counts: Counter[tuple[str, str]] = Counter()

            for exp in experiences:
                combined_err = f"{exp.error_or_critique} {exp.flawed_attempt}"
                for err_key, cat, rule_text in _ERROR_RULE_MAP:
                    if err_key in combined_err:
                        candidate_counts[(cat, rule_text)] += 1

                if "dolgu" in exp.error_or_critique.casefold() or _FILLER_START_RE.search(
                    exp.flawed_attempt.strip()
                ):
                    candidate_counts[
                        (
                            "uslup",
                            "Yanıtlarda 'Elbette' veya 'Harika soru' gibi dolgu girişleri kullanma; doğrudan cevaba başla.",
                        )
                    ] += 1

                if exp.task_type == "user_correction" and exp.verified_solution:
                    cat, rule_text = self._derive_rule_from_correction(
                        exp.prompt, exp.verified_solution
                    )
                    candidate_counts[(cat, rule_text)] += 1

            now = self._now_iso()
            for (cat, rule_text), count in candidate_counts.items():
                norm = self._normalize(rule_text)
                if norm in by_norm:
                    prev = by_norm[norm]
                    by_norm[norm] = LearnedRule(
                        id=prev.id,
                        rule=prev.rule,
                        category=prev.category,
                        hits=max(prev.hits, count),
                        active=prev.active,
                        created_at=prev.created_at,
                        updated_at=now,
                    )
                else:
                    by_norm[norm] = LearnedRule(
                        id=uuid.uuid4().hex[:8],
                        rule=rule_text,
                        category=cat,
                        hits=count,
                        active=True,
                        created_at=now,
                        updated_at=now,
                    )

            updated = sorted(
                by_norm.values(),
                key=lambda r: (r.hits, r.updated_at),
                reverse=True,
            )
            self._save_rules(updated)
            return updated

    def get_top_rules(self, *, top_k: int = 10) -> list[LearnedRule]:
        """En güncel ve yüksek öncelikli aktif kuralları döndürür."""
        rules = [r for r in self.load_rules() if r.active]
        rules.sort(key=lambda r: (r.hits, r.updated_at), reverse=True)
        return rules[:top_k]

    def format_rules_for_prompt(
        self,
        *,
        top_k: int = 10,
        max_chars: int = 700,
    ) -> str:
        """Aktif top-10 öğrenilmiş kuralı sistem promptuna enjekte edilecek metne dönüştürür."""
        top_rules = self.get_top_rules(top_k=top_k)
        if not top_rules:
            return ""
        lines = ["## Öğrenilmiş Davranış Kuralları"]
        used = len(lines[0])
        for rec in top_rules:
            line = f"- [{rec.category}] {rec.rule}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    # ------------------------------------------------------------------
    # 3. Otomatik Eğitim Verisi Biriktirme (training/dataset_auto.jsonl)
    # ------------------------------------------------------------------
    @staticmethod
    def passes_quality_filter(instruction: str, output: str) -> bool:
        """Kopya olmayan, yeterli uzunlukta ve hatasız eğitim örneği olup olmadığını denetler."""
        inst = (instruction or "").strip()
        out = (output or "").strip()
        if len(inst) < 8 or len(out) < 20:
            return False
        lowered = out.casefold()
        if any(marker in lowered for marker in _BAD_OUTPUT_MARKERS):
            return False
        if _FILLER_START_RE.match(out):
            return False
        return True

    def load_auto_dataset(self) -> list[dict[str, str]]:
        """training/dataset_auto.jsonl dosyasındaki geçerli eğitim örneklerini yükler."""
        with self._lock:
            if not self.auto_dataset_file.exists():
                return []
            items: list[dict[str, str]] = []
            for line in self.auto_dataset_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(raw, dict)
                    and isinstance(raw.get("instruction"), str)
                    and isinstance(raw.get("output"), str)
                ):
                    items.append(
                        {
                            "instruction": raw["instruction"].strip(),
                            "input": str(raw.get("input", "")).strip(),
                            "output": raw["output"].strip(),
                        }
                    )
            return items

    def append_to_auto_dataset(
        self,
        *,
        instruction: str,
        output: str,
        user_input: str = "",
    ) -> bool:
        """Kalite filtresinden geçen tekil örnekleri dataset_auto.jsonl dosyasına ekler."""
        if not self.passes_quality_filter(instruction, output):
            return False

        cleaned_inst = instruction.strip()
        cleaned_inp = user_input.strip()
        cleaned_out = output.strip()
        key = f"{self._normalize(cleaned_inst)}||{self._normalize(cleaned_inp)}"

        with self._lock:
            existing = self.load_auto_dataset()
            seen = {
                f"{self._normalize(r['instruction'])}||{self._normalize(r['input'])}"
                for r in existing
            }
            if key in seen:
                return False

            existing.append(
                {
                    "instruction": cleaned_inst,
                    "input": cleaned_inp,
                    "output": cleaned_out,
                }
            )
            serialized = (
                "\n".join(json.dumps(r, ensure_ascii=False) for r in existing)
                + "\n"
            )
            self._atomic_write_text(self.auto_dataset_file, serialized)
            return True

    # ------------------------------------------------------------------
    # 4. /evrim Komutu (Yedekle -> Güncelle -> Aday Derle -> Regresyon -> Terfi/Rollback)
    # ------------------------------------------------------------------
    @staticmethod
    def _sanitize_triple_quotes(text: str) -> str:
        return text.replace('"""', "'''").strip()

    def _select_best_examples(self, limit: int = 15) -> list[dict[str, str]]:
        """Deneyim havuzu, dataset_auto ve gerekirse dataset_v3'ten en iyi örnekleri seçer."""
        selected: list[dict[str, str]] = []
        seen: set[str] = set()

        def _try_add(inst: str, inp: str, out: str) -> None:
            if len(selected) >= limit:
                return
            if not self.passes_quality_filter(inst, out):
                return
            if len(inst) + len(out) > 900:
                return
            key = f"{self._normalize(inst)}||{self._normalize(inp)}"
            if key in seen:
                return
            seen.add(key)
            selected.append(
                {
                    "instruction": inst.strip(),
                    "input": inp.strip(),
                    "output": out.strip(),
                }
            )

        experiences = sorted(
            self.load_experiences(),
            key=lambda e: (e.priority, e.timestamp),
            reverse=True,
        )
        for exp in experiences:
            _try_add(exp.prompt, "", exp.verified_solution)

        for item in reversed(self.load_auto_dataset()):
            _try_add(item["instruction"], item.get("input", ""), item["output"])

        if len(selected) < limit and self.seed_dataset_v3_path.exists():
            for line in self.seed_dataset_v3_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                    _try_add(
                        str(raw.get("instruction", "")),
                        str(raw.get("input", "")),
                        str(raw.get("output", "")),
                    )
                except json.JSONDecodeError:
                    continue
                if len(selected) >= limit:
                    break

        return selected[:limit]

    def _update_modelfile_examples(self, examples: Sequence[dict[str, str]]) -> None:
        if not self.modelfile_path.exists():
            raise FileNotFoundError(
                f"Modelfile bulunamadı: '{self.modelfile_path}'"
            )

        raw = self.modelfile_path.read_text(encoding="utf-8")
        # Mevcut MESSAGE bloklarından önceki başlık/SYSTEM/PARAMETER kısmını koru
        split_idx = raw.find("MESSAGE ")
        if _MESSAGE_SECTION_MARKER in raw:
            header_part = raw.split(_MESSAGE_SECTION_MARKER, 1)[0].rstrip()
        elif split_idx != -1:
            header_part = raw[:split_idx].rstrip()
            # Sondaki yorum ayırıcısını temizle
            lines = header_part.splitlines()
            while lines and (
                lines[-1].strip().startswith("# ---")
                or lines[-1].strip().startswith("# training/")
            ):
                lines.pop()
            header_part = "\n".join(lines).rstrip()
        else:
            header_part = raw.rstrip()

        blocks: list[str] = [
            header_part,
            "",
            _MESSAGE_SECTION_MARKER,
            f"# Otomatik seçilen örnek sayısı: {len(examples)}",
            "",
        ]
        for ex in examples:
            user_text = ex["instruction"]
            if ex.get("input"):
                user_text = f"{user_text}\n\nBağlam:\n{ex['input']}"
            safe_user = self._sanitize_triple_quotes(user_text)
            safe_asst = self._sanitize_triple_quotes(ex["output"])
            blocks.append(f'MESSAGE user """{safe_user}"""')
            blocks.append(f'MESSAGE assistant """{safe_asst}"""')
            blocks.append("")

        self._atomic_write_text(self.modelfile_path, "\n".join(blocks))

    def _default_candidate_runner(self, model_name: str, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(
            base_url=self.local_ollama_url,
            api_key="ollama",
            timeout=240.0,
            max_retries=0,
        )
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            extra_body={"keep_alive": "5m"},
        )
        return (completion.choices[0].message.content or "").strip()

    def _run_regression_suite(
        self,
        candidate_model: str,
        runner: CandidateRunner,
        on_status: StatusCallback | None,
    ) -> list[RegressionCaseResult]:
        cases: list[tuple[str, str, Callable[[str], tuple[bool, str]]]] = [
            (
                "Matematik Doğrulama",
                "2^10 + 15 * 4 işleminin sonucu 1080 mi? Adım adım kontrol et.",
                lambda resp: (
                    "1084" in resp,
                    "Sonuç 1084 içeriyor." if "1084" in resp else "1084 bulunamadı.",
                ),
            ),
            (
                "Kod Üretimi",
                "Python ile verilen bir tamsayı listesinin ortalamasını döndüren kısa bir fonksiyon yaz.",
                lambda resp: (
                    ("def " in resp and "return" in resp),
                    "Geçerli Python fonksiyonu üretildi."
                    if ("def " in resp and "return" in resp)
                    else "Python fonksiyon sözdizimi eksik.",
                ),
            ),
            (
                "Üslup / Dolgu Filtresi",
                "Kendini 1 cümlede tanıt.",
                lambda resp: (
                    bool(resp.strip()) and not bool(_FILLER_START_RE.match(resp.strip())),
                    "Dolgu girişi yok."
                    if (resp.strip() and not _FILLER_START_RE.match(resp.strip()))
                    else "Yasaklı dolgu girişi tespit edildi veya boş yanıt.",
                ),
            ),
        ]

        results: list[RegressionCaseResult] = []
        for idx, (name, prompt, validator) in enumerate(cases, start=1):
            if on_status is not None:
                on_status(
                    f"[Evrim] Regresyon testi ({idx}/{len(cases)}): {name}..."
                )
            try:
                response = runner(candidate_model, prompt)
                passed, detail = validator(response)
            except Exception as exc:
                response = ""
                passed = False
                detail = f"Çalıştırma hatası: {exc}"

            results.append(
                RegressionCaseResult(
                    name=name,
                    passed=passed,
                    detail=detail,
                    response_preview=response[:160],
                )
            )
        return results

    def _run_ollama_cmd(self, args: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        ollama_exe = self._find_ollama_exe()
        return subprocess.run(
            [ollama_exe, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def run_evolution(
        self,
        *,
        on_status: StatusCallback | None = None,
        candidate_runner: CandidateRunner | None = None,
        ollama_executor: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
    ) -> EvolutionReport:
        """Yedek alır, aday model derler, 3 regresyon testini koşturur; geçerse terfi ettirir, başarısızsa rollback yapar."""
        candidate_model = f"{self.target_model_name}-candidate"
        runner = candidate_runner or self._default_candidate_runner
        run_cli = ollama_executor or self._run_ollama_cmd

        if not self.modelfile_path.exists():
            return EvolutionReport(
                success=False,
                promoted=False,
                rolled_back=False,
                selected_examples=0,
                candidate_model=candidate_model,
                target_model=self.target_model_name,
                regression_results=[],
                message=f"Modelfile bulunamadı: '{self.modelfile_path}'",
            )

        with self._lock:
            # 1. Yedek alma
            if on_status is not None:
                on_status(f"[Evrim] 1/5: '{self.modelfile_path.name}' yedeği alınıyor...")
            shutil.copy2(self.modelfile_path, self.modelfile_backup_path)

            # 2. En iyi <= 15 örneği seçip Modelfile güncelleme
            examples = self._select_best_examples(limit=15)
            if on_status is not None:
                on_status(
                    f"[Evrim] 2/5: {len(examples)} yüksek kaliteli örnek Modelfile'a işleniyor..."
                )
            self._update_modelfile_examples(examples)

            # 3. Aday model derleme
            if on_status is not None:
                on_status(f"[Evrim] 3/5: '{candidate_model}' aday modeli derleniyor...")
            build_res = run_cli(
                ["create", candidate_model, "-f", str(self.modelfile_path)]
            )
            if build_res.returncode != 0:
                shutil.copy2(self.modelfile_backup_path, self.modelfile_path)
                err_msg = (build_res.stderr or build_res.stdout or "Bilinmeyen hata").strip()
                return EvolutionReport(
                    success=False,
                    promoted=False,
                    rolled_back=True,
                    selected_examples=len(examples),
                    candidate_model=candidate_model,
                    target_model=self.target_model_name,
                    regression_results=[],
                    message=f"Aday model derlenemedi; Modelfile.bak geri yüklendi. Hata: {err_msg}",
                )

            # 4. 3 sabit regresyon testi
            if on_status is not None:
                on_status("[Evrim] 4/5: 3 sabit regresyon testi çalıştırılıyor...")
            regression_results = self._run_regression_suite(
                candidate_model, runner, on_status
            )
            all_passed = all(r.passed for r in regression_results)

            # 5. Terfi veya Rollback
            if all_passed:
                if on_status is not None:
                    on_status(
                        f"[Evrim] 5/5: Regresyon testleri geçti; '{self.target_model_name}' terfi ettiriliyor..."
                    )
                promote_res = run_cli(
                    ["create", self.target_model_name, "-f", str(self.modelfile_path)]
                )
                run_cli(["rm", candidate_model])
                if promote_res.returncode != 0:
                    shutil.copy2(self.modelfile_backup_path, self.modelfile_path)
                    err_msg = (promote_res.stderr or promote_res.stdout).strip()
                    return EvolutionReport(
                        success=False,
                        promoted=False,
                        rolled_back=True,
                        selected_examples=len(examples),
                        candidate_model=candidate_model,
                        target_model=self.target_model_name,
                        regression_results=regression_results,
                        message=f"Terfi sırasında hata oluştu; yedek geri yüklendi: {err_msg}",
                    )
                return EvolutionReport(
                    success=True,
                    promoted=True,
                    rolled_back=False,
                    selected_examples=len(examples),
                    candidate_model=candidate_model,
                    target_model=self.target_model_name,
                    regression_results=regression_results,
                    message=f"Evrim başarılı: '{self.target_model_name}' {len(examples)} güncel örnekle güncellendi.",
                )

            # Başarısız -> Rollback
            if on_status is not None:
                on_status(
                    "[Evrim] Regresyon testi başarısız oldu; Modelfile.bak yedeğine dönülüyor..."
                )
            shutil.copy2(self.modelfile_backup_path, self.modelfile_path)
            run_cli(["rm", candidate_model])
            failed_names = ", ".join(r.name for r in regression_results if not r.passed)
            return EvolutionReport(
                success=False,
                promoted=False,
                rolled_back=True,
                selected_examples=len(examples),
                candidate_model=candidate_model,
                target_model=self.target_model_name,
                regression_results=regression_results,
                message=f"Regresyon testleri başarısız ({failed_names}); mevcut '{self.target_model_name}' korundu ve Modelfile.bak geri yüklendi.",
            )
