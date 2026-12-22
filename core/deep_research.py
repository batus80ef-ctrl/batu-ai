"""Derin araştırma ve web/yerel belge sentezleyici (/arastir)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from config import BASE_DIR, REPORTS_DIR
from core.knowledge import KnowledgeBase
from core.tools import web_search

if TYPE_CHECKING:
    from core.brain import Brain

StatusCallback = Callable[[str], None]

_SUBQUESTIONS_SYSTEM = """Sen teknik araştırma planlayıcısısın.
Verilen konuyu derinlemesine araştırmak için birbirini tamamlayan 3 veya 4 net alt soruya böl.
Yanıtı yalnızca JSON listesi olarak ver: {"sub_questions": ["...", "...", "..."]}"""

_SYNTHESIS_SYSTEM = """Sen teknik araştırma sentezleyicisisin.
Sana bir araştırma konusu, alt sorular ve yerel belgeler ile web'den toplanmış kaynak bulguları verilecek.
Görevin:
1. Bulguları başlıklar altında yapılandırılmış bir teknik rapora dönüştür.
2. Her önemli iddianın yanında `[Kaynak: <dosya_veya_url>]` biçiminde kaynağını belirt.
3. Kaynaklar arasında çelişen veya farklılaşan bilgiler varsa **"Çelişkiler ve Doğrulama Notları"** bölümünde açıkça vurgula.
4. Gereksiz dolgu cümlesi kullanma."""


@dataclass(frozen=True, slots=True)
class ResearchReport:
    """Tamamlanmış derin araştırma raporu ve meta verileri."""

    topic: str
    sub_questions: list[str]
    sources_used: list[str]
    markdown_report: str
    saved_path: Path | None = None


class DeepResearcher:
    """Konuyu alt sorulara böler, yerel belge + web kaynaklarını toplar ve sentez raporu üretir."""

    def __init__(
        self,
        brain: Brain,
        knowledge_base: KnowledgeBase,
        *,
        reports_dir: Path | str = REPORTS_DIR,
        extra_docs_dir: Path | str | None = None,
    ) -> None:
        self.brain = brain
        self.knowledge_base = knowledge_base
        self.reports_dir = Path(reports_dir)
        self.extra_docs_dir = Path(extra_docs_dir or (BASE_DIR / "belgeler"))

    @staticmethod
    def _slugify(text: str) -> str:
        cleaned = re.sub(r"[^0-9a-zA-ZçğıöşüÇĞİÖŞÜ]+", "_", text.lower()).strip("_")
        return (cleaned[:40] or "arastirma_raporu").strip("_")

    def _decompose_topic(self, topic: str) -> list[str]:
        raw = self.brain.complete_ephemeral(
            _SUBQUESTIONS_SYSTEM, f"Konu: {topic}", temperature=0.2
        ).strip()
        try:
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            parsed = json.loads(raw)
            qs = parsed.get("sub_questions", [])
            if isinstance(qs, list):
                cleaned = [str(q).strip() for q in qs if str(q).strip()]
                if cleaned:
                    return cleaned[:4]
        except Exception:
            pass
        return [
            f"{topic} temel tanımı ve mimarisi",
            f"{topic} performans ve sınır durumları",
            f"{topic} en iyi uygulama örnekleri",
        ]

    def _search_extra_belgeler_dir(self, query: str) -> list[tuple[str, str]]:
        if not self.extra_docs_dir.exists() or not self.extra_docs_dir.is_dir():
            return []
        tokens = [t for t in re.findall(r"\w+", query.casefold()) if len(t) > 2]
        hits: list[tuple[str, str]] = []
        for p in sorted(self.extra_docs_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".md", ".txt", ".py"}:
                continue
            try:
                content = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            lowered = content.casefold()
            if any(tok in lowered for tok in tokens):
                rel = f"belgeler/{p.relative_to(self.extra_docs_dir).as_posix()}"
                hits.append((rel, content[:800]))
        return hits[:2]

    def save_report(self, topic: str, markdown_report: str) -> Path:
        """Raporu reports/ klasörüne atomik olarak Markdown dosyası biçiminde kaydeder."""
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self._slugify(topic)}_{stamp}.md"
        target = self.reports_dir / filename
        tmp = target.with_suffix(".md.tmp")
        try:
            tmp.write_text(markdown_report, encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return target

    def research(
        self,
        topic: str,
        *,
        save: bool = False,
        allow_web: bool = True,
        on_status: StatusCallback | None = None,
    ) -> ResearchReport:
        """Derin araştırma sürecini yürütüp yapılandırılmış teknik rapor döndürür."""
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            raise ValueError("Araştırma konusu boş olamaz.")

        if on_status is not None:
            on_status("[Araştır 1/3] Konu alt sorulara bölünüyor...")
        sub_questions = self._decompose_topic(cleaned_topic)

        is_local = self.brain.engine_mode == "local"
        evidence_blocks: list[str] = []
        sources_used: list[str] = []

        if on_status is not None:
            on_status(
                f"[Araştır 2/3] {len(sub_questions)} alt soru için yerel belgeler ve web taranıyor..."
            )

        for idx, sub_q in enumerate(sub_questions, start=1):
            local_res = self.knowledge_base.search(
                sub_q, top_k=2, allow_remote_embeddings=not is_local
            )
            for chunk in local_res.chunks:
                if chunk.source not in sources_used:
                    sources_used.append(chunk.source)
                evidence_blocks.append(
                    f"[Alt Soru {idx}: {sub_q} | Yerel Kaynak: {chunk.source}]\n{chunk.content[:600]}"
                )

            for rel_name, excerpt in self._search_extra_belgeler_dir(sub_q):
                if rel_name not in sources_used:
                    sources_used.append(rel_name)
                evidence_blocks.append(
                    f"[Alt Soru {idx}: {sub_q} | Yerel Kaynak: {rel_name}]\n{excerpt}"
                )

            if allow_web:
                web_out = web_search(sub_q, max_results=3)
                if not web_out.startswith("Arama sırasında hata") and "bulunamadı" not in web_out:
                    if "DuckDuckGo Web" not in sources_used:
                        sources_used.append("DuckDuckGo Web")
                    evidence_blocks.append(
                        f"[Alt Soru {idx}: {sub_q} | Web Kaynakları]\n{web_out[:900]}"
                    )

        if not evidence_blocks:
            evidence_blocks.append(
                "Harici web veya yerel belge eşleşmesi bulunamadı; mevcut teknik bilgi birikimine dayanarak analiz yap ve doğrulanması gereken noktaları belirt."
            )

        # Bağlam bütçesini koru
        combined_evidence = "\n\n".join(evidence_blocks)[:4500]

        if on_status is not None:
            on_status("[Araştır 3/3] Bulgular sentezleniyor ve çelişkiler kontrol ediliyor...")

        synthesis_prompt = (
            f"Ana Konu: {cleaned_topic}\n\n"
            f"Alt Sorular:\n"
            + "\n".join(f"- {q}" for q in sub_questions)
            + f"\n\nToplanan Kaynak Bulguları:\n{combined_evidence}"
        )
        markdown_report = self.brain.complete_ephemeral(
            _SYNTHESIS_SYSTEM, synthesis_prompt, temperature=0.25
        ).strip()

        saved_path: Path | None = None
        if save:
            saved_path = self.save_report(cleaned_topic, markdown_report)

        self.brain.record_external_turn(
            f"/arastir {cleaned_topic}", markdown_report
        )
        return ResearchReport(
            topic=cleaned_topic,
            sub_questions=sub_questions,
            sources_used=sources_used,
            markdown_report=markdown_report,
            saved_path=saved_path,
        )
