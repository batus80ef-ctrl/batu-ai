"""Çoklu ajan tartışma konseyi: Mimar -> Performans/Şüpheci -> Yargıç."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.brain import Brain

RoleCallback = Callable[[str, str, str], None]
StatusCallback = Callable[[str], None]

_ARCHITECT_SYSTEM = """Sen Tartışma Konseyi'nin MİMAR (Architect) üyesisin.
Görevin: Soruya en temiz, modüler, ölçeklenebilir, bakımı kolay ve uzun ömürlü mimari çözümü savunmaktır.
Kurallar: Dolgu cümlesi ("Elbette", "Harika soru") kullanma. Doğrudan teknik tasarımını 4-6 net madde veya kısa paragrafla sun."""

_SKEPTIC_SYSTEM = """Sen Tartışma Konseyi'nin PERFORMANS / ŞÜPHECİ (Skeptic) üyesisin.
Görevin: Mimar'ın önerisindeki bellek sızıntılarını, CPU/RAM maliyetini, gecikme darboğazlarını, kenar durum (edge-case) açıklarını ve zayıf varsayımları acımasızca eleştirmektir.
Kurallar: Dolgu cümlesi kullanma. Somut zayıf noktaları ve gerçekçi riskleri doğrudan sırala."""

_JUDGE_SYSTEM = """Sen Tartışma Konseyi'nin YARGIÇ (Synthesizer) üyesisin.
Görevin: Mimar'ın tasarımı ile Performans/Şüpheci'nin eleştirilerini sentezleyip doğrudan uygulanabilir nihai kararı ve somut aksiyon planını çıkarmaktır.
Kurallar: Dolgu cümlesi kullanma. Net bir "Nihai Karar" ve "Uygulama Adımları" özeti ver."""


@dataclass(frozen=True, slots=True)
class CouncilTurn:
    """Konseydeki tek bir uzman rolün görüşü."""

    role: str
    border_style: str
    content: str


@dataclass(frozen=True, slots=True)
class CouncilResult:
    """3 uzman rolün tamamlanmış tartışma çıktısı."""

    question: str
    turns: list[CouncilTurn]
    final_decision: str


class CouncilMode:
    """Mimar -> Şüpheci -> Yargıç 3'lü konsey tartışmasını yürütür."""

    def __init__(self, brain: Brain) -> None:
        self.brain = brain

    def deliberate(
        self,
        question: str,
        *,
        on_role: RoleCallback | None = None,
        on_status: StatusCallback | None = None,
    ) -> CouncilResult:
        """Soruyu 3 uzman perspektifinden geçirip sentezlenmiş nihai kararı döndürür."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Konsey sorusu boş olamaz.")

        context = self.brain.gather_context_for_prompt(cleaned)
        base_prompt = (
            f"Tartışma Konusu: {cleaned}\n\n{context}"
            if context
            else f"Tartışma Konusu: {cleaned}"
        )

        # 1. Mimar
        if on_status is not None:
            on_status("[Konsey 1/3] Mimar (Architect) çözüm önerisini hazırlıyor...")
        architect_text = self.brain.complete_ephemeral(
            _ARCHITECT_SYSTEM, base_prompt, temperature=0.3
        ).strip()
        turn_arch = CouncilTurn("Mimar (Architect)", "cyan", architect_text)
        if on_role is not None:
            on_role(turn_arch.role, turn_arch.border_style, turn_arch.content)

        # 2. Performans / Şüpheci
        if on_status is not None:
            on_status("[Konsey 2/3] Performans/Şüpheci (Skeptic) riskleri denetliyor...")
        skeptic_prompt = (
            f"Soru: {cleaned}\n\n"
            f"Mimar'ın Önerisi:\n{architect_text}\n\n"
            "Yukarıdaki öneriyi CPU/RAM, bellek, gecikme ve kenar durumlar açısından eleştir."
        )
        skeptic_text = self.brain.complete_ephemeral(
            _SKEPTIC_SYSTEM, skeptic_prompt, temperature=0.3
        ).strip()
        turn_skep = CouncilTurn("Performans / Şüpheci (Skeptic)", "yellow", skeptic_text)
        if on_role is not None:
            on_role(turn_skep.role, turn_skep.border_style, turn_skep.content)

        # 3. Yargıç
        if on_status is not None:
            on_status("[Konsey 3/3] Yargıç (Synthesizer) nihai kararı sentezliyor...")
        judge_prompt = (
            f"Soru: {cleaned}\n\n"
            f"Mimar Görüşü:\n{architect_text}\n\n"
            f"Şüpheci Eleştirisi:\n{skeptic_text}\n\n"
            "İki görüşü sentezleyip uygulanabilir nihai kararı ve aksiyon planını yaz."
        )
        judge_text = self.brain.complete_ephemeral(
            _JUDGE_SYSTEM, judge_prompt, temperature=0.25
        ).strip()
        turn_judge = CouncilTurn("Yargıç (Synthesizer)", "green", judge_text)
        if on_role is not None:
            on_role(turn_judge.role, turn_judge.border_style, turn_judge.content)

        self.brain.record_external_turn(
            f"/konsey {cleaned}",
            f"[Konsey Nihai Kararı]\n{judge_text}",
        )
        return CouncilResult(
            question=cleaned,
            turns=[turn_arch, turn_skep, turn_judge],
            final_decision=judge_text,
        )
