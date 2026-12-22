"""Üç fazlı bilişsel ajan motoru: Plan -> Üret/Doğrula (Kum Havuzu) -> Eleştir (Critic)."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from modules.sandbox_executor import SandboxExecutor, SelfHealResult, extract_python_code

if TYPE_CHECKING:
    from core.brain import Brain

StatusCallback = Callable[[str], None]

_FILLER_PREFIX_RE = re.compile(
    r"^(?:Elbette[!,.:\s]*|Harika(?:\s+bir)?\s+soru[!,.:\s]*|Tabii(?:\s+ki)?[!,.:\s]*|Memnuniyetle[!,.:\s]*)+",
    flags=re.IGNORECASE,
)

_PLANNER_SYSTEM = """Sen Çekirdek v5 Planlayıcı modülüsün.
Görevin yalnızca kısa ve uygulanabilir bir çözüm planı üretmektir (en fazla 4 madde).
Eğer soruda matematiksel hesaplama, algoritma veya Python kodu varsa planın içine mutlaka `PYTHON_SANDBOX_GEREKLI: EVET` satırını ekle; yoksa `PYTHON_SANDBOX_GEREKLI: HAYIR` yaz.
Gereksiz selamlama veya giriş yazma."""

_EXECUTOR_SYSTEM = """Sen Batu-AI Çekirdek v5 Çözüm Üreticisisin.
Verilen planı, kalıcı bellek ve RAG bağlamını kullanarak soruyu çöz.
Kurallar:
- Robotik giriş/kapanış ("Elbette", "Harika soru", "Özetle:") kullanma.
- Matematik/hesap veya algoritma doğrulaması gerekiyorsa doğrulanabilir bir ```python ... ``` bloğu üret (print ile sonucu yazdır).
- Varsayımları açık belirt, emin olmadığın veriyi uydurma."""

_REPAIR_SYSTEM = """Sen Python hata ayıklama modülüsün.
Verilen Python kodundaki hatayı stderr çıktısına göre düzelt ve YALNIZCA çalışır Python kodunu ```python ... ``` bloğu içinde döndür. Açıklama yazma."""

_CRITIC_SYSTEM = """Sen Batu-AI Çekirdek v5 Eleştirmen (Critic) modülüsün.
Sana kullanıcının sorusu, taslak çözüm ve varsa kum havuzunda çalıştırılmış `[Doğrulandı ✓]` çıktısı verilecek.
Görevin:
1. Mantık hatası, kenar durum (edge-case) eksikliği veya matematiksel çelişki varsa düzelt.
2. Eğer `[Doğrulandı ✓]` çıktısı varsa nihai sonucu kesinlikle bu doğrulanmış çıktıya dayandır ve kullanıcıya kodu/çıktıyı net sun.
3. "Elbette", "Harika soru", "Tabii ki", "Özetle:" gibi dolgu ifadelerini tamamen temizle; ilk cümleden doğrudan cevaba başla.
4. Matematiksel/mantıksal doğrulama sorularında adımları gösterip nihai kararı en sonda ilan et."""

_AUTO_DEEP_CUES: tuple[str, ...] = (
    "mimari tasarla",
    "sistem tasarla",
    "adım adım ispat",
    "derin analiz",
    "kendi kendini doğrula",
)


def should_use_deep_mode(prompt: str) -> bool:
    """Açıkça çok aşamalı mimari veya ispat isteyen karmaşık soruları algılar."""
    lowered = prompt.casefold()
    return any(cue in lowered for cue in _AUTO_DEEP_CUES)


class ReasoningEngine:
    """Planner -> Executor (+ Sandbox Self-Healing) -> Critic döngüsünü yürütür."""

    def __init__(
        self,
        brain: Brain,
        *,
        sandbox: SandboxExecutor | None = None,
        max_repairs: int = 2,
    ) -> None:
        self.brain = brain
        self.sandbox = sandbox or SandboxExecutor()
        self.max_repairs = max(0, max_repairs)

    @staticmethod
    def _emit(on_status: StatusCallback | None, message: str) -> None:
        if on_status is not None:
            on_status(message)

    @staticmethod
    def _strip_filler_prefix(text: str) -> str:
        return _FILLER_PREFIX_RE.sub("", text.lstrip(), count=1)

    def _build_repair_callback(
        self,
    ) -> Callable[[str, str, int], str]:
        def _repair(broken_code: str, stderr: str, attempt: int) -> str:
            repair_prompt = (
                f"Deneme #{attempt} başarısız oldu.\n\n"
                f"Hatalı Kod:\n```python\n{broken_code}\n```\n\n"
                f"Hata Çıktısı (STDERR):\n{stderr}\n\n"
                "Kodu düzeltilmiş biçimde yalnızca ```python ... ``` içinde ver."
            )
            return self.brain.complete_ephemeral(
                _REPAIR_SYSTEM, repair_prompt, temperature=0.1
            )

        return _repair

    def _verify_code_if_present(
        self,
        draft: str,
        *,
        force_python_hint: bool,
        prompt: str,
        on_status: StatusCallback | None,
    ) -> SelfHealResult | None:
        code = extract_python_code(draft) if "```" in draft else ""
        if not code and force_python_hint:
            code_gen = self.brain.complete_ephemeral(
                "Sorudaki sayısal/algoritmik iddiayı doğrulayan kısa Python kodu yaz. Sadece ```python ... ``` ver.",
                prompt,
                temperature=0.1,
            )
            code = extract_python_code(code_gen) if code_gen.strip() else ""

        if not code:
            return None

        return self.sandbox.execute_with_self_healing(
            code,
            fix_callback=self._build_repair_callback(),
            max_repairs=self.max_repairs,
            on_status=on_status,
            prompt_context=prompt,
        )

    def run_stream(
        self,
        prompt: str,
        *,
        on_status: StatusCallback | None = None,
    ) -> Iterator[str]:
        """3 fazlı Plan -> Doğrulama -> Yanıt döngüsünü yürütüp nihai yanıtı akıtır."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Boş soru gönderilemez.")

        context_block = self.brain.gather_context_for_prompt(cleaned_prompt)

        # --- Faz 1: Planner ---
        self._emit(on_status, "[Plan] → Alt adımlar ve gerekli araçlar planlanıyor...")
        planner_input = (
            f"Soru: {cleaned_prompt}\n\n{context_block}"
            if context_block
            else f"Soru: {cleaned_prompt}"
        )
        plan_text = self.brain.complete_ephemeral(
            _PLANNER_SYSTEM, planner_input, temperature=0.1
        )
        needs_sandbox = "PYTHON_SANDBOX_GEREKLI: EVET" in plan_text.upper()

        # --- Faz 2: Executor + Sandbox Self-Healing ---
        self._emit(
            on_status,
            "[Plan] → [Doğrulama] → Çözüm üretiliyor ve doğrulanıyor...",
        )
        executor_input = (
            f"Soru:\n{cleaned_prompt}\n\n"
            f"Plan:\n{plan_text}\n\n"
            f"{context_block}"
        ).strip()
        draft_text = self.brain.complete_ephemeral(
            _EXECUTOR_SYSTEM, executor_input, temperature=0.2
        )

        heal_result = self._verify_code_if_present(
            draft_text,
            force_python_hint=needs_sandbox,
            prompt=cleaned_prompt,
            on_status=on_status,
        )

        verification_section = ""
        if heal_result is not None:
            verification_section = (
                "\n\nKum Havuzu Doğrulama Sonucu:\n"
                + self.sandbox.format_verified_output(heal_result)
            )

        # --- Faz 3: Critic + Streaming Final Answer ---
        self._emit(on_status, "[Plan] → [Doğrulama] → [Yanıt]")
        critic_input = (
            f"Kullanıcı Sorusu:\n{cleaned_prompt}\n\n"
            f"Plan:\n{plan_text}\n\n"
            f"Taslak Çözüm:\n{draft_text}"
            f"{verification_section}"
        )

        collected: list[str] = []
        first_buffer = ""
        flushed_prefix = False

        for chunk in self.brain.stream_ephemeral(
            _CRITIC_SYSTEM, critic_input, temperature=0.2
        ):
            if not flushed_prefix:
                first_buffer += chunk
                if len(first_buffer) >= 32:
                    cleaned_start = self._strip_filler_prefix(first_buffer)
                    flushed_prefix = True
                    if cleaned_start:
                        collected.append(cleaned_start)
                        yield cleaned_start
            else:
                collected.append(chunk)
                yield chunk

        if not flushed_prefix and first_buffer:
            cleaned_start = self._strip_filler_prefix(first_buffer)
            if cleaned_start:
                collected.append(cleaned_start)
                yield cleaned_start

        if heal_result is not None and heal_result.success:
            full_so_far = "".join(collected)
            if "[Doğrulandı" not in full_so_far:
                badge_block = (
                    f"\n\n[Doğrulandı ✓] "
                    f"(Çıktı: `{heal_result.execution.stdout or 'OK'}`)"
                )
                collected.append(badge_block)
                yield badge_block

        final_answer = "".join(collected)
        self.brain.record_external_turn(cleaned_prompt, final_answer)

        evolution = getattr(self.brain, "evolution_engine", None)
        if evolution is not None and final_answer.strip():
            # Sandbox başarısı zaten sandbox içinde kaydedildi; Critic düzeltmesini de havuza ekle
            if draft_text.strip() != final_answer.strip() and heal_result is None:
                had_filler = bool(_FILLER_PREFIX_RE.match(draft_text.lstrip()))
                critique_note = (
                    "Critic dolgu ifadesi temizledi veya yanıtı iyileştirdi."
                    if had_filler
                    else "Critic tarafından mantık/kenar durum iyileştirmesi uygulandı."
                )
                evolution.record_experience(
                    task_type="critic_fix",
                    prompt=cleaned_prompt,
                    flawed_attempt=draft_text,
                    error_or_critique=critique_note,
                    verified_solution=final_answer,
                    priority=2,
                )

    def run(
        self,
        prompt: str,
        *,
        on_status: StatusCallback | None = None,
    ) -> str:
        """Akışı birleştirip nihai yanıtı tek seferde döndürür."""
        return "".join(self.run_stream(prompt, on_status=on_status))
