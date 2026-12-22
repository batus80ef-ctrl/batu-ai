"""Otonom Python kod doğrulama kum havuzu ve Self-Healing (kendi kendini onarma) döngüsü."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from config import PYTHON_EXEC_TIMEOUT, WORKSPACE_DIR

_CODE_BLOCK_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)

FixCallback = Callable[[str, str, int], str]
StatusCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Tek bir izole Python çalıştırmasının sonucunu taşır."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_s: float

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.returncode == 0


@dataclass(frozen=True, slots=True)
class SelfHealResult:
    """Self-healing döngüsü sonundaki nihai kod ve doğrulama sonucunu taşır."""

    success: bool
    final_code: str
    execution: ExecutionResult
    attempts: int
    repaired: bool


def extract_python_code(text: str) -> str:
    """Markdown kod bloklarından Python kodunu temiz biçimde ayıklar."""
    stripped = (text or "").strip()
    if not stripped:
        return ""
    matches = _CODE_BLOCK_RE.findall(stripped)
    if matches:
        return "\n\n".join(m.strip() for m in matches if m.strip())
    return stripped


class SandboxExecutor:
    """İzole workspace/ alt sürecinde Python kodu çalıştırır ve hataları otomatik onarır."""

    def __init__(
        self,
        *,
        workspace_dir: Path | str = WORKSPACE_DIR,
        timeout: int = PYTHON_EXEC_TIMEOUT,
        max_output_chars: int = 6000,
        evolution_engine: object | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = max(1, timeout)
        self.max_output_chars = max(500, max_output_chars)
        self.evolution_engine = evolution_engine

    def run_python(
        self,
        code: str,
        *,
        timeout: int | None = None,
    ) -> ExecutionResult:
        """Verilen Python kodunu zaman aşımlı izole alt süreçte çalıştırır."""
        cleaned = extract_python_code(code)
        if not cleaned:
            return ExecutionResult(
                returncode=1,
                stdout="",
                stderr="Hata: Çalıştırılacak Python kodu boş olamaz.",
                timed_out=False,
                elapsed_s=0.0,
            )

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        effective_timeout = max(1, timeout or self.timeout)

        start = time.perf_counter()
        try:
            completed = subprocess.run(
                [sys.executable, "-c", cleaned],
                cwd=str(self.workspace_dir.resolve()),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
                env=env,
            )
            elapsed = time.perf_counter() - start
            stdout = (completed.stdout or "").strip()[: self.max_output_chars]
            stderr = (completed.stderr or "").strip()[: self.max_output_chars]
            return ExecutionResult(
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                elapsed_s=elapsed,
            )
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - start
            return ExecutionResult(
                returncode=-1,
                stdout="",
                stderr=f"TimeoutError: Kod {effective_timeout} saniyelik zaman aşımını aştı.",
                timed_out=True,
                elapsed_s=elapsed,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return ExecutionResult(
                returncode=1,
                stdout="",
                stderr=f"Alt süreç hatası: {exc}",
                timed_out=False,
                elapsed_s=elapsed,
            )

    def execute_with_self_healing(
        self,
        code: str,
        fix_callback: FixCallback | None = None,
        *,
        max_repairs: int = 2,
        on_status: StatusCallback | None = None,
        prompt_context: str = "",
    ) -> SelfHealResult:
        """Kodu çalıştırır; hata alırsa stderr'i geri besleyerek en fazla max_repairs kez onarır."""
        initial_code = extract_python_code(code)
        current_code = initial_code
        repairs_limit = max(0, max_repairs)
        last_error = ""

        for attempt in range(repairs_limit + 1):
            result = self.run_python(current_code)
            if result.ok:
                heal_res = SelfHealResult(
                    success=True,
                    final_code=current_code,
                    execution=result,
                    attempts=attempt + 1,
                    repaired=attempt > 0,
                )
                if self.evolution_engine is not None and prompt_context.strip():
                    self.evolution_engine.record_experience(
                        task_type="sandbox_heal" if attempt > 0 else "sandbox_verified",
                        prompt=prompt_context,
                        flawed_attempt=initial_code if attempt > 0 else "",
                        error_or_critique=last_error,
                        verified_solution=self.format_verified_output(heal_res),
                        priority=2 if attempt > 0 else 1,
                    )
                return heal_res

            if fix_callback is None or attempt >= repairs_limit:
                return SelfHealResult(
                    success=False,
                    final_code=current_code,
                    execution=result,
                    attempts=attempt + 1,
                    repaired=attempt > 0,
                )

            error_feedback = result.stderr or f"Çıkış kodu: {result.returncode}"
            last_error = error_feedback
            if on_status is not None:
                on_status(
                    f"[Kum Havuzu: Hata algılandı, otomatik onarım deneniyor ({attempt + 1}/{repairs_limit})...]"
                )

            try:
                candidate = extract_python_code(
                    fix_callback(current_code, error_feedback, attempt + 1)
                )
            except Exception:
                return SelfHealResult(
                    success=False,
                    final_code=current_code,
                    execution=result,
                    attempts=attempt + 1,
                    repaired=attempt > 0,
                )

            if not candidate:
                return SelfHealResult(
                    success=False,
                    final_code=current_code,
                    execution=result,
                    attempts=attempt + 1,
                    repaired=attempt > 0,
                )
            current_code = candidate

        # Erişilmez koruma dönüşü
        last_res = self.run_python(current_code)
        return SelfHealResult(
            success=last_res.ok,
            final_code=current_code,
            execution=last_res,
            attempts=repairs_limit + 1,
            repaired=True,
        )

    @staticmethod
    def format_verified_output(heal_result: SelfHealResult) -> str:
        """Doğrulanmış kodu ve çıktıyı okunaklı Markdown formatında döndürür."""
        exec_res = heal_result.execution
        if heal_result.success:
            badge = "[Doğrulandı ✓]"
            if heal_result.repaired:
                badge += f" (Otomatik Onarım: {heal_result.attempts}. denemede geçti)"
            output_text = exec_res.stdout or "(Çıktı üretilmedi, çıkış kodu 0)"
            return (
                f"{badge}\n\n"
                f"```python\n{heal_result.final_code}\n```\n\n"
                f"**Doğrulanmış Çıktı ({exec_res.elapsed_s:.2f}s):**\n"
                f"```text\n{output_text}\n```"
            )

        err_text = exec_res.stderr or f"Çıkış kodu: {exec_res.returncode}"
        return (
            f"[Doğrulama Başarısız] ({heal_result.attempts} deneme)\n\n"
            f"```python\n{heal_result.final_code}\n```\n\n"
            f"**Hata Çıktısı:**\n```text\n{err_text}\n```"
        )
