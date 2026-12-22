"""Otonom test ve hata avcısı (/test-yaz <dosya_yolu>)."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from config import BASE_DIR, WORKSPACE_DIR
from core.sandbox_executor import ExecutionResult, SandboxExecutor, extract_python_code

if TYPE_CHECKING:
    from core.brain import Brain

StatusCallback = Callable[[str], None]

_SUPPORTED_LANGS: dict[str, str] = {
    ".py": "Python",
    ".java": "Java",
    ".cpp": "C++20",
    ".cc": "C++20",
    ".cxx": "C++20",
    ".hpp": "C++20",
}

_TEST_GEN_SYSTEM = """Sen kıdemli bir yazılım test mühendisisin.
Verilen kaynak dosya için sınır durumlarını (edge-cases), sıfıra bölme, null/None/boş girdi, geçersiz tip ve taşma (overflow) senaryolarını kapsayan birim testleri yaz.
Kurallar:
- Python için standart `unittest` modülüyle çalışan eksiksiz bir test dosyası üret (hedef modülü `import` ederken dosya konumuna göre `sys.path` ekle).
- Java için JUnit 5 (`@Test`, `assertThrows`, `assertEquals`) test sınıfı üret.
- C++20 için `assert` veya GoogleTest (`TEST(...)`) test dosyası üret.
- Çıktıda test kodunu uygun dil kod bloğu içinde ver."""

_ROOT_CAUSE_SYSTEM = """Sen hata avcısı (root-cause analyzer) modülüsün.
Verilen kaynak kod ve başarısız test çıktısını inceleyerek her başarısız testin olası kök nedenini kısa, net ve uygulanabilir maddeler halinde raporla."""


@dataclass(frozen=True, slots=True)
class AutoTestReport:
    """Üretilen testlerin çalıştırma ve kök neden analizi sonucu."""

    source_path: Path
    language: str
    generated_test_code: str
    test_file_path: Path | None
    execution: ExecutionResult | None
    root_cause_analysis: str


class AutoTester:
    """Python, Java ve C++20 dosyaları için otomatik sınır-durum testleri üretip çalıştırır."""

    def __init__(
        self,
        brain: Brain,
        *,
        sandbox: SandboxExecutor | None = None,
        workspace_dir: Path | str = WORKSPACE_DIR,
    ) -> None:
        self.brain = brain
        self.workspace_dir = Path(workspace_dir)
        self.sandbox = sandbox or SandboxExecutor(workspace_dir=self.workspace_dir)

    def generate_and_run(
        self,
        file_path: str | Path,
        *,
        on_status: StatusCallback | None = None,
    ) -> AutoTestReport:
        """Kaynak dosyayı okur, testleri üretir ve Python dosyalarını kum havuzunda çalıştırır."""
        target = Path(file_path).expanduser()
        if not target.is_absolute():
            target = (BASE_DIR / target).resolve()
        else:
            target = target.resolve()

        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Kaynak dosya bulunamadı: '{file_path}'")

        language = _SUPPORTED_LANGS.get(target.suffix.lower())
        if language is None:
            raise ValueError(
                f"Desteklenmeyen dosya uzantısı '{target.suffix}'. Desteklenenler: Python (.py), Java (.java), C++20 (.cpp/.hpp)"
            )

        source_code = target.read_text(encoding="utf-8", errors="replace")
        excerpt = source_code[:6500]

        if on_status is not None:
            on_status(f"[Test Avcısı] '{target.name}' ({language}) için sınır-durum testleri üretiliyor...")

        prompt = (
            f"Dil: {language}\n"
            f"Dosya Adı: {target.name}\n"
            f"Tam Dizin: {target.parent}\n"
            f"Modül Adı (Python ise): {target.stem}\n\n"
            f"Kaynak Kod:\n```\n{excerpt}\n```"
        )
        raw_test = self.brain.complete_ephemeral(
            _TEST_GEN_SYSTEM, prompt, temperature=0.15
        ).strip()

        test_code = extract_python_code(raw_test)
        if language != "Python":
            return AutoTestReport(
                source_path=target,
                language=language,
                generated_test_code=raw_test,
                test_file_path=None,
                execution=None,
                root_cause_analysis="",
            )

        # Python test dosyasını workspace/'e yaz ve hedef modül dizinini sys.path'e ekle
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        test_file = self.workspace_dir / f"auto_test_{target.stem}.py"
        bootstrap = (
            "import sys\n"
            f"sys.path.insert(0, {str(target.parent)!r})\n\n"
        )
        if str(target.parent) not in test_code:
            full_test_code = bootstrap + test_code
        else:
            full_test_code = test_code

        if "unittest.main()" not in full_test_code:
            full_test_code += "\n\nif __name__ == '__main__':\n    unittest.main()\n"

        tmp = test_file.with_suffix(".py.tmp")
        tmp.write_text(full_test_code, encoding="utf-8")
        os.replace(tmp, test_file)

        if on_status is not None:
            on_status(f"[Test Avcısı] '{test_file.name}' kum havuzunda çalıştırılıyor...")

        exec_res = self.sandbox.run_python(full_test_code, timeout=15)
        root_cause = ""
        if not exec_res.ok:
            if on_status is not None:
                on_status("[Test Avcısı] Başarısız testlerin kök nedeni analiz ediliyor...")
            analysis_prompt = (
                f"Kaynak Kod ({target.name}):\n```python\n{excerpt[:3000]}\n```\n\n"
                f"Test Kodu:\n```python\n{full_test_code[:2500]}\n```\n\n"
                f"Test Çıktısı (STDERR/STDOUT):\n{exec_res.stderr}\n{exec_res.stdout}"
            )
            root_cause = self.brain.complete_ephemeral(
                _ROOT_CAUSE_SYSTEM, analysis_prompt, temperature=0.2
            ).strip()

        return AutoTestReport(
            source_path=target,
            language=language,
            generated_test_code=full_test_code,
            test_file_path=test_file,
            execution=exec_res,
            root_cause_analysis=root_cause,
        )
