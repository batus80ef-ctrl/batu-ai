"""Otonom araç üretici: güvenli dinamik Python aracı sentezler, test eder ve kaydeder."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config import BASE_DIR, DYNAMIC_TOOLS_DIR, WORKSPACE_DIR
from core.sandbox_executor import SandboxExecutor, extract_python_code

if TYPE_CHECKING:
    from core.brain import Brain

StatusCallback = Callable[[str], None]

_VALID_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")

ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "collections",
        "csv",
        "datetime",
        "functools",
        "hashlib",
        "io",
        "itertools",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "statistics",
        "string",
        "textwrap",
        "typing",
        "pypdf",
    }
)

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "httpx",
        "httpx2",
        "ctypes",
        "winreg",
        "shutil",
        "multiprocessing",
        "pty",
        "webbrowser",
    }
)

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "system", "popen", "remove", "unlink", "rmdir"}
)

_SYNTH_SYSTEM_PROMPT = """Sen güvenli bir Python araç sentezleyicisisin.
Görevin verilen işlev tanımı için tek bir temiz, tip belirteçli (type hints) ve docstring'li Python fonksiyonu yazmaktır.
Kurallar:
1. Yalnızca güvenli standart kütüphaneleri (json, csv, math, re, collections, pathlib, datetime, statistics, io, typing) veya pypdf kullan.
2. subprocess, socket, urllib, requests, shutil, eval, exec, os.system KESİNLİKLE kullanma.
3. Dosya erişimi gerekiyorsa yalnızca proje içi göreli yollar veya workspace/ klasörü içinde çalış.
4. Fonksiyon tüm sonuçları okunabilir `str` olarak döndürsün.
5. Çıktıda YALNIZCA ```python ... ``` bloğu içinde araç fonksiyonu + hemen altında `if __name__ == "__main__":` birim testi (`assert` ifadeleriyle) ver."""


@dataclass(frozen=True, slots=True)
class SynthesizedToolResult:
    """Dinamik araç üretimi ve doğrulama sonucu."""

    success: bool
    tool_name: str
    file_path: Path | None
    function: Callable[..., Any] | None
    test_output: str
    error: str = ""


class ToolSafetyError(Exception):
    """Dinamik araç kodu güvenlik denetiminden geçemediğinde fırlatılır."""


def validate_tool_ast(code: str, expected_func_name: str) -> None:
    """AST üzerinden yasaklı modülleri ve tehlikeli çağrıları denetler."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ToolSafetyError(f"Sözdizimi hatası: {exc}") from exc

    has_expected_func = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == expected_func_name:
            has_expected_func = True

        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in FORBIDDEN_MODULES or root_mod not in ALLOWED_STDLIB_MODULES:
                    raise ToolSafetyError(
                        f"İzin verilmeyen modül içe aktarması: '{alias.name}'"
                    )

        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            root_mod = mod_name.split(".", 1)[0]
            if root_mod in FORBIDDEN_MODULES or root_mod not in ALLOWED_STDLIB_MODULES:
                raise ToolSafetyError(
                    f"İzin verilmeyen modül içe aktarması: '{mod_name}'"
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise ToolSafetyError(
                    f"Yasaklı çağrı tespit edildi: '{node.func.id}()'"
                )
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                raise ToolSafetyError(
                    f"Yasaklı yöntem çağrısı tespit edildi: '.{node.func.attr}()'"
                )

    if not has_expected_func:
        raise ToolSafetyError(
            f"Kod içinde '{expected_func_name}' adlı fonksiyon tanımı bulunamadı."
        )


class ToolSynthesizer:
    """Eksik yetenekler için tools/dynamic/ altında test edilmiş araçlar üretir."""

    def __init__(
        self,
        *,
        brain: Brain | None = None,
        sandbox: SandboxExecutor | None = None,
        dynamic_tools_dir: Path | str = DYNAMIC_TOOLS_DIR,
        project_root: Path | str = BASE_DIR,
    ) -> None:
        self.brain = brain
        self.sandbox = sandbox or SandboxExecutor(workspace_dir=WORKSPACE_DIR)
        self.dynamic_tools_dir = Path(dynamic_tools_dir)
        self.project_root = Path(project_root).resolve()
        self._ensure_package_dirs()

    def _ensure_package_dirs(self) -> None:
        self.dynamic_tools_dir.mkdir(parents=True, exist_ok=True)
        tools_parent = self.dynamic_tools_dir.parent
        parent_init = tools_parent / "__init__.py"
        if not parent_init.exists():
            parent_init.write_text('"""Dinamik ajan araçları paketi."""\n', encoding="utf-8")
        dyn_init = self.dynamic_tools_dir / "__init__.py"
        if not dyn_init.exists():
            dyn_init.write_text('"""Otomatik üretilen kalıcı araçlar."""\n', encoding="utf-8")

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        tmp = path.with_suffix(".py.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    def _import_tool_function(
        self, file_path: Path, func_name: str
    ) -> Callable[..., Any]:
        module_name = f"dynamic_tool_{func_name}_{abs(hash(str(file_path))) % 100000}"
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Modül yüklenemedi: {file_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        func = getattr(module, func_name, None)
        if not callable(func):
            raise AttributeError(
                f"'{file_path.name}' içinde '{func_name}' fonksiyonu bulunamadı."
            )
        return func

    def register_and_test_tool(
        self,
        tool_name: str,
        code: str,
        *,
        test_code: str = "",
        on_status: StatusCallback | None = None,
    ) -> SynthesizedToolResult:
        """Verilen Python araç kodunu güvenlik + kum havuzu testinden geçirip kalıcı kaydeder."""
        cleaned_name = tool_name.strip().lower()
        if not _VALID_TOOL_NAME_RE.match(cleaned_name):
            return SynthesizedToolResult(
                success=False,
                tool_name=cleaned_name,
                file_path=None,
                function=None,
                test_output="",
                error="Geçersiz araç adı: küçük harf, rakam ve '_' kullanın (ör. kelime_frekansi_analiz).",
            )

        extracted_code = extract_python_code(code)
        try:
            validate_tool_ast(extracted_code, cleaned_name)
        except ToolSafetyError as exc:
            return SynthesizedToolResult(
                success=False,
                tool_name=cleaned_name,
                file_path=None,
                function=None,
                test_output="",
                error=f"Güvenlik denetimi başarısız: {exc}",
            )

        combined_test = extracted_code
        if test_code.strip():
            combined_test = f"{extracted_code}\n\n{extract_python_code(test_code)}"

        if on_status is not None:
            on_status(f"[Araç Üretici: '{cleaned_name}' kum havuzunda test ediliyor...]")

        exec_res = self.sandbox.run_python(combined_test)
        if not exec_res.ok:
            return SynthesizedToolResult(
                success=False,
                tool_name=cleaned_name,
                file_path=None,
                function=None,
                test_output=exec_res.stderr or exec_res.stdout,
                error=f"Birim testi başarısız: {exec_res.stderr}",
            )

        target_file = self.dynamic_tools_dir / f"{cleaned_name}.py"
        self._ensure_package_dirs()
        self._atomic_write(target_file, extracted_code.rstrip() + "\n")

        try:
            func = self._import_tool_function(target_file, cleaned_name)
        except Exception as exc:
            target_file.unlink(missing_ok=True)
            return SynthesizedToolResult(
                success=False,
                tool_name=cleaned_name,
                file_path=None,
                function=None,
                test_output=exec_res.stdout,
                error=f"Dinamik yükleme hatası: {exc}",
            )

        if self.brain is not None:
            existing_names = {
                getattr(t, "__name__", "") for t in self.brain.tools
            }
            if cleaned_name not in existing_names:
                self.brain.register_tool(func)

        return SynthesizedToolResult(
            success=True,
            tool_name=cleaned_name,
            file_path=target_file,
            function=func,
            test_output=exec_res.stdout or "Birim testi geçti (çıkış kodu 0).",
        )

    def synthesize_with_llm(
        self,
        tool_name: str,
        specification: str,
        *,
        on_status: StatusCallback | None = None,
    ) -> SynthesizedToolResult:
        """Aktif LLM üzerinden araç kodu üretir, kum havuzunda sınar ve kaydeder."""
        if self.brain is None:
            return SynthesizedToolResult(
                success=False,
                tool_name=tool_name,
                file_path=None,
                function=None,
                test_output="",
                error="LLM istemcisi (Brain) bağlı değil.",
            )

        cleaned_name = tool_name.strip().lower()
        if on_status is not None:
            on_status(f"[Araç Üretici: '{cleaned_name}' sentezleniyor...]")

        prompt = (
            f"Fonksiyon Adı: {cleaned_name}\n"
            f"Gereksinim: {specification.strip()}\n\n"
            "Fonksiyonu ve altında `assert` içeren `if __name__ == '__main__':` testini üret."
        )
        raw = self.brain.complete_ephemeral(_SYNTH_SYSTEM_PROMPT, prompt, temperature=0.1)
        code = extract_python_code(raw)

        for attempt in range(2):
            res = self.register_and_test_tool(
                cleaned_name, code, on_status=on_status
            )
            if res.success:
                return res
            if attempt == 1:
                return res
            fix_prompt = (
                f"Önceki kod şu hatayı verdi: {res.error}\n\n"
                f"Hatalı kod:\n```python\n{code}\n```\n\n"
                "Güvenlik ve test kurallarına uygun düzeltilmiş kodu yalnızca ```python ... ``` içinde ver."
            )
            code = extract_python_code(
                self.brain.complete_ephemeral(_SYNTH_SYSTEM_PROMPT, fix_prompt, temperature=0.1)
            )
        return res  # pragma: no cover

    def load_persisted_tools(self) -> list[Callable[..., Any]]:
        """tools/dynamic/ altındaki kayıtlı güvenli araçları yükleyip döndürür."""
        self._ensure_package_dirs()
        loaded: list[Callable[..., Any]] = []
        for py_file in sorted(self.dynamic_tools_dir.glob("*.py")):
            if py_file.name == "__init__.py":
                continue
            func_name = py_file.stem
            if not _VALID_TOOL_NAME_RE.match(func_name):
                continue
            try:
                source = py_file.read_text(encoding="utf-8")
                validate_tool_ast(source, func_name)
                func = self._import_tool_function(py_file, func_name)
                loaded.append(func)
            except Exception:
                continue
        return loaded
