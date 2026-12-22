"""Otonom ajan için güvenli araç (Function Calling) tanımları ve çalışma alanı koruması."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import config as _config
from config import PYTHON_EXEC_TIMEOUT, WORKSPACE_DIR

# Testlerde @patch("core.tools.DDGS") uyumluluğu + tembel yükleme için tutucu
DDGS: Any = None

_TR_DAYS: tuple[str, ...] = (
    "Pazartesi",
    "Salı",
    "Çarşamba",
    "Perşembe",
    "Cuma",
    "Cumartesi",
    "Pazar",
)

_MAX_OUTPUT_CHARS = 8000


@dataclass(frozen=True, slots=True)
class ToolInfo:
    """Kullanıcı arayüzünde araçları listelemek için üstveri."""

    name: str
    signature: str
    description: str


def ensure_workspace_dir(workspace_dir: Path | None = None) -> Path:
    """Güvenli çalışma alanı klasörünün var olmasını sağlar."""
    target = Path(workspace_dir) if workspace_dir else WORKSPACE_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def _resolve_workspace_path(
    filename: str,
    *,
    workspace_dir: Path | None = None,
) -> Path:
    """Verilen dosya adını yalnızca workspace/ içine çözümler; dışarı taşmayı engeller."""
    cleaned = (filename or "").strip()
    if not cleaned:
        raise ValueError("Dosya adı boş olamaz.")

    candidate = Path(cleaned)
    if candidate.is_absolute() or candidate.drive:
        raise ValueError(
            "Mutlak dosya yolları yasaktır; yalnızca 'workspace/' içi göreli yol kullanın."
        )

    ws_root = ensure_workspace_dir(workspace_dir)
    resolved = (ws_root / candidate).resolve()
    if resolved == ws_root or not resolved.is_relative_to(ws_root):
        raise ValueError(
            f"Güvenlik ihlali: '{filename}' çalışma alanı ('workspace/') dışına çıkıyor."
        )
    return resolved


def get_current_datetime() -> str:
    """Güncel yerel tarih, saat, saat dilimi ve gün bilgisini döndürür."""
    now = datetime.now().astimezone()
    day_name = _TR_DAYS[now.weekday()]
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%z')}), {day_name}"


def web_search(query: str, max_results: int = 5) -> str:
    """DuckDuckGo (ddgs) üzerinden internette güncel arama yapar; başlık, link ve özet döndürür."""
    if not getattr(_config, "ENABLE_WEB_SEARCH", True):
        return "Bilgi: Web arama özelliği yapılandırmada devre dışı (ENABLE_WEB_SEARCH=False)."
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return "Hata: Arama sorgusu boş olamaz."

    try:
        limit = max(1, min(int(max_results), 10))
    except (TypeError, ValueError):
        limit = 5

    ddgs_cls = DDGS
    if ddgs_cls is None:
        from ddgs import DDGS as ddgs_cls

    try:
        results = ddgs_cls().text(cleaned_query, max_results=limit)
    except Exception as exc:
        return f"Arama sırasında hata oluştu: {exc}"

    if not results:
        return f"'{cleaned_query}' için web sonucu bulunamadı."

    lines: list[str] = [f"'{cleaned_query}' için arama sonuçları:"]
    for idx, item in enumerate(results, start=1):
        title = str(item.get("title") or "Başlıksız").strip()
        href = str(item.get("href") or item.get("url") or "-").strip()
        body = " ".join(str(item.get("body") or item.get("snippet") or "").split())
        lines.append(f"{idx}. {title}\n   Link: {href}\n   Özet: {body}")
    return "\n".join(lines)


def execute_python(code: str) -> str:
    """Verilen Python kodunu izole bir alt süreçte (10 saniye zaman aşımı ile) çalıştırır ve çıktıyı döndürür."""
    if not (code or "").strip():
        return "Hata: Çalıştırılacak Python kodu boş olamaz."

    ws_root = ensure_workspace_dir()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ws_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PYTHON_EXEC_TIMEOUT,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return (
            f"Hata: Python kodu {PYTHON_EXEC_TIMEOUT} saniyelik zaman aşımını aştığı için sonlandırıldı."
        )
    except Exception as exc:
        return f"Hata: Alt süreç başlatılamadı: {exc}"

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()

    parts: list[str] = [f"Çıkış Kodu: {completed.returncode}"]
    if stdout:
        parts.append(f"STDOUT:\n{stdout}")
    if stderr:
        parts.append(f"STDERR:\n{stderr}")
    if not stdout and not stderr:
        parts.append("Çıktı üretilmedi.")

    output = "\n".join(parts)
    if len(output) > _MAX_OUTPUT_CHARS:
        return output[:_MAX_OUTPUT_CHARS] + "\n... [çıktı uzunluk sınırı nedeniyle kırpıldı]"
    return output


def write_workspace_file(filename: str, content: str) -> str:
    """Güvenli 'workspace/' klasörü içine yeni dosya yazar veya mevcut dosyayı günceller."""
    try:
        target = _resolve_workspace_path(filename)
    except ValueError as exc:
        return f"Hata: {exc}"

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        ws_root = ensure_workspace_dir()
        rel = target.relative_to(ws_root).as_posix()
        byte_count = target.stat().st_size
        return f"Başarılı: 'workspace/{rel}' dosyasına {byte_count} bayt yazıldı."
    except OSError as exc:
        return f"Hata: Dosya yazılamadı: {exc}"


def read_workspace_file(filename: str) -> str:
    """Güvenli 'workspace/' klasöründeki bir dosyanın içeriğini okur."""
    try:
        target = _resolve_workspace_path(filename)
    except ValueError as exc:
        return f"Hata: {exc}"

    if not target.exists():
        return f"Hata: 'workspace/' içinde '{filename}' bulunamadı."
    if not target.is_file():
        return f"Hata: '{filename}' bir dosya değil."

    try:
        return target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Hata: Dosya okunamadı: {exc}"


def list_workspace_files() -> str:
    """Güvenli 'workspace/' klasöründeki tüm dosyaları boyutlarıyla birlikte listeler."""
    ws_root = ensure_workspace_dir()
    files = sorted(
        (p for p in ws_root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(ws_root).as_posix(),
    )
    if not files:
        return "workspace/ klasörü şu anda boş."

    lines = ["workspace/ içindeki dosyalar:"]
    for file_path in files:
        rel = file_path.relative_to(ws_root).as_posix()
        size = file_path.stat().st_size
        lines.append(f"- {rel} ({size} bayt)")
    return "\n".join(lines)


def inspect_project(project_path: str = ".") -> str:
    """Yerel bir proje klasörünün ağaç yapısını, dil/satır metriklerini ve Git durumunu analiz eder."""
    from core.project_inspector import ProjectInspector, ProjectInspectorError

    inspector = ProjectInspector()
    try:
        report = inspector.inspect(project_path)
        return report.format_for_context(max_chars=2400)
    except ProjectInspectorError as exc:
        return f"Hata: {exc}"


def verify_python_code(code: str) -> str:
    """Verilen Python kodunu kum havuzunda çalıştırarak [Doğrulandı] veya hata çıktısı döndürür."""
    if not getattr(_config, "ENABLE_SANDBOX", True):
        return "Bilgi: Kum havuzu özelliği yapılandırmada devre dışı (ENABLE_SANDBOX=False)."
    from modules.sandbox_executor import SandboxExecutor

    sandbox = SandboxExecutor()
    heal_res = sandbox.execute_with_self_healing(code, fix_callback=None, max_repairs=0)
    return sandbox.format_verified_output(heal_res)


def list_running_processes(limit: int = 12) -> str:
    """Sistemde çalışan en yüksek RAM tüketen süreçleri ve bellek özetini listeler."""
    from modules.os_bridge import list_running_processes as _impl

    return _impl(limit=limit)


def open_project_location(target_path: str = ".") -> str:
    """Yalnızca izin verilen proje/çalışma klasörü içindeki bir yolu Windows'ta açar."""
    from modules.os_bridge import open_project_location as _impl

    return _impl(target_path=target_path)


DEFAULT_TOOLS: list[Callable[..., Any]] = [
    get_current_datetime,
    web_search,
    execute_python,
    write_workspace_file,
    read_workspace_file,
    list_workspace_files,
    inspect_project,
    verify_python_code,
    list_running_processes,
    open_project_location,
]


def get_tool_definitions(
    tools: list[Callable[..., Any]] | tuple[Callable[..., Any], ...] | None = None,
) -> list[ToolInfo]:
    """Kayıtlı ajan araçlarının ad, imza ve açıklamalarını döndürür."""
    target_tools = list(tools) if tools is not None else DEFAULT_TOOLS
    definitions: list[ToolInfo] = []
    for tool in target_tools:
        if not callable(tool):
            continue
        name = getattr(tool, "__name__", str(tool))
        try:
            sig = str(inspect.signature(tool))
        except (TypeError, ValueError):
            sig = "()"
        doc = inspect.getdoc(tool) or "Açıklama yok."
        first_line = doc.splitlines()[0].strip()
        definitions.append(
            ToolInfo(name=name, signature=f"{name}{sig}", description=first_line)
        )
    return definitions
