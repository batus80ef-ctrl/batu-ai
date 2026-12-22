"""Windows işletim sistemi entegrasyonu: canlı klasör indeksleme, pano okuma ve sistem araçları."""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import psutil
import pyperclip
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from config import BASE_DIR, LEARNING_EVENTS_FILE, WATCHED_PROJECT_DIRS, WORKSPACE_DIR
from modules.web_researcher import append_learning_event

if TYPE_CHECKING:
    from core.memory_graph import MemoryGraph
    from core.self_evolution import SelfEvolutionEngine

StatusCallback = Callable[[str], None]

_WATCHED_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".java", ".cpp", ".cc", ".h", ".hpp", ".md", ".txt"}
)
_IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "build",
        "__pycache__",
        "venv",
        ".venv",
        "dist",
        "target",
        ".idea",
        ".pytest_cache",
        ".mypy_cache",
    }
)
_SYMBOL_RE = re.compile(r"^\s*(?:def|class|public\s+class|interface|#|//)\s*(.+)$")
_MAX_INDEX_FILE_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class LearnNowResult:
    """/ogren komutu sonucu."""

    fact: str
    rule_saved: bool
    memory_saved: bool


def read_clipboard_text(*, max_chars: int = 6000) -> str:
    """Windows panosundaki (clipboard) son metni/kodu güvenli biçimde okur."""
    try:
        raw = pyperclip.paste()
    except Exception as exc:
        raise RuntimeError(f"Pano okunamadı: {exc}") from exc
    cleaned = (raw or "").strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n...[pano içeriği kısaltıldı]..."
    return cleaned


def list_running_processes(limit: int = 12) -> str:
    """Sistemde çalışan en yüksek RAM tüketen süreçleri ve bellek özetini listeler."""
    safe_limit = max(1, min(int(limit), 30))
    procs: list[tuple[float, int, str]] = []
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            info = proc.info
            mem = info.get("memory_info")
            rss_mb = (float(mem.rss) / (1024 * 1024)) if mem else 0.0
            procs.append(
                (rss_mb, int(info.get("pid") or 0), str(info.get("name") or "?"))
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    procs.sort(key=lambda item: item[0], reverse=True)
    vm = psutil.virtual_memory()
    lines = [
        f"Sistem RAM: {vm.used / (1024**3):.2f} / {vm.total / (1024**3):.2f} GB (%{vm.percent:.1f})",
        f"En yüksek bellek kullanan ilk {safe_limit} süreç:",
    ]
    for rss_mb, pid, name in procs[:safe_limit]:
        lines.append(f"- {name} (PID {pid}): {rss_mb:.1f} MB")
    return "\n".join(lines)


def open_project_location(
    target_path: str = ".",
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> str:
    """Yalnızca izin verilen proje/çalışma klasörü içindeki bir yolu Windows'ta açar."""
    roots = [
        Path(p).resolve()
        for p in (allowed_roots or [BASE_DIR, WORKSPACE_DIR, *WATCHED_PROJECT_DIRS])
    ]
    candidate = Path(target_path.strip() or ".")
    if not candidate.is_absolute():
        candidate = (BASE_DIR / candidate).resolve()
    else:
        candidate = candidate.resolve()

    is_allowed = any(
        candidate == root or root in candidate.parents for root in roots
    )
    if not is_allowed:
        return (
            "Güvenlik engeli: Yalnızca proje ve izin verilen çalışma klasörleri açılabilir."
        )
    if not candidate.exists():
        return f"Hata: Yol bulunamadı ({candidate})."

    try:
        if hasattr(os, "startfile"):
            os.startfile(str(candidate))  # type: ignore[attr-defined]
        return f"Açıldı: {candidate}"
    except OSError as exc:
        return f"Açılamadı: {exc}"


class _ProjectFileEventHandler(FileSystemEventHandler):
    """Watchdog olaylarını filtreleyip OSBridge indeksleyicisine iletir."""

    def __init__(self, owner: "OSBridge") -> None:
        self.owner = owner

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.owner.index_file_path(Path(event.src_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.owner.index_file_path(Path(event.src_path))


class OSBridge:
    """Canlı klasör indeksleme (watchdog), pano analizi (/pano) ve anlık öğrenme (/ogren)."""

    def __init__(
        self,
        *,
        memory_graph: MemoryGraph | None = None,
        evolution_engine: SelfEvolutionEngine | None = None,
        watched_dirs: Sequence[Path | str] = WATCHED_PROJECT_DIRS,
        learning_events_file: Path | str = LEARNING_EVENTS_FILE,
        debounce_seconds: float = 2.0,
    ) -> None:
        self.memory_graph = memory_graph
        self.evolution_engine = evolution_engine
        self.watched_dirs: list[Path] = [Path(p) for p in watched_dirs]
        self.learning_events_file = Path(learning_events_file)
        self.debounce_seconds = max(0.2, debounce_seconds)

        self._lock = threading.RLock()
        self._observer: Observer | None = None
        self._last_indexed: dict[Path, float] = {}
        self.is_watching = False

    @staticmethod
    def should_ignore_path(path: Path) -> bool:
        """node_modules, .git, build, __pycache__ vb. dizinleri veya desteklenmeyen uzantıları eler."""
        if path.suffix.lower() not in _WATCHED_EXTENSIONS:
            return True
        return any(part in _IGNORED_DIR_NAMES for part in path.parts)

    @staticmethod
    def summarize_file(path: Path) -> str:
        """Dosyadan bellek indeksine uygun kısa ve anlamlı özet üretir."""
        content = path.read_text(encoding="utf-8", errors="replace")
        symbols: list[str] = []
        preview_lines: list[str] = []
        for raw_line in content.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if len(preview_lines) < 4:
                preview_lines.append(stripped[:100])
            if _SYMBOL_RE.match(stripped) and len(symbols) < 5:
                symbols.append(stripped[:80])
        line_count = len(content.splitlines())
        head = " | ".join(symbols or preview_lines)
        return f"Dosya indeksi ({path.name}, {line_count} satır): {head}"[:280]

    def index_file_path(self, path: Path) -> bool:
        """Uygun bir kaynak/belge dosyasını memory_graph ve öğrenme günlüğüne indeksler."""
        resolved = Path(path).resolve()
        if self.should_ignore_path(resolved) or not resolved.is_file():
            return False
        try:
            if resolved.stat().st_size > _MAX_INDEX_FILE_BYTES:
                return False
        except OSError:
            return False

        now = time.monotonic()
        with self._lock:
            prev = self._last_indexed.get(resolved, 0.0)
            if now - prev < self.debounce_seconds:
                return False
            self._last_indexed[resolved] = now

        try:
            summary = self.summarize_file(resolved)
        except OSError:
            return False

        try:
            rel_label = resolved.relative_to(BASE_DIR).as_posix()
        except ValueError:
            rel_label = str(resolved)

        fact_text = f"[Dosya] {rel_label} — {summary}"
        if self.memory_graph is not None:
            self.memory_graph.add_memory(
                fact_text, category="dosya_indeks", weight=1.1
            )
        append_learning_event(
            kind="file",
            title=resolved.name,
            detail=summary,
            source=rel_label,
            events_file=self.learning_events_file,
        )
        return True

    def start_watching(self) -> list[Path]:
        """Tanımlı proje klasörleri üzerinde arka plan watchdog gözlemcisini başlatır."""
        with self._lock:
            if self.is_watching:
                return [p for p in self.watched_dirs if p.exists()]

            observer = Observer()
            handler = _ProjectFileEventHandler(self)
            active_roots: list[Path] = []
            for raw_dir in self.watched_dirs:
                raw_dir.mkdir(parents=True, exist_ok=True)
                resolved = raw_dir.resolve()
                observer.schedule(handler, str(resolved), recursive=True)
                active_roots.append(resolved)

            observer.daemon = True
            observer.start()
            self._observer = observer
            self.is_watching = True
            return active_roots

    def stop_watching(self) -> None:
        """Arka plan watchdog gözlemcisini güvenli şekilde durdurur."""
        with self._lock:
            observer = self._observer
            self._observer = None
            self.is_watching = False
        if observer is not None:
            observer.stop()
            observer.join(timeout=2.0)

    def learn_now(self, text: str) -> LearnNowResult:
        """/ogren <bilgi>: kural/tercihi anında memory_graph ve learned_rules.json içine kaydeder."""
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            raise ValueError("Öğrenilecek bilgi metni boş olamaz.")

        mem_ok = False
        if self.memory_graph is not None:
            rec = self.memory_graph.add_memory(
                cleaned, category="ogrenilen_bilgi", weight=1.5
            )
            mem_ok = rec is not None

        rule_ok = False
        if self.evolution_engine is not None:
            added = self.evolution_engine.add_rule(cleaned, category="tercih")
            rule_ok = added is not None

        append_learning_event(
            kind="rule",
            title="Kalıcı Kural / Bilgi (/ogren)",
            detail=cleaned,
            source="kullanici",
            events_file=self.learning_events_file,
        )
        return LearnNowResult(
            fact=cleaned,
            rule_saved=rule_ok,
            memory_saved=mem_ok,
        )
