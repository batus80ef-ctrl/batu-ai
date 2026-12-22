"""Arka plan proje izleyici (/izle) ve uyku bellek/veri konsolidasyonu (/uyku)."""

from __future__ import annotations

import ast
import json
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.self_evolution import SelfEvolutionEngine

NotificationCallback = Callable[[str], None]

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "venv",
        ".venv",
        "__pycache__",
        "node_modules",
        "target",
        "build",
        "dist",
    }
)

_MARKER_RE = re.compile(r"\b(TODO|FIXME)\b.*", re.IGNORECASE)
_LARGE_LOG_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SleepReport:
    """/uyku konsolidasyonu sonucu."""

    before_experiences: int
    after_experiences: int
    optimized_rules: int
    auto_dataset_count: int


class DaemonMonitor:
    """Düşük CPU tüketimli arka plan dosya/hata izleyicisi ve /uyku yöneticisi."""

    def __init__(self, *, poll_interval: float = 3.0) -> None:
        self.poll_interval = max(0.5, poll_interval)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._watch_path: Path | None = None
        self._mtimes: dict[Path, int] = {}
        self._notifications: list[str] = []

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def watch_path(self) -> Path | None:
        with self._lock:
            return self._watch_path

    def _scan_files(self, root: Path) -> dict[Path, int]:
        snapshot: dict[Path, int] = {}
        for current_root, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS]
            for name in files:
                p = Path(current_root) / name
                if p.suffix.lower() in {".py", ".java", ".log"}:
                    try:
                        snapshot[p] = p.stat().st_mtime_ns
                    except OSError:
                        continue
        return snapshot

    @staticmethod
    def inspect_file(file_path: Path, root: Path) -> list[str]:
        """Tek bir dosyada Python sözdizimi hatası, TODO/FIXME veya büyük log boyutu arar."""
        try:
            rel = file_path.relative_to(root).as_posix()
        except ValueError:
            rel = file_path.name

        findings: list[str] = []
        suffix = file_path.suffix.lower()

        if suffix == ".log":
            try:
                size = file_path.stat().st_size
                if size >= _LARGE_LOG_BYTES:
                    findings.append(
                        f"[İzleyici] {rel}: Büyük log dosyası ({size / (1024**2):.1f} MB)."
                    )
            except OSError:
                pass
            return findings

        if suffix not in {".py", ".java"}:
            return findings

        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return findings

        if suffix == ".py":
            try:
                ast.parse(text, filename=str(file_path))
            except SyntaxError as exc:
                findings.append(
                    f"[İzleyici] {rel} (satır {exc.lineno}): Python sözdizimi hatası -> {exc.msg}"
                )

        for idx, line in enumerate(text.splitlines(), start=1):
            match = _MARKER_RE.search(line)
            if match:
                snippet = match.group(0).strip()[:70]
                findings.append(f"[İzleyici] {rel}:{idx} -> {snippet}")
                break

        return findings

    def _enqueue(
        self,
        message: str,
        on_notify: NotificationCallback | None = None,
    ) -> None:
        with self._lock:
            self._notifications.append(message)
        if on_notify is not None:
            on_notify(message)

    def drain_notifications(self) -> list[str]:
        """Birikmiş tek satırlık izleyici bildirimlerini döndürür ve temizler."""
        with self._lock:
            items = list(self._notifications)
            self._notifications.clear()
            return items

    def start_watching(
        self,
        project_path: str | Path = ".",
        *,
        on_notify: NotificationCallback | None = None,
    ) -> Path:
        """Belirtilen proje klasörünü arka planda izlemeye başlar."""
        target = Path(project_path).expanduser().resolve()
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"İzlenecek klasör bulunamadı: '{project_path}'")

        self.stop_watching()

        with self._lock:
            self._watch_path = target
            self._mtimes = self._scan_files(target)
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.wait(self.poll_interval):
                    current = self._scan_files(target)
                    with self._lock:
                        prev = self._mtimes
                        self._mtimes = current
                    for path, mtime in current.items():
                        if path not in prev or prev[path] != mtime:
                            for msg in self.inspect_file(path, target):
                                self._enqueue(msg, on_notify)

            self._thread = threading.Thread(
                target=_loop,
                name="project-daemon-monitor",
                daemon=True,
            )
            self._thread.start()
            return target

    def stop_watching(self) -> bool:
        """Aktif arka plan izleyicisini güvenli biçimde durdurur."""
        with self._lock:
            if self._thread is None:
                return False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
            self._watch_path = None
        thread.join(timeout=2.0)
        return True

    @staticmethod
    def run_sleep_consolidation(
        evolution: SelfEvolutionEngine,
    ) -> SleepReport:
        """/uyku komutu: deneyim havuzunu temizler, kuralları optimize eder ve veri setini hazırlar."""
        experiences = evolution.load_experiences()
        before_count = len(experiences)

        # Tekrarlayan deneyimleri ayıklayıp yüksek önceliklileri koru
        deduped: dict[str, Any] = {}
        for exp in sorted(
            experiences, key=lambda e: (e.priority, e.timestamp), reverse=True
        ):
            key = f"{evolution._normalize(exp.prompt)}||{evolution._normalize(exp.verified_solution)}"
            if key not in deduped:
                deduped[key] = exp

        kept = list(deduped.values())
        serialized = "\n".join(
            json.dumps(
                {
                    "timestamp": e.timestamp,
                    "task_type": e.task_type,
                    "prompt": e.prompt,
                    "flawed_attempt": e.flawed_attempt,
                    "error_or_critique": e.error_or_critique,
                    "verified_solution": e.verified_solution,
                    "priority": e.priority,
                },
                ensure_ascii=False,
            )
            for e in kept
        )
        if serialized:
            serialized += "\n"
        evolution._atomic_write_text(evolution.experience_file, serialized)

        # Kuralları yeniden çıkar / optimize et
        rules = evolution.extract_and_update_rules()

        # Otomatik veri setini kalite filtresinden geçir
        valid_auto = [
            item
            for item in evolution.load_auto_dataset()
            if evolution.passes_quality_filter(item["instruction"], item["output"])
        ]
        auto_text = (
            "\n".join(
                json.dumps(item, ensure_ascii=False)
                for item in valid_auto
            )
            + ("\n" if valid_auto else "")
        )
        evolution._atomic_write_text(evolution.auto_dataset_file, auto_text)

        return SleepReport(
            before_experiences=before_count,
            after_experiences=len(kept),
            optimized_rules=len(rules),
            auto_dataset_count=len(valid_auto),
        )
