"""Yerel proje ağacı, dil dağılımı, satır sayısı ve Git durumu analiz aracı."""

from __future__ import annotations

import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "venv",
        ".venv",
        "env",
        "__pycache__",
        "node_modules",
        "target",
        "build",
        "dist",
        ".idea",
        ".vscode",
        ".pytest_cache",
        ".mypy_cache",
    }
)

_EXT_TO_LANG: dict[str, str] = {
    ".py": "Python",
    ".java": "Java",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C/C++ Header",
    ".h": "C/C++ Header",
    ".c": "C",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".md": "Markdown",
    ".json": "JSON",
    ".jsonl": "JSONL",
    ".yml": "YAML",
    ".yaml": "YAML",
    ".toml": "TOML",
    ".sql": "SQL",
    ".html": "HTML",
    ".css": "CSS",
    ".bat": "Batch",
    ".ps1": "PowerShell",
    ".sh": "Shell",
}

_TEXT_EXTENSIONS: frozenset[str] = frozenset(_EXT_TO_LANG) | {".txt", ".xml", ".gradle", ".cmake"}


class ProjectInspectorError(Exception):
    """Proje inceleme sırasında oluşan hata."""


@dataclass(frozen=True, slots=True)
class LanguageStat:
    """Dil bazlı dosya ve satır sayısı istatistiği."""

    language: str
    file_count: int
    line_count: int
    total_bytes: int


@dataclass(frozen=True, slots=True)
class ProjectReport:
    """Analiz edilen projenin özet raporu."""

    root_path: Path
    total_files: int
    total_bytes: int
    total_lines: int
    tree_lines: list[str]
    languages: list[LanguageStat]
    git_status: str
    git_diff_stat: str
    key_files_preview: dict[str, str]

    def format_for_context(self, *, max_chars: int = 1800) -> str:
        """Model bağlam penceresine sığacak yoğunlukta proje özeti üretir."""
        parts: list[str] = [
            f"## Proje Analiz Bağlamı: {self.root_path.name} ({self.root_path})",
            f"Toplam Dosya: {self.total_files} | Toplam Satır: {self.total_lines} | Boyut: {self.total_bytes / 1024:.1f} KB",
        ]
        if self.languages:
            lang_summary = ", ".join(
                f"{item.language}: {item.file_count} dosya / {item.line_count} satır"
                for item in self.languages[:6]
            )
            parts.append(f"Dil Dağılımı: {lang_summary}")

        if self.tree_lines:
            parts.append("Dizin Ağacı:\n" + "\n".join(self.tree_lines[:35]))

        if self.git_status:
            parts.append(f"Git Status:\n{self.git_status[:400]}")
        if self.git_diff_stat:
            parts.append(f"Git Diff Stat:\n{self.git_diff_stat[:300]}")

        for fname, preview in self.key_files_preview.items():
            parts.append(f"Önemli Dosya ({fname}):\n{preview[:350]}")

        joined = "\n\n".join(parts)
        if len(joined) > max_chars:
            return joined[:max_chars].rstrip() + "\n... [proje bağlamı kırpıldı]"
        return joined


class ProjectInspector:
    """Yerel proje klasörlerini okuyup yapısal, Git ve metrik özeti çıkarır."""

    @staticmethod
    def _run_git(root: Path, args: list[str]) -> str:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if proc.returncode != 0:
                return ""
            return (proc.stdout or "").strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""

    @staticmethod
    def _count_lines(file_path: Path) -> int:
        try:
            with file_path.open("r", encoding="utf-8", errors="replace") as handle:
                return sum(1 for _ in handle)
        except OSError:
            return 0

    def inspect(
        self,
        project_path: str | Path = ".",
        *,
        max_tree_entries: int = 60,
    ) -> ProjectReport:
        """Belirtilen yerel proje klasörünü tarar ve kapsamlı özet döndürür."""
        root = Path(project_path).expanduser().resolve()
        if not root.exists():
            raise ProjectInspectorError(f"Proje yolu bulunamadı: '{project_path}'")
        if not root.is_dir():
            raise ProjectInspectorError(f"Belirtilen yol bir klasör değil: '{project_path}'")

        collected_files: list[Path] = []
        tree_lines: list[str] = []

        def _walk(current: Path, depth: int) -> None:
            try:
                entries = sorted(
                    current.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError:
                return

            for entry in entries:
                if entry.name in _IGNORED_DIRS:
                    continue
                if entry.is_dir():
                    if len(tree_lines) < max_tree_entries:
                        tree_lines.append(f"{'  ' * depth}{entry.name}/")
                    _walk(entry, depth + 1)
                elif entry.is_file():
                    collected_files.append(entry)
                    if len(tree_lines) < max_tree_entries:
                        size_kb = entry.stat().st_size / 1024.0
                        tree_lines.append(
                            f"{'  ' * depth}{entry.name} ({size_kb:.1f} KB)"
                        )

        _walk(root, 0)

        lang_files: Counter[str] = Counter()
        lang_lines: Counter[str] = Counter()
        lang_bytes: Counter[str] = Counter()
        total_bytes = 0
        total_lines = 0

        for file_path in collected_files:
            try:
                size = file_path.stat().st_size
            except OSError:
                size = 0
            total_bytes += size
            suffix = file_path.suffix.lower()
            lang = _EXT_TO_LANG.get(suffix, suffix.lstrip(".").upper() or "Diğer")

            lines = 0
            if suffix in _TEXT_EXTENSIONS or file_path.name in {"Makefile", "Dockerfile", "Modelfile"}:
                if size <= 1_500_000:
                    lines = self._count_lines(file_path)
            total_lines += lines
            lang_files[lang] += 1
            lang_lines[lang] += lines
            lang_bytes[lang] += size

        languages = [
            LanguageStat(
                language=lang,
                file_count=lang_files[lang],
                line_count=lang_lines[lang],
                total_bytes=lang_bytes[lang],
            )
            for lang, _ in lang_lines.most_common()
        ]

        git_status = ""
        git_diff_stat = ""
        if (root / ".git").exists():
            git_status = self._run_git(root, ["status", "--short"]) or "Temiz çalışma ağacı (değişiklik yok)."
            git_diff_stat = self._run_git(root, ["diff", "--stat"])

        previews: dict[str, str] = {}
        for candidate_name in (
            "README.md",
            "requirements.txt",
            "pom.xml",
            "CMakeLists.txt",
            "package.json",
            "config.py",
        ):
            cand_path = root / candidate_name
            if cand_path.is_file():
                try:
                    previews[candidate_name] = cand_path.read_text(
                        encoding="utf-8", errors="replace"
                    )[:600]
                except OSError:
                    pass
            if len(previews) >= 3:
                break

        return ProjectReport(
            root_path=root,
            total_files=len(collected_files),
            total_bytes=total_bytes,
            total_lines=total_lines,
            tree_lines=tree_lines,
            languages=languages,
            git_status=git_status,
            git_diff_stat=git_diff_stat,
            key_files_preview=previews,
        )
