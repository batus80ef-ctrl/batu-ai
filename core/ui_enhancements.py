"""Gelişmiş koyu tema terminal arayüzü, telemetri ve /durum panosu bileşenleri."""

from __future__ import annotations

import ctypes
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from core.brain import Brain


@dataclass(frozen=True, slots=True)
class LoadedModelInfo:
    """Ollama RAM/VRAM üzerinde yüklü model bilgisi."""

    name: str
    size_gb: float
    vram_gb: float


@dataclass(frozen=True, slots=True)
class OllamaRuntimeStatus:
    """Ollama sunucusunun anlık çalışma durumu."""

    running: bool
    installed_models: list[str]
    loaded_models: list[LoadedModelInfo]
    error: str = ""


def _derive_ollama_root(openai_base_url: str) -> str:
    cleaned = openai_base_url.rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3]
    # Windows üzerinde localhost IPv6 gecikmesini önlemek için doğrudan 127.0.0.1 kullan
    return cleaned.replace("://localhost:", "://127.0.0.1:")


def _fetch_json(url: str, timeout: float = 2.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_ollama_runtime_info(
    ollama_openai_url: str,
    *,
    timeout: float = 2.0,
) -> OllamaRuntimeStatus:
    """Ollama /api/tags ve /api/ps uç noktalarından yüklü model ve RAM/VRAM bilgisi alır."""
    root = _derive_ollama_root(ollama_openai_url)
    try:
        tags_data = _fetch_json(f"{root}/api/tags", timeout=timeout)
        ps_data = _fetch_json(f"{root}/api/ps", timeout=timeout)
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
        return OllamaRuntimeStatus(
            running=False,
            installed_models=[],
            loaded_models=[],
            error=str(exc),
        )

    installed = [
        str(item.get("name", ""))
        for item in tags_data.get("models", [])
        if item.get("name")
    ]
    loaded: list[LoadedModelInfo] = []
    for item in ps_data.get("models", []):
        name = str(item.get("name") or item.get("model") or "-")
        size_gb = float(item.get("size", 0)) / (1024**3)
        vram_gb = float(item.get("size_vram", 0)) / (1024**3)
        loaded.append(
            LoadedModelInfo(name=name, size_gb=size_gb, vram_gb=vram_gb)
        )

    return OllamaRuntimeStatus(
        running=True,
        installed_models=installed,
        loaded_models=loaded,
    )


def get_process_ram_mb() -> float:
    """Mevcut Python sürecinin çalışma kümesi (RAM) kullanımını MB olarak döndürür."""
    if os.name == "nt":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return counters.WorkingSetSize / (1024**2)
        except Exception:
            pass
    return 0.0


def render_telemetry(
    console: Console,
    *,
    model: str,
    elapsed_s: float,
    memory_count: int,
    status: str = "OK",
) -> None:
    """Her yanıtın altında kompakt tek satırlık telemetri bilgisini gösterir."""
    line = Text()
    line.append("Model: ", style="dim")
    line.append(model, style="bold green")
    line.append(" | Süre: ", style="dim")
    line.append(f"{elapsed_s:.1f}s", style="cyan")
    line.append(" | Bellek: ", style="dim")
    line.append(f"{memory_count} kayıt", style="yellow")
    line.append(" | Durum: ", style="dim")
    line.append(
        status,
        style="bold green" if status == "OK" else "bold red",
    )
    console.print(line)


def render_status_dashboard(
    console: Console,
    *,
    brain: Brain,
    memory_count: int,
    doc_count: int,
    chunk_count: int,
) -> None:
    """/durum komutu için Ollama, model, RAM/VRAM, bellek ve araç özet tablosu basar."""
    ollama_info = get_ollama_runtime_info(brain.local_ollama_url)
    proc_ram_mb = get_process_ram_mb()

    mode_text = (
        "Bulut (Cloud / Gemini)"
        if brain.engine_mode == "cloud"
        else "Yerel (Offline / Ollama)"
    )
    ollama_state = (
        f"Aktif ({len(ollama_info.installed_models)} kurulu model)"
        if ollama_info.running
        else "Kapalı / Erişilemiyor"
    )

    if ollama_info.loaded_models:
        ram_vram_text = ", ".join(
            f"{m.name}: {m.size_gb:.2f} GB RAM / {m.vram_gb:.2f} GB VRAM"
            for m in ollama_info.loaded_models
        )
    elif ollama_info.running:
        ram_vram_text = "Şu anda RAM'de yüklü model yok (ilk istekte yüklenecek)"
    else:
        ram_vram_text = "-"

    tool_names = ", ".join(
        getattr(t, "__name__", str(t)) for t in brain.tools
    ) or "-"

    table = Table(
        title="Çekirdek v5 — Sistem Durum Özeti (/durum)",
        border_style="cyan",
        show_header=True,
    )
    table.add_column("Bileşen", style="bold cyan", no_wrap=True)
    table.add_column("Durum / Değer", style="white")

    table.add_row("Motor Modu", mode_text)
    table.add_row("Aktif Model", brain.active_model)
    table.add_row("Bulut Modeli (Yedekler)", f"{brain.model} ({', '.join(brain.fallback_models)})")
    table.add_row("Ollama Servisi", f"{ollama_state} @ {brain.local_ollama_url}")
    table.add_row("Model RAM / VRAM", ram_vram_text)
    if proc_ram_mb > 0:
        table.add_row("Uygulama RAM (Python)", f"{proc_ram_mb:.1f} MB")
    table.add_row("Semantik Bellek", f"{memory_count} kayıt (SQLite + JSON)")
    table.add_row("Yerel Bilgi Bankası (RAG)", f"{doc_count} belge, {chunk_count} parça")
    table.add_row(f"Aktif Araçlar ({len(brain.tools)})", tool_names)

    console.print(Panel(table, border_style="bright_black", padding=(0, 1)))
