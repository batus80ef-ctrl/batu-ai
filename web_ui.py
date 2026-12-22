"""Batu-AI Komuta Merkezi Web Arayüzü (FastAPI + SSE Streaming Backend)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR, DATA_DIR, KNOWLEDGE_BASE_DIR, Settings
from core import (
    DEFAULT_TOOLS,
    Brain,
    BrainConfigurationError,
    BrainError,
    KnowledgeBase,
    LongTermMemory,
    MemoryGraph,
    MemoryManager,
    SessionNotFoundError,
    get_ollama_runtime_info,
    get_process_ram_mb,
    get_tool_definitions,
)

try:
    import psutil
except ImportError:  # pragma: no cover - opsiyonel fallback
    psutil = None  # type: ignore[assignment]

STATIC_DIR = BASE_DIR / "static"
WEB_UPLOADS_DIR = DATA_DIR / "web_uploads"
ALLOWED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".java",
        ".cpp",
        ".cc",
        ".cxx",
        ".h",
        ".hpp",
        ".c",
        ".txt",
        ".md",
        ".pdf",
        ".json",
        ".jsonl",
        ".js",
        ".ts",
        ".html",
        ".css",
        ".yaml",
        ".yml",
        ".toml",
        ".sql",
    }
)
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_UPLOAD_CHARS = 18000


class ChatStreamRequest(BaseModel):
    """SSE sohbet isteği gövdesi."""

    prompt: str = Field(..., min_length=1)
    mode: str = "auto"  # auto | chat | deep | council
    session_id: str | None = None
    file_ids: list[str] = Field(default_factory=list)


class ModeSwitchRequest(BaseModel):
    """Motor modu değiştirme isteği."""

    mode: str


class MemoryAddRequest(BaseModel):
    """Yeni kalıcı bellek kaydı ekleme isteği."""

    fact: str = Field(..., min_length=1)
    category: str = "genel"


class FeedbackRequest(BaseModel):
    """Kullanıcı onay (/begen) veya düzeltme (/duzelt) isteği."""

    action: str  # approve | correct
    prompt: str
    response: str
    correction: str = ""


class ActionRequest(BaseModel):
    """Hızlı eylem (/benchmark, /evrim, /proje, /uyku) isteği."""

    path: str = "."
    model: str | None = None


class WebAppContainer:
    """Web sunucusunun paylaştığı çekirdek bileşenleri ve durumu yönetir."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.lock = threading.RLock()
        self.settings = settings or Settings.from_env()
        self.startup_warnings: list[str] = []

        self.memory_manager = MemoryManager(self.settings.sessions_dir)
        self.long_term_memory = LongTermMemory(
            api_key=self.settings.api_key,
            memory_file=self.settings.long_term_memory_file,
            extractor_model=self.settings.memory_extractor_model,
            fallback_models=self.settings.fallback_models,
            retry_base_delay=self.settings.retry_base_delay,
        )
        self.memory_graph = MemoryGraph(
            db_file=self.settings.memory_graph_db_file,
            long_term_memory=self.long_term_memory,
            json_memory_file=self.settings.long_term_memory_file,
        )
        self.knowledge_base = KnowledgeBase(
            api_key=self.settings.api_key,
            knowledge_dir=self.settings.knowledge_base_dir,
            vector_store_file=self.settings.vector_store_file,
            embedding_model=self.settings.embedding_model,
            retry_base_delay=self.settings.retry_base_delay,
        )

        # Ağır modüller yalnızca ilk ihtiyaç anında yüklenir (Lazy Loading)
        self._evolution: Any = None
        self._sandbox: Any = None
        self._inspector: Any = None
        self._benchmark: Any = None
        self._reasoning: Any = None
        self._council: Any = None
        self._tool_synthesizer: Any = None
        self._web_researcher: Any = None
        self._os_bridge: Any = None

        self.brain = self._init_brain()
        if self.settings.enable_watchdog:
            try:
                self.os_bridge.start_watching()
            except Exception as exc:
                self.startup_warnings.append(f"Klasör izleyici uyarısı: {exc}")

        self.current_session_id = self.memory_manager.create_session_id()
        self.staged_files: dict[str, dict[str, Any]] = {}
        self.last_tokens_per_sec: float = 0.0
        self.avg_tokens_per_sec: float = 0.0
        self._tps_samples: list[float] = []

        # İlk psutil CPU örneklemesini ısıt
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass

    @property
    def evolution(self) -> Any:
        if self._evolution is None:
            from modules.self_evolution import SelfEvolutionEngine

            self._evolution = SelfEvolutionEngine(
                experience_file=self.settings.experience_buffer_file,
                rules_file=self.settings.learned_rules_file,
                auto_dataset_file=self.settings.auto_dataset_file,
                modelfile_path=self.settings.modelfile_path,
                modelfile_backup_path=self.settings.modelfile_backup_path,
                local_ollama_url=self.settings.local_ollama_url,
                target_model_name=self.settings.local_model_name,
            )
        return self._evolution

    @property
    def sandbox(self) -> Any:
        if self._sandbox is None:
            from modules.sandbox_executor import SandboxExecutor

            self._sandbox = SandboxExecutor(
                workspace_dir=self.settings.workspace_dir,
                evolution_engine=self.evolution if self.settings.enable_evolution else None,
            )
        return self._sandbox

    @property
    def inspector(self) -> Any:
        if self._inspector is None:
            from core.project_inspector import ProjectInspector

            self._inspector = ProjectInspector()
        return self._inspector

    @property
    def benchmark(self) -> Any:
        if self._benchmark is None:
            from core.benchmark_suite import BenchmarkSuite

            self._benchmark = BenchmarkSuite(
                history_file=self.settings.benchmark_history_file,
                local_ollama_url=self.settings.local_ollama_url,
                model_name=self.settings.local_model_name,
            )
        return self._benchmark

    @property
    def reasoning(self) -> Any:
        if self._reasoning is None:
            from modules.reasoning_engine import ReasoningEngine

            self._reasoning = ReasoningEngine(
                self.brain,
                sandbox=self.sandbox if self.settings.enable_sandbox else None,
            )
        return self._reasoning

    @property
    def council(self) -> Any:
        if self._council is None:
            from modules.council_mode import CouncilMode

            self._council = CouncilMode(self.brain)
        return self._council

    @property
    def tool_synthesizer(self) -> Any:
        if self._tool_synthesizer is None:
            from core.tool_synthesizer import ToolSynthesizer

            self._tool_synthesizer = ToolSynthesizer(
                brain=self.brain,
                sandbox=self.sandbox,
                dynamic_tools_dir=self.settings.dynamic_tools_dir,
            )
        return self._tool_synthesizer

    @property
    def web_researcher(self) -> Any:
        if self._web_researcher is None:
            from modules.web_researcher import WebResearcher

            self._web_researcher = WebResearcher(
                brain=self.brain,
                memory_graph=self.memory_graph,
                evolution_engine=self.evolution if self.settings.enable_evolution else None,
                learning_events_file=self.settings.learning_events_file,
            )
            self.brain.web_researcher = self._web_researcher
        return self._web_researcher

    @property
    def os_bridge(self) -> Any:
        if self._os_bridge is None:
            from modules.os_bridge import OSBridge

            self._os_bridge = OSBridge(
                memory_graph=self.memory_graph,
                evolution_engine=self.evolution if self.settings.enable_evolution else None,
                watched_dirs=self.settings.watched_project_dirs,
                learning_events_file=self.settings.learning_events_file,
            )
        return self._os_bridge

    def _init_brain(self) -> Brain:
        try:
            return Brain.from_settings(
                self.settings,
                tools=DEFAULT_TOOLS,
                long_term_memory=self.long_term_memory,
                memory_graph=self.memory_graph,
                knowledge_base=self.knowledge_base,
            )
        except BrainConfigurationError as exc:
            self.startup_warnings.append(
                f"{exc} Yerel (local) moda otomatik geçildi."
            )
            fallback_settings = Settings(
                api_key=self.settings.api_key,
                engine_mode="local",
                local_ollama_url=self.settings.local_ollama_url,
                local_model_name=self.settings.local_model_name,
                local_keep_alive=self.settings.local_keep_alive,
                local_max_memory_chars=self.settings.local_max_memory_chars,
                local_max_rag_chars=self.settings.local_max_rag_chars,
                local_max_history_turns=self.settings.local_max_history_turns,
                model=self.settings.model,
                fallback_models=list(self.settings.fallback_models),
                memory_extractor_model=self.settings.memory_extractor_model,
                embedding_model=self.settings.embedding_model,
                temperature=self.settings.temperature,
                system_instruction=self.settings.system_instruction,
                local_system_instruction=self.settings.local_system_instruction,
                sessions_dir=self.settings.sessions_dir,
                long_term_memory_file=self.settings.long_term_memory_file,
                memory_graph_db_file=self.settings.memory_graph_db_file,
                experience_buffer_file=self.settings.experience_buffer_file,
                learned_rules_file=self.settings.learned_rules_file,
                auto_dataset_file=self.settings.auto_dataset_file,
                modelfile_path=self.settings.modelfile_path,
                modelfile_backup_path=self.settings.modelfile_backup_path,
                knowledge_base_dir=self.settings.knowledge_base_dir,
                vector_store_file=self.settings.vector_store_file,
                workspace_dir=self.settings.workspace_dir,
                dynamic_tools_dir=self.settings.dynamic_tools_dir,
                reports_dir=self.settings.reports_dir,
                benchmark_history_file=self.settings.benchmark_history_file,
                learning_events_file=self.settings.learning_events_file,
                watched_project_dirs=list(self.settings.watched_project_dirs),
                max_retries=self.settings.max_retries,
                retry_base_delay=self.settings.retry_base_delay,
                max_tool_steps=self.settings.max_tool_steps,
                enable_web_search=self.settings.enable_web_search,
                enable_sandbox=self.settings.enable_sandbox,
                enable_watchdog=self.settings.enable_watchdog,
                enable_reasoning=self.settings.enable_reasoning,
                enable_council=self.settings.enable_council,
                enable_evolution=self.settings.enable_evolution,
                enable_smart_routing=self.settings.enable_smart_routing,
            )
            self.settings = fallback_settings
            return Brain.from_settings(
                fallback_settings,
                tools=DEFAULT_TOOLS,
                long_term_memory=self.long_term_memory,
                memory_graph=self.memory_graph,
                knowledge_base=self.knowledge_base,
            )

    def record_tps(self, tps: float) -> None:
        if tps <= 0:
            return
        with self.lock:
            self.last_tokens_per_sec = round(tps, 1)
            self._tps_samples.append(tps)
            if len(self._tps_samples) > 20:
                self._tps_samples = self._tps_samples[-20:]
            self.avg_tokens_per_sec = round(
                sum(self._tps_samples) / len(self._tps_samples), 1
            )

    def save_current_session(self, session_id: str | None = None) -> str:
        with self.lock:
            target_id = session_id or self.current_session_id
            history = self.brain.get_history(curated=True)
            if history:
                self.memory_manager.save_session(
                    target_id,
                    history,
                    model=self.brain.last_used_model,
                )
            return target_id

    def _read_recent_learnings_fast(self, limit: int = 12) -> list[dict[str, str]]:
        target = self.settings.learning_events_file
        if not target.exists():
            return []
        records: list[dict[str, str]] = []
        try:
            for raw in target.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = raw.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict) and obj.get("title"):
                    records.append(
                        {
                            "timestamp": str(obj.get("timestamp", "")),
                            "kind": str(obj.get("kind", "genel")),
                            "title": str(obj.get("title", "")),
                            "detail": str(obj.get("detail", "")),
                            "source": str(obj.get("source", "")),
                        }
                    )
        except Exception:
            return []
        return list(reversed(records[-max(1, limit) :]))

    def _read_rules_count_fast(self) -> int:
        if self._evolution is not None:
            return len(self._evolution.load_rules())
        if not self.settings.learned_rules_file.exists():
            return 0
        try:
            raw = json.loads(self.settings.learned_rules_file.read_text(encoding="utf-8"))
            return len(raw.get("rules", []))
        except Exception:
            return 0

    def build_status_payload(self) -> dict[str, Any]:
        if self.brain.is_local_port_open(timeout=0.12):
            ollama = get_ollama_runtime_info(self.settings.local_ollama_url, timeout=0.6)
        else:
            from core.ui_enhancements import OllamaRuntimeStatus

            ollama = OllamaRuntimeStatus(
                running=False, installed_models=[], loaded_models=[], error="offline"
            )
        cpu_percent = 0.0
        ram_percent = 0.0
        ram_used_gb = 0.0
        ram_total_gb = 0.0
        process_ram_mb = round(get_process_ram_mb(), 1)

        if psutil is not None:
            try:
                cpu_percent = round(float(psutil.cpu_percent(interval=None)), 1)
                vm = psutil.virtual_memory()
                ram_percent = round(float(vm.percent), 1)
                ram_used_gb = round(float(vm.used) / (1024**3), 2)
                ram_total_gb = round(float(vm.total) / (1024**3), 2)
                process_ram_mb = round(
                    float(psutil.Process(os.getpid()).memory_info().rss) / (1024**2), 1
                )
            except Exception:
                pass

        try:
            memories = self.memory_graph.list_memories()
            memory_count = len(memories)
        except Exception:
            memory_count = 0

        rules_count = self._read_rules_count_fast()

        try:
            docs = self.knowledge_base.list_documents()
            docs_count = len(docs)
        except Exception:
            docs_count = 0

        tools = [
            {
                "name": info.name,
                "signature": info.signature,
                "description": info.description,
            }
            for info in get_tool_definitions(self.brain.tools)
        ]

        recent_learnings = self._read_recent_learnings_fast(limit=12)

        return {
            "ok": True,
            "engine_mode": self.brain.engine_mode,
            "active_model": self.brain.active_model,
            "last_used_model": self.brain.last_used_model,
            "current_session_id": self.current_session_id,
            "ollama": {
                "running": ollama.running,
                "installed_models": ollama.installed_models,
                "loaded_models": [
                    {
                        "name": m.name,
                        "size_gb": round(m.size_gb, 2),
                        "vram_gb": round(m.vram_gb, 2),
                    }
                    for m in ollama.loaded_models
                ],
                "error": ollama.error,
            },
            "system": {
                "cpu_percent": cpu_percent,
                "ram_percent": ram_percent,
                "ram_used_gb": ram_used_gb,
                "ram_total_gb": ram_total_gb,
                "process_ram_mb": process_ram_mb,
                "psutil_available": psutil is not None,
            },
            "telemetry": {
                "last_tokens_per_sec": self.last_tokens_per_sec,
                "avg_tokens_per_sec": self.avg_tokens_per_sec,
                "memory_count": memory_count,
                "rules_count": rules_count,
                "docs_count": docs_count,
                "tools_count": len(tools),
                "watching_dirs": bool(self._os_bridge and self._os_bridge.is_watching),
            },
            "tools": tools,
            "recent_learnings": recent_learnings,
            "warnings": self.startup_warnings,
        }

    def close(self) -> None:
        if self._os_bridge is not None:
            try:
                self._os_bridge.stop_watching()
            except Exception:
                pass
        try:
            self.long_term_memory.wait_for_pending(timeout=1.5)
        except Exception:
            pass
        try:
            self.memory_graph.close()
        except Exception:
            pass


_container_lock = threading.Lock()
_container_instance: WebAppContainer | None = None


def get_container() -> WebAppContainer:
    global _container_instance
    if _container_instance is None:
        with _container_lock:
            if _container_instance is None:
                _container_instance = WebAppContainer()
    return _container_instance


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    get_container()
    yield
    if _container_instance is not None:
        _container_instance.close()


app = FastAPI(
    title="Batu-AI Komuta Merkezi",
    version="6.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _classify_deep_stage(status_msg: str) -> str:
    lowered = status_msg.casefold()
    if "planlan" in lowered or "faz 1" in lowered:
        return "plan"
    if "kum havuzu" in lowered or "onarı" in lowered or "doğrulama]" in lowered:
        if "yanıt" in lowered:
            return "critic"
        return "sandbox"
    if "eleştir" in lowered or "critic" in lowered or "yanıt]" in lowered:
        return "critic"
    return "progress"


def _extract_uploaded_text(path: Path, ext: str) -> str:
    if ext == ".pdf":
        import pypdf

        reader = pypdf.PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    return path.read_text(encoding="utf-8", errors="replace").strip()


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html bulunamadı.")
    return FileResponse(str(index_path))


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    container = get_container()
    return await asyncio.to_thread(container.build_status_payload)


@app.post("/api/mode")
async def api_switch_mode(payload: ModeSwitchRequest) -> dict[str, Any]:
    container = get_container()

    def _switch() -> dict[str, Any]:
        with container.lock:
            try:
                ok, message = container.brain.set_mode(
                    payload.mode, check_health=True
                )
            except BrainError as exc:
                return {
                    "ok": False,
                    "engine_mode": container.brain.engine_mode,
                    "model": container.brain.active_model,
                    "message": str(exc),
                }
            return {
                "ok": ok,
                "engine_mode": container.brain.engine_mode,
                "model": container.brain.active_model,
                "message": message,
            }

    return await asyncio.to_thread(_switch)


@app.get("/api/sessions")
async def api_list_sessions() -> dict[str, Any]:
    container = get_container()

    def _list() -> dict[str, Any]:
        items = container.memory_manager.list_sessions()
        return {
            "current_session_id": container.current_session_id,
            "sessions": [
                {
                    "session_id": item.session_id,
                    "title": item.title,
                    "model": item.model,
                    "created_at": item.created_at,
                    "updated_at": item.updated_at,
                    "turn_count": item.turn_count,
                }
                for item in items
            ],
        }

    return await asyncio.to_thread(_list)


@app.post("/api/sessions/new")
async def api_new_session() -> dict[str, Any]:
    container = get_container()

    def _reset() -> dict[str, Any]:
        with container.lock:
            container.save_current_session()
            container.brain.reset_session()
            container.current_session_id = container.memory_manager.create_session_id()
            return {
                "ok": True,
                "session_id": container.current_session_id,
            }

    return await asyncio.to_thread(_reset)


@app.get("/api/sessions/{session_id}")
async def api_get_session(session_id: str) -> dict[str, Any]:
    container = get_container()

    def _load() -> dict[str, Any]:
        with container.lock:
            session = container.memory_manager.load_session(session_id)
            container.brain.reset_session(history=session.history)
            container.current_session_id = session.session_id
            messages = container.memory_manager.extract_display_messages(
                session.history
            )
            return {
                "session_id": session.session_id,
                "title": session.title,
                "model": session.model,
                "created_at": session.created_at,
                "updated_at": session.updated_at,
                "turn_count": session.turn_count,
                "messages": [
                    {"role": role, "text": text} for role, text in messages
                ],
            }

    try:
        return await asyncio.to_thread(_load)
    except (SessionNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/sessions/{session_id}")
async def api_delete_session(session_id: str) -> dict[str, Any]:
    container = get_container()

    def _delete() -> tuple[bool, str]:
        with container.lock:
            deleted = container.memory_manager.delete_session(session_id)
            if deleted and container.current_session_id == session_id:
                container.brain.reset_session()
                container.current_session_id = (
                    container.memory_manager.create_session_id()
                )
            return deleted, container.current_session_id

    try:
        deleted, current_id = await asyncio.to_thread(_delete)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not deleted:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    return {"ok": True, "deleted_id": session_id, "current_session_id": current_id}


@app.get("/api/memory")
async def api_get_memory() -> dict[str, Any]:
    container = get_container()

    def _read() -> dict[str, Any]:
        memories = container.memory_graph.list_memories()
        rules = container.evolution.load_rules()
        benchmark_history = container.benchmark.load_history()
        return {
            "memories": [
                {
                    "id": m.id,
                    "fact": m.fact,
                    "category": m.category,
                    "weight": m.weight,
                    "created_at": m.created_at,
                }
                for m in memories
            ],
            "rules": [
                {
                    "id": r.id,
                    "category": r.category,
                    "rule": r.rule,
                    "hits": r.hits,
                    "active": r.active,
                }
                for r in rules
            ],
            "benchmark_history": benchmark_history,
            "recent_learnings": container._read_recent_learnings_fast(limit=15),
        }

    return await asyncio.to_thread(_read)


@app.post("/api/memory")
async def api_add_memory(payload: MemoryAddRequest) -> dict[str, Any]:
    container = get_container()

    def _add() -> dict[str, Any]:
        record = container.memory_graph.add_memory(
            payload.fact, category=payload.category
        )
        if record is None:
            raise HTTPException(status_code=400, detail="Geçersiz bellek kaydı.")
        return {
            "ok": True,
            "record": {
                "id": record.id,
                "fact": record.fact,
                "category": record.category,
                "weight": record.weight,
                "created_at": record.created_at,
            },
        }

    return await asyncio.to_thread(_add)


@app.post("/api/feedback")
async def api_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    container = get_container()
    action = payload.action.strip().lower()

    def _record() -> dict[str, Any]:
        if action in {"approve", "begen", "like"}:
            rec = container.evolution.approve_last_turn(
                payload.prompt, payload.response
            )
            msg = "Yanıt deneyim havuzuna ve otomatik eğitim setine eklendi."
        elif action in {"correct", "duzelt", "fix"}:
            if not payload.correction.strip():
                raise HTTPException(
                    status_code=400, detail="Düzeltme metni boş olamaz."
                )
            rec = container.evolution.correct_last_turn(
                payload.prompt, payload.response, payload.correction
            )
            msg = "Düzeltme kaydedildi ve öğrenilen kurallar güncellendi."
        else:
            raise HTTPException(status_code=400, detail="Geçersiz geri bildirim türü.")

        rules = container.evolution.load_rules()
        return {
            "ok": True,
            "message": msg,
            "timestamp": rec.timestamp,
            "rules_count": len(rules),
        }

    return await asyncio.to_thread(_record)


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    container = get_container()
    raw_name = Path(file.filename or "dosya.txt").name
    safe_name = _SAFE_FILENAME_RE.sub("_", raw_name).strip("._") or "dosya.txt"
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Desteklenmeyen dosya uzantısı: {ext or '(yok)'}",
        )

    WEB_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex[:10]
    target_path = (WEB_UPLOADS_DIR / f"{file_id}_{safe_name}").resolve()
    if target_path.parent != WEB_UPLOADS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Geçersiz dosya yolu.")

    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Dosya 10 MB sınırını aşıyor.")

    def _process() -> dict[str, Any]:
        target_path.write_bytes(data)
        extracted = _extract_uploaded_text(target_path, ext)
        truncated = False
        if len(extracted) > _MAX_UPLOAD_CHARS:
            extracted = (
                extracted[:_MAX_UPLOAD_CHARS]
                + "\n\n[... dosya içeriği bağlam güvenliği için kısaltıldı ...]"
            )
            truncated = True
        with container.lock:
            container.staged_files[file_id] = {
                "file_id": file_id,
                "filename": raw_name,
                "ext": ext,
                "size_bytes": len(data),
                "content": extracted,
                "path": str(target_path),
                "truncated": truncated,
            }
        return {
            "ok": True,
            "file_id": file_id,
            "filename": raw_name,
            "ext": ext,
            "size_bytes": len(data),
            "chars": len(extracted),
            "truncated": truncated,
            "preview": extracted[:240],
        }

    return await asyncio.to_thread(_process)


@app.delete("/api/upload/{file_id}")
async def api_delete_upload(file_id: str) -> dict[str, Any]:
    container = get_container()
    with container.lock:
        removed = container.staged_files.pop(file_id, None)
    if removed and removed.get("path"):
        Path(removed["path"]).unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/action/{cmd}")
async def api_action(cmd: str, payload: ActionRequest | None = None) -> dict[str, Any]:
    container = get_container()
    command = cmd.strip().lower()
    body = payload or ActionRequest()

    def _execute() -> dict[str, Any]:
        if command == "benchmark":
            report = container.benchmark.run(model_name=body.model)
            return {
                "ok": True,
                "command": "benchmark",
                "report": {
                    "timestamp": report.timestamp,
                    "model": report.model,
                    "passed_count": report.passed_count,
                    "total_questions": report.total_questions,
                    "score_percent": report.score_percent,
                    "previous_percent": report.previous_percent,
                    "delta_percent": report.delta_percent,
                    "avg_tokens_per_sec": report.avg_tokens_per_sec,
                    "total_elapsed_s": report.total_elapsed_s,
                    "results": [
                        {
                            "id": r.id,
                            "category": r.category,
                            "passed": r.passed,
                            "elapsed_s": r.elapsed_s,
                            "tokens_per_sec": r.tokens_per_sec,
                            "detail": r.detail,
                        }
                        for r in report.results
                    ],
                },
                "history": container.benchmark.load_history(),
            }

        if command in {"evrim", "evolve"}:
            report = container.evolution.run_evolution()
            return {
                "ok": True,
                "command": "evrim",
                "report": {
                    "success": report.success,
                    "promoted": report.promoted,
                    "rolled_back": report.rolled_back,
                    "candidate_model": report.candidate_model,
                    "production_model": report.target_model,
                    "selected_examples": report.selected_examples,
                    "regression_results": [
                        {
                            "name": r.name,
                            "passed": r.passed,
                            "detail": r.detail,
                        }
                        for r in report.regression_results
                    ],
                    "message": report.message,
                },
            }

        if command in {"proje", "project"}:
            from core.project_inspector import ProjectInspectorError

            try:
                proj = container.inspector.inspect(body.path or ".")
            except ProjectInspectorError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "ok": True,
                "command": "proje",
                "report": {
                    "root_path": str(proj.root_path),
                    "total_files": proj.total_files,
                    "total_lines": proj.total_lines,
                    "total_bytes": proj.total_bytes,
                    "git_status": proj.git_status,
                    "git_diff_stat": proj.git_diff_stat,
                    "languages": [
                        {
                            "language": lang.language,
                            "file_count": lang.file_count,
                            "line_count": lang.line_count,
                        }
                        for lang in proj.languages
                    ],
                    "tree_lines": proj.tree_lines[:40],
                    "context_markdown": proj.format_for_context(max_chars=3000),
                },
            }

        if command in {"uyku", "sleep"}:
            from core.daemon_monitor import DaemonMonitor

            sleep_report = DaemonMonitor.run_sleep_consolidation(container.evolution)
            return {
                "ok": True,
                "command": "uyku",
                "report": {
                    "before_experiences": sleep_report.before_experiences,
                    "after_experiences": sleep_report.after_experiences,
                    "deduped_removed": max(
                        0,
                        sleep_report.before_experiences - sleep_report.after_experiences,
                    ),
                    "optimized_rules": sleep_report.optimized_rules,
                    "auto_dataset_count": sleep_report.auto_dataset_count,
                },
            }

        raise HTTPException(status_code=404, detail=f"Bilinmeyen eylem: {cmd}")

    return await asyncio.to_thread(_execute)


@app.post("/api/chat/stream")
async def api_chat_stream(request: Request, payload: ChatStreamRequest) -> StreamingResponse:
    container = get_container()
    raw_prompt = payload.prompt.strip()
    requested_mode = payload.mode.strip().lower()

    if raw_prompt.lower().startswith("/arastir "):
        effective_mode = "research"
        clean_prompt = raw_prompt[len("/arastir ") :].strip()
    elif raw_prompt.lower().startswith("/ogren "):
        effective_mode = "learn"
        clean_prompt = raw_prompt[len("/ogren ") :].strip()
    elif raw_prompt.lower() == "/pano" or raw_prompt.lower().startswith("/pano "):
        effective_mode = "clipboard"
        clean_prompt = (
            raw_prompt[len("/pano") :].strip()
            or "Bu pano içeriğini analiz et ve sorun varsa çözüm üret."
        )
    elif requested_mode == "auto":
        if raw_prompt.startswith("/derin "):
            effective_mode = "deep"
            clean_prompt = raw_prompt[len("/derin ") :].strip()
        elif raw_prompt.startswith("/konsey "):
            effective_mode = "council"
            clean_prompt = raw_prompt[len("/konsey ") :].strip()
        else:
            effective_mode = "chat"
            clean_prompt = raw_prompt
    elif requested_mode in {"deep", "derin"}:
        effective_mode = "deep"
        clean_prompt = (
            raw_prompt[len("/derin ") :].strip()
            if raw_prompt.startswith("/derin ")
            else raw_prompt
        )
    elif requested_mode in {"council", "konsey"}:
        effective_mode = "council"
        clean_prompt = (
            raw_prompt[len("/konsey ") :].strip()
            if raw_prompt.startswith("/konsey ")
            else raw_prompt
        )
    else:
        effective_mode = "chat"
        clean_prompt = raw_prompt

    # Ekli dosyaları bağlama ekle ve staging'i temizle
    attached_blocks: list[str] = []
    if payload.file_ids:
        with container.lock:
            for fid in payload.file_ids:
                item = container.staged_files.pop(fid, None)
                if item:
                    attached_blocks.append(
                        f"### Ekli Dosya: {item['filename']} ({item['size_bytes']} byte)\n"
                        f"```{item['ext'].lstrip('.') or 'text'}\n{item['content']}\n```"
                    )
                    if item.get("path"):
                        Path(item["path"]).unlink(missing_ok=True)

    full_prompt = clean_prompt
    if attached_blocks:
        full_prompt = (
            f"{clean_prompt}\n\n"
            f"## Kullanıcı Tarafından Eklenen Dosyalar\n"
            + "\n\n".join(attached_blocks)
        )

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    stop_event = threading.Event()

    def _push(event: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def _worker() -> None:
        started = time.perf_counter()
        collected: list[str] = []
        try:
            with container.lock:
                if payload.session_id and payload.session_id != container.current_session_id:
                    try:
                        loaded = container.memory_manager.load_session(payload.session_id)
                        container.brain.reset_session(history=loaded.history)
                        container.current_session_id = loaded.session_id
                    except Exception:
                        container.current_session_id = payload.session_id

                active_session_id = container.current_session_id

            _push(
                {
                    "type": "meta",
                    "session_id": active_session_id,
                    "mode": effective_mode,
                    "engine_mode": container.brain.engine_mode,
                    "model": container.brain.active_model,
                }
            )

            def _status_cb(msg: str) -> None:
                if stop_event.is_set():
                    return
                ev: dict[str, Any] = {"type": "status", "message": msg}
                if effective_mode == "deep":
                    ev["stage"] = _classify_deep_stage(msg)
                _push(ev)

            if effective_mode == "research":
                if not container.settings.enable_web_search:
                    msg = "Web arama özelliği yapılandırmada devre dışı (`ENABLE_WEB_SEARCH=False`)."
                    collected.append(msg)
                    _push({"type": "token", "text": msg})
                else:
                    outcome = container.web_researcher.research_and_learn(
                        full_prompt,
                        save_to_memory=True,
                        save_to_dataset=True,
                        on_status=_status_cb,
                    )
                    collected.append(outcome.summary_markdown)
                    _push({"type": "token", "text": outcome.summary_markdown})
                    container.brain.record_external_turn(
                        f"/arastir {clean_prompt}", outcome.summary_markdown
                    )

            elif effective_mode == "learn":
                res = container.os_bridge.learn_now(clean_prompt)
                msg = (
                    f"✓ **Kalıcı bilgi kaydedildi:** {res.fact}\n\n"
                    f"- Semantik Bellek (`memory_graph`): {'Evet ✓' if res.memory_saved else 'Hayır'}\n"
                    f"- Öğrenilen Kural (`learned_rules.json`): {'Evet ✓' if res.rule_saved else 'Hayır'}"
                )
                collected.append(msg)
                _push({"type": "token", "text": msg})

            elif effective_mode == "clipboard":
                from modules.os_bridge import read_clipboard_text

                clip = read_clipboard_text()
                if not clip:
                    msg = "Windows panosu (clipboard) şu anda boş."
                    collected.append(msg)
                    _push({"type": "token", "text": msg})
                else:
                    pano_prompt = (
                        f"{full_prompt}\n\n## Windows Panosu İçeriği\n```\n{clip}\n```"
                    )
                    stream_kwargs: dict[str, Any] = {"on_status": _status_cb}
                    if getattr(container.brain.think_stream, "__func__", None) is Brain.think_stream:
                        stream_kwargs["smart_route"] = container.settings.enable_smart_routing
                        stream_kwargs["task_kind"] = "pano"
                    for chunk in container.brain.think_stream(
                        pano_prompt, **stream_kwargs
                    ):
                        if stop_event.is_set():
                            break
                        collected.append(chunk)
                        _push({"type": "token", "text": chunk})

            elif effective_mode == "deep":
                if not container.settings.enable_reasoning:
                    msg = "Derin akıl yürütme özelliği yapılandırmada devre dışı (`ENABLE_REASONING=False`)."
                    collected.append(msg)
                    _push({"type": "token", "text": msg})
                else:
                    for chunk in container.reasoning.run_stream(
                        full_prompt, on_status=_status_cb
                    ):
                        if stop_event.is_set():
                            break
                        collected.append(chunk)
                        _push({"type": "token", "text": chunk})

            elif effective_mode == "council":
                if not container.settings.enable_council:
                    msg = "Konsey özelliği yapılandırmada devre dışı (`ENABLE_COUNCIL=False`)."
                    collected.append(msg)
                    _push({"type": "token", "text": msg})
                else:
                    def _role_cb(role: str, border_style: str, content: str) -> None:
                        if stop_event.is_set():
                            return
                        _push(
                            {
                                "type": "council_role",
                                "role": role,
                                "border_style": border_style,
                                "content": content,
                            }
                        )

                    result = container.council.deliberate(
                        full_prompt, on_role=_role_cb, on_status=_status_cb
                    )
                    collected.append(result.final_decision)

            else:
                stream_kwargs: dict[str, Any] = {"on_status": _status_cb}
                if getattr(container.brain.think_stream, "__func__", None) is Brain.think_stream:
                    stream_kwargs["smart_route"] = container.settings.enable_smart_routing
                    stream_kwargs["task_kind"] = "chat"
                for chunk in container.brain.think_stream(
                    full_prompt, **stream_kwargs
                ):
                    if stop_event.is_set():
                        break
                    collected.append(chunk)
                    _push({"type": "token", "text": chunk})

            elapsed = max(0.01, time.perf_counter() - started)
            full_text = "".join(collected)
            approx_tokens = max(1, int(len(full_text.split()) * 1.35)) if full_text else 0
            tps = round(approx_tokens / elapsed, 1) if approx_tokens else 0.0
            container.record_tps(tps)
            saved_sid = container.save_current_session(active_session_id)

            try:
                mem_count = len(container.memory_graph.list_memories())
            except Exception:
                mem_count = 0

            _push(
                {
                    "type": "done",
                    "session_id": saved_sid,
                    "model": container.brain.last_used_model,
                    "engine_mode": container.brain.engine_mode,
                    "elapsed_s": round(elapsed, 2),
                    "tokens_per_sec": tps,
                    "approx_tokens": approx_tokens,
                    "full_text": full_text,
                    "memory_count": mem_count,
                    "stopped": stop_event.is_set(),
                }
            )
        except Exception as exc:
            _push({"type": "error", "message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_stream() -> AsyncIterator[str]:
        while True:
            if await request.is_disconnected():
                stop_event.set()
                break
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.4)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            if item is None:
                break
            yield _sse_line(item)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
