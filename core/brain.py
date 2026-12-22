"""Hibrit (Bulut Gemini + Yerel Ollama) beyin motoru, araç döngüsü ve bellek/RAG entegrasyonu."""

from __future__ import annotations

import inspect
import json
import re
import socket
import time
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

_OPENAI_NAMES: frozenset[str] = frozenset(
    {"APIConnectionError", "APITimeoutError", "BadRequestError", "OpenAI", "OpenAIError"}
)


def _ensure_openai_sdk() -> None:
    """openai paketini yalnızca yerel mod veya testler gerektirdiğinde yükler."""
    if "OpenAI" in globals():
        return
    from openai import (
        APIConnectionError,
        APITimeoutError,
        BadRequestError,
        OpenAI,
        OpenAIError,
    )

    globals().update(
        {
            "APIConnectionError": APIConnectionError,
            "APITimeoutError": APITimeoutError,
            "BadRequestError": BadRequestError,
            "OpenAI": OpenAI,
            "OpenAIError": OpenAIError,
        }
    )


def __getattr__(name: str) -> Any:
    if name in _OPENAI_NAMES:
        _ensure_openai_sdk()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from config import (
    API_KEY_PLACEHOLDER,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_INSTRUCTION,
    DEFAULT_TEMPERATURE,
    ENGINE_MODE,
    FALLBACK_MODELS,
    LOCAL_KEEP_ALIVE,
    LOCAL_MAX_HISTORY_TURNS,
    LOCAL_MAX_MEMORY_CHARS,
    LOCAL_MAX_RAG_CHARS,
    LOCAL_MODEL_NAME,
    LOCAL_OLLAMA_URL,
    LOCAL_SYSTEM_INSTRUCTION,
    MAX_RETRIES_PER_MODEL,
    MAX_TOOL_STEPS,
    RETRY_BASE_DELAY,
    RETRY_STATUS_CODES,
    Settings,
)

if TYPE_CHECKING:
    from core.knowledge import KnowledgeBase, SearchResult
    from core.long_term_memory import LongTermMemory
    from core.memory_graph import MemoryGraph
    from core.self_evolution import SelfEvolutionEngine
    from core.web_researcher import WebResearcher, needs_live_web_research

StatusCallback = Callable[[str], None]

_RETRYABLE_STATUS_NAMES: frozenset[str] = frozenset(
    {"UNAVAILABLE", "RESOURCE_EXHAUSTED"}
)

_PY_TYPE_TO_JSON: dict[Any, str] = {
    str: "string",
    "str": "string",
    int: "integer",
    "int": "integer",
    float: "number",
    "float": "number",
    bool: "boolean",
    "bool": "boolean",
}


class BrainError(Exception):
    """Brain modülüne ait temel istisna sınıfı."""


class BrainConfigurationError(BrainError):
    """Eksik veya geçersiz yapılandırma hatası."""


class BrainGenerationError(BrainError):
    """Model yanıt üretimi sırasında oluşan API/ağ hatası."""


class Brain:
    """Bulut (Gemini) ve yerel (Ollama) motorlar arasında geçiş yapabilen hibrit beyin sınıfı."""

    def __init__(
        self,
        api_key: str = "",
        *,
        engine_mode: str = ENGINE_MODE,
        local_ollama_url: str = LOCAL_OLLAMA_URL,
        local_model_name: str = LOCAL_MODEL_NAME,
        local_keep_alive: str = LOCAL_KEEP_ALIVE,
        local_max_memory_chars: int = LOCAL_MAX_MEMORY_CHARS,
        local_max_rag_chars: int = LOCAL_MAX_RAG_CHARS,
        local_max_history_turns: int = LOCAL_MAX_HISTORY_TURNS,
        model: str = DEFAULT_MODEL,
        fallback_models: Sequence[str] | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
        local_system_instruction: str = LOCAL_SYSTEM_INSTRUCTION,
        tools: Sequence[Any] | None = None,
        history: Sequence[types.Content] | None = None,
        max_retries: int = MAX_RETRIES_PER_MODEL,
        retry_base_delay: float = RETRY_BASE_DELAY,
        max_tool_steps: int = MAX_TOOL_STEPS,
        long_term_memory: LongTermMemory | None = None,
        memory_graph: MemoryGraph | None = None,
        knowledge_base: KnowledgeBase | None = None,
        evolution_engine: SelfEvolutionEngine | None = None,
        web_researcher: WebResearcher | None = None,
    ) -> None:
        normalized_mode = self._normalize_mode(engine_mode)
        cleaned_key = (api_key or "").strip()
        has_valid_cloud_key = bool(cleaned_key) and cleaned_key != API_KEY_PLACEHOLDER

        if normalized_mode == "cloud" and not has_valid_cloud_key:
            raise BrainConfigurationError(
                "Geçerli bir GEMINI_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin."
            )

        self.engine_mode: str = normalized_mode
        self.local_ollama_url = local_ollama_url
        self.local_model_name = local_model_name
        self.local_keep_alive = local_keep_alive
        self.local_max_memory_chars = max(200, local_max_memory_chars)
        self.local_max_rag_chars = max(300, local_max_rag_chars)
        self.local_max_history_turns = max(1, local_max_history_turns)
        self.model = model
        self.fallback_models: list[str] = (
            list(fallback_models)
            if fallback_models is not None
            else list(FALLBACK_MODELS)
        )
        self.temperature = temperature
        self.system_instruction = system_instruction
        self.local_system_instruction = local_system_instruction
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)
        self.max_tool_steps = max(1, max_tool_steps)
        self.last_used_model: str = (
            self.local_model_name if self.engine_mode == "local" else self.model
        )
        self.long_term_memory = long_term_memory
        self.memory_graph = memory_graph
        self.knowledge_base = knowledge_base
        self.evolution_engine = evolution_engine
        self.web_researcher = web_researcher
        self._tools: list[Any] = list(tools) if tools else []

        self._client: genai.Client | None = (
            genai.Client(api_key=cleaned_key) if has_valid_cloud_key else None
        )
        self._local_client_instance: Any = None
        if self.engine_mode == "local":
            _ensure_openai_sdk()
            self._local_client_instance = OpenAI(
                base_url=self.local_ollama_url,
                api_key="ollama",
                timeout=360.0,
                max_retries=0,
            )
        self._fallback_history: list[types.Content] = (
            list(history) if history else []
        )
        self._chat: genai.chats.Chat | None = (
            self._create_chat(model=self.model, history=history)
            if self._client is not None
            else None
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        tools: Sequence[Any] | None = None,
        history: Sequence[types.Content] | None = None,
        long_term_memory: LongTermMemory | None = None,
        memory_graph: MemoryGraph | None = None,
        knowledge_base: KnowledgeBase | None = None,
        evolution_engine: SelfEvolutionEngine | None = None,
        web_researcher: WebResearcher | None = None,
    ) -> "Brain":
        """Settings nesnesinden hibrit Brain örneği oluşturur."""
        return cls(
            api_key=settings.api_key,
            engine_mode=settings.engine_mode,
            local_ollama_url=settings.local_ollama_url,
            local_model_name=settings.local_model_name,
            local_keep_alive=settings.local_keep_alive,
            local_max_memory_chars=settings.local_max_memory_chars,
            local_max_rag_chars=settings.local_max_rag_chars,
            local_max_history_turns=settings.local_max_history_turns,
            model=settings.model,
            fallback_models=settings.fallback_models,
            temperature=settings.temperature,
            system_instruction=settings.system_instruction,
            local_system_instruction=settings.local_system_instruction,
            tools=tools,
            history=history,
            max_retries=settings.max_retries,
            retry_base_delay=settings.retry_base_delay,
            max_tool_steps=settings.max_tool_steps,
            long_term_memory=long_term_memory,
            memory_graph=memory_graph,
            knowledge_base=knowledge_base,
            evolution_engine=evolution_engine,
            web_researcher=web_researcher,
        )

    @staticmethod
    def _normalize_mode(mode: str) -> str:
        cleaned = (mode or "").strip().lower()
        mapping = {
            "cloud": "cloud",
            "bulut": "cloud",
            "local": "local",
            "yerel": "local",
        }
        if cleaned not in mapping:
            raise BrainConfigurationError(
                f"Geçersiz motor modu: {mode!r}. 'cloud' veya 'local' kullanın."
            )
        return mapping[cleaned]

    @property
    def active_model(self) -> str:
        """Aktif motor moduna göre birincil model adını döndürür."""
        return (
            self.local_model_name
            if self.engine_mode == "local"
            else self.model
        )

    @property
    def has_cloud_client(self) -> bool:
        """Bulut Gemini istemcisinin kullanılabilir olup olmadığını döndürür."""
        return self._client is not None

    @property
    def _local_client(self) -> Any:
        if self._local_client_instance is None:
            _ensure_openai_sdk()
            self._local_client_instance = OpenAI(
                base_url=self.local_ollama_url,
                api_key="ollama",
                timeout=360.0,
                max_retries=0,
            )
        return self._local_client_instance

    @_local_client.setter
    def _local_client(self, value: Any) -> None:
        self._local_client_instance = value

    def is_local_port_open(self, timeout: float = 0.15) -> bool:
        """Ollama yerel soketine alt-milisaniye/150ms hızla bağlantı kontrolü yapar."""
        parsed = urlparse(self.local_ollama_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 11434
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def select_hybrid_route(self, task_kind: str = "chat", prompt: str = "") -> str:
        """Görev türüne ve Ollama durumuna göre bulut/yerel akıllı yönlendirme seçer."""
        if self.engine_mode == "local":
            return "local"
        kind = (task_kind or "chat").strip().lower()
        if kind == "heavy":
            return "cloud" if self.has_cloud_client else "local"
        # Hızlı sohbet, kısa kod, /pano veya yerel RAG için Ollama açıksa batu-ai kullan
        is_quick_task = kind in {"quick", "pano", "rag"} or (
            kind == "chat" and len((prompt or "").strip()) <= 260
        )
        if is_quick_task and self.is_local_port_open(timeout=0.12):
            return "local"
        return "cloud" if self.has_cloud_client else "local"

    def check_local_service(self, timeout: float = 3.0) -> tuple[bool, str]:
        """Yerel Ollama servisinin erişilebilirliğini denetler."""
        _ensure_openai_sdk()
        try:
            response = self._local_client.with_options(timeout=timeout).models.list()
            models = [getattr(m, "id", "") for m in getattr(response, "data", [])]
            expected_names = {self.local_model_name}
            if ":" not in self.local_model_name:
                expected_names.add(f"{self.local_model_name}:latest")
            if models and not any(name in models for name in expected_names):
                return (
                    True,
                    f"Ollama çalışıyor (uyarı: '{self.local_model_name}' listede görülmedi; kurulu modeller: {', '.join(models[:5])}).",
                )
            return True, f"Yerel Ollama servisi aktif ({self.local_model_name})."
        except (APIConnectionError, APITimeoutError, OSError, OpenAIError) as exc:
            return False, f"Yerel Ollama servisine ulaşılamadı ({self.local_ollama_url}): {exc}"

    def set_mode(
        self,
        mode: str,
        *,
        check_health: bool = True,
    ) -> tuple[bool, str]:
        """Motor modunu 'cloud' veya 'local' olarak değiştirir."""
        target = self._normalize_mode(mode)

        if target == "cloud":
            if self._client is None:
                return (
                    False,
                    "Geçerli GEMINI_API_KEY tanımlı olmadığı için bulut (cloud) moduna geçilemedi.",
                )
            self.engine_mode = "cloud"
            self.last_used_model = self.model
            return True, f"Bulut (cloud) moduna geçildi. Aktif model: {self.model}"

        if check_health:
            ok, detail = self.check_local_service()
            if not ok:
                if self._client is not None:
                    self.engine_mode = "cloud"
                    self.last_used_model = self.model
                    return (
                        False,
                        f"{detail}\nOtomatik olarak bulut (cloud) modunda devam ediliyor ({self.model}).",
                    )
                return False, detail
            self.engine_mode = "local"
            self.last_used_model = self.local_model_name
            return True, f"Yerel (local/offline) moduna geçildi. {detail}"

        self.engine_mode = "local"
        self.last_used_model = self.local_model_name
        return True, f"Yerel (local/offline) moduna geçildi. Aktif model: {self.local_model_name}"

    @staticmethod
    def _trim_text_budget(text: str, max_chars: int) -> str:
        """num_ctx taşmasını önlemek için bağlam metnini satır sınırında güvenli kırpar."""
        if len(text) <= max_chars:
            return text
        clipped = text[:max_chars].rsplit("\n", 1)[0].rstrip()
        if not clipped:
            clipped = text[:max_chars].rstrip()
        return f"{clipped}\n... [bağlam sınırı nedeniyle kırpıldı]"

    def _compose_system_instruction(
        self,
        rag_context: str = "",
        *,
        is_local: bool = False,
        query: str = "",
    ) -> str:
        """Temel sistem talimatını semantik bellek ve anlık RAG bağlamıyla birleştirir."""
        base_instruction = (
            self.local_system_instruction if is_local else self.system_instruction
        )
        sections: list[str] = [base_instruction]

        memory_block = ""
        if self.memory_graph is not None:
            mem_budget = self.local_max_memory_chars if is_local else 2000
            memory_block = self.memory_graph.format_top_k_for_prompt(
                query, top_k=5, max_chars=mem_budget
            )
        elif self.long_term_memory is not None:
            memory_block = self.long_term_memory.format_for_system_instruction()
            if memory_block and is_local:
                memory_block = self._trim_text_budget(
                    memory_block, self.local_max_memory_chars
                )

        if memory_block:
            sections.append(memory_block)

        if self.evolution_engine is not None:
            rules_block = self.evolution_engine.format_rules_for_prompt(
                top_k=10, max_chars=700 if is_local else 1200
            )
            if rules_block:
                sections.append(rules_block)
        else:
            from config import ENABLE_EVOLUTION, LEARNED_RULES_FILE

            if ENABLE_EVOLUTION and LEARNED_RULES_FILE.exists():
                try:
                    raw = json.loads(LEARNED_RULES_FILE.read_text(encoding="utf-8"))
                    active_rules = [
                        str(r.get("rule", "")).strip()
                        for r in raw.get("rules", [])
                        if r.get("active", True) and str(r.get("rule", "")).strip()
                    ][:10]
                    if active_rules:
                        joined = "\n".join(f"- {r}" for r in active_rules)
                        max_r = 700 if is_local else 1200
                        sections.append(
                            f"## Öğrenilen Davranış Kuralları\n{joined[:max_r]}"
                        )
                except Exception:
                    pass

        if rag_context:
            if is_local:
                rag_context = self._trim_text_budget(
                    rag_context, self.local_max_rag_chars
                )
            sections.append(rag_context)

        return "\n\n".join(sections)

    def _build_config(
        self,
        rag_context: str = "",
        *,
        include_tools: bool = True,
        query: str = "",
    ) -> types.GenerateContentConfig:
        """SDK için üretim yapılandırmasını oluşturur."""
        config_kwargs: dict[str, Any] = {
            "system_instruction": self._compose_system_instruction(
                rag_context, is_local=False, query=query
            ),
            "temperature": self.temperature,
        }
        if include_tools and self._tools:
            config_kwargs["tools"] = self._tools
            config_kwargs["automatic_function_calling"] = (
                types.AutomaticFunctionCallingConfig(disable=True)
            )
        return types.GenerateContentConfig(**config_kwargs)

    def _create_chat(
        self,
        *,
        model: str | None = None,
        history: Sequence[types.Content] | None = None,
    ) -> genai.chats.Chat:
        """SDK formatındaki geçmişle belirtilen model için Chat oturumu başlatır."""
        if self._client is None:
            raise BrainConfigurationError(
                "Bulut (cloud) istemcisi geçerli GEMINI_API_KEY olmadan başlatılamaz."
            )
        initial_history = list(history) if history else None
        return self._client.chats.create(
            model=model or self.model,
            config=self._build_config(),
            history=initial_history,
        )

    def _build_model_chain(self) -> list[str]:
        """Birincil ve yedek modelleri yinelenmeden sıralı şekilde döndürür."""
        chain: list[str] = []
        for candidate in (self.model, *self.fallback_models):
            cleaned = candidate.strip()
            if cleaned and cleaned not in chain:
                chain.append(cleaned)
        return chain

    @staticmethod
    def _is_retryable_api_error(exc: genai_errors.APIError) -> bool:
        """Hatanın 429 (RESOURCE_EXHAUSTED) veya 503 (UNAVAILABLE) olup olmadığını denetler."""
        code = getattr(exc, "code", None)
        status = (getattr(exc, "status", None) or "").upper()
        if code in RETRY_STATUS_CODES or status in _RETRYABLE_STATUS_NAMES:
            return True

        text = str(exc).upper()
        return (
            "503" in text
            or "429" in text
            or "UNAVAILABLE" in text
            or "RESOURCE_EXHAUSTED" in text
        )

    @staticmethod
    def _format_error_reason(exc: genai_errors.APIError) -> str:
        """Kullanıcıya gösterilecek kısa hata nedeni etiketini üretir."""
        code = getattr(exc, "code", None)
        if code == 503 or "UNAVAILABLE" in str(exc).upper():
            return "503 Sunucu Yoğunluğu"
        if code == 429 or "RESOURCE_EXHAUSTED" in str(exc).upper():
            return "429 Kota / Hız Sınırı"
        return f"API Hatası ({code or 'bilinmiyor'})"

    @staticmethod
    def _emit_status(on_status: StatusCallback | None, message: str) -> None:
        """Durum geri çağrısı verilmişse bilgi mesajını iletir."""
        if on_status is not None:
            on_status(message)

    @staticmethod
    def _format_rag_context(search_result: SearchResult) -> str:
        """Bulunan RAG parçalarını sistem talimatı için bağlam bloğuna dönüştürür."""
        if not search_result.chunks:
            return ""

        lines = [
            "## Yerel Bilgi Bankası Bağlamı (RAG)",
            "Kullanıcının sorusuyla ilişkili aşağıdaki yerel belge parçaları bulundu. "
            "Yanıtını bu doğrulanmış bağlama dayandır ve yanıtının en sonunda "
            "`Kaynaklar: <dosya_adı>` biçiminde yararlandığın dosyaları belirt:",
        ]
        for chunk in search_result.chunks:
            lines.append(
                f"\n[Kaynak: {chunk.source} | Parça #{chunk.chunk_index + 1}]\n{chunk.content}"
            )
        return "\n".join(lines)

    @staticmethod
    def _extract_chunk_text_and_calls(
        chunk: Any,
    ) -> tuple[str, list[types.FunctionCall]]:
        """Akış parçasından metin ve araç çağrılarını SDK uyarısı üretmeden ayrıştırır."""
        candidates = getattr(chunk, "candidates", None)
        if candidates and getattr(candidates[0], "content", None):
            parts = getattr(candidates[0].content, "parts", None) or []
            texts: list[str] = []
            calls: list[types.FunctionCall] = []
            for part in parts:
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    calls.append(fc)
                part_text = getattr(part, "text", None)
                is_thought = bool(getattr(part, "thought", False))
                if isinstance(part_text, str) and part_text and not is_thought:
                    texts.append(part_text)
            return "".join(texts), calls

        raw_text = getattr(chunk, "text", None)
        calls = list(getattr(chunk, "function_calls", None) or [])
        return (raw_text if isinstance(raw_text, str) else ""), calls

    @staticmethod
    def _format_tool_call_note(func_name: str, args: dict[str, Any]) -> str:
        """Terminal bilgi notu için okunabilir araç çağrısı özeti üretir."""
        if not args:
            return f"[Araç: {func_name}()]"

        formatted_args: list[str] = []
        for key, value in args.items():
            if isinstance(value, str):
                compact = " ".join(value.split())
                if len(compact) > 45:
                    compact = compact[:42] + "..."
                formatted_args.append(
                    f"{key}='{compact}'" if len(args) > 1 else f"'{compact}'"
                )
            else:
                formatted_args.append(f"{key}={value!r}")
        return f"[Araç: {func_name}({', '.join(formatted_args)})]"

    def _get_tool_map(self) -> dict[str, Callable[..., Any]]:
        return {
            getattr(tool, "__name__", str(tool)): tool
            for tool in self._tools
            if callable(tool)
        }

    def _build_openai_tools(self) -> list[dict[str, Any]]:
        """Kayıtlı Python fonksiyonlarını OpenAI-uyumlu JSON şemalarına dönüştürür."""
        schemas: list[dict[str, Any]] = []
        for func in self._tools:
            if not callable(func):
                continue
            name = getattr(func, "__name__", str(func))
            doc = inspect.getdoc(func) or ""
            description = doc.splitlines()[0].strip() if doc else name
            properties: dict[str, Any] = {}
            required: list[str] = []

            try:
                sig = inspect.signature(func)
                for param_name, param in sig.parameters.items():
                    json_type = _PY_TYPE_TO_JSON.get(param.annotation, "string")
                    properties[param_name] = {"type": json_type}
                    if param.default is inspect.Parameter.empty:
                        required.append(param_name)
            except (TypeError, ValueError):
                pass

            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": {
                            "type": "object",
                            "properties": properties,
                            "required": required,
                        },
                    },
                }
            )
        return schemas

    @staticmethod
    def _coerce_call_args(
        func: Callable[..., Any], raw_args: dict[str, Any]
    ) -> dict[str, Any]:
        """JSON float tam sayılarını (ör. 5.0) fonksiyon imzasına göre int'e çevirir."""
        coerced = dict(raw_args)
        try:
            sig = inspect.signature(func)
        except (TypeError, ValueError):
            return coerced

        for param_name, param in sig.parameters.items():
            if param_name not in coerced:
                continue
            val = coerced[param_name]
            if (
                param.annotation in (int, "int")
                and isinstance(val, float)
                and val.is_integer()
            ):
                coerced[param_name] = int(val)
        return coerced

    def _invoke_single_tool(
        self,
        func_name: str,
        args: dict[str, Any],
        on_status: StatusCallback | None,
    ) -> dict[str, Any]:
        """Tek bir aracı güvenli şekilde çalıştırıp sonuç/hata sözlüğü döndürür."""
        self._emit_status(on_status, self._format_tool_call_note(func_name, args))
        tool_map = self._get_tool_map()
        func = tool_map.get(func_name)
        if func is None:
            return {"error": f"Tanımsız araç: '{func_name}'"}
        try:
            prepared_args = self._coerce_call_args(func, args)
            return {"result": func(**prepared_args)}
        except Exception as exc:
            return {"error": f"Araç yürütme hatası ({func_name}): {exc}"}

    def _execute_tool_calls(
        self,
        function_calls: Sequence[types.FunctionCall],
        on_status: StatusCallback | None,
    ) -> list[types.Part]:
        """Modelin istediği araçları çalıştırır ve SDK FunctionResponse parçalarını döndürür."""
        response_parts: list[types.Part] = []
        for fc in function_calls:
            func_name = fc.name or ""
            args = dict(fc.args or {})
            payload = self._invoke_single_tool(func_name, args, on_status)
            response_parts.append(
                types.Part.from_function_response(
                    name=func_name,
                    response=payload,
                    id=getattr(fc, "id", None),
                )
            )
        return response_parts

    @property
    def tools(self) -> tuple[Any, ...]:
        """Kayıtlı araçların salt okunur görünümünü döndürür."""
        return tuple(self._tools)

    def register_tool(self, tool: Any) -> None:
        """İleride yeni araçlar bağlamak için mevcut geçmişi koruyarak aracı kaydeder."""
        self._tools.append(tool)
        if self._client is not None:
            current_history = self.get_history(curated=True)
            self._chat = self._create_chat(model=self.model, history=current_history)

    def reset_session(
        self,
        history: Sequence[types.Content] | None = None,
    ) -> None:
        """Konuşma geçmişini sıfırlar ve güncel kalıcı bellekle yeni oturum açar."""
        self.last_used_model = self.active_model
        self._fallback_history = list(history) if history else []
        if self._client is not None:
            self._chat = self._create_chat(model=self.model, history=history)

    def get_history(self, curated: bool = True) -> list[types.Content]:
        """SDK Content formatındaki konuşma geçmişinin kopyasını döndürür."""
        if self._chat is not None:
            return list(self._chat.get_history(curated=curated))
        return list(self._fallback_history)

    def _record_turn_history(self, user_text: str, model_text: str) -> None:
        """Yerel modda üretilen sohbet turunu kalıcı oturum geçmişine kaydeder."""
        user_content = types.Content(
            role="user", parts=[types.Part.from_text(text=user_text)]
        )
        model_content = types.Content(
            role="model", parts=[types.Part.from_text(text=model_text)]
        )
        if self._chat is not None:
            self._chat.record_history(
                user_input=user_content,
                model_output=[model_content],
                is_valid=True,
            )
        else:
            self._fallback_history.extend([user_content, model_content])

    def _extract_json_tool_calls(
        self, text: str
    ) -> list[tuple[str, dict[str, Any]]]:
        """Yerel model düz metinde JSON / <tool_call> komutu üretirse araç çağrısı olarak yakalar."""
        stripped = (text or "").strip()
        if not stripped:
            return []

        tool_map = self._get_tool_map()
        if not tool_map:
            return []

        candidates: list[str] = []
        tag_matches = re.findall(
            r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
            stripped,
            flags=re.DOTALL,
        )
        if tag_matches:
            candidates.extend(tag_matches)
        elif stripped.startswith("```"):
            inner = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.DOTALL).strip()
            if inner.startswith("{") and inner.endswith("}"):
                candidates.append(inner)
        elif stripped.startswith("{") and stripped.endswith("}"):
            candidates.append(stripped)

        parsed_calls: list[tuple[str, dict[str, Any]]] = []
        for raw_json in candidates:
            try:
                obj = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            name = obj.get("name") or obj.get("tool")
            args = obj.get("arguments")
            if args is None:
                args = obj.get("args", {})
            if isinstance(name, str) and name in tool_map and isinstance(args, dict):
                parsed_calls.append((name, args))
        return parsed_calls

    def _history_as_openai_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_turns: int | None = None,
    ) -> list[dict[str, Any]]:
        """SDK konuşma geçmişini OpenAI/Ollama chat mesaj formatına çevirir."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        consolidated: list[tuple[str, str]] = []
        for item in self.get_history(curated=True):
            role = "assistant" if (item.role or "model") == "model" else "user"
            texts = [
                part.text
                for part in (item.parts or [])
                if isinstance(getattr(part, "text", None), str)
                and not bool(getattr(part, "thought", False))
            ]
            combined = "".join(texts)
            if not combined:
                continue
            if consolidated and consolidated[-1][0] == role:
                consolidated[-1] = (role, consolidated[-1][1] + combined)
            else:
                consolidated.append((role, combined))

        if max_turns is not None and max_turns > 0:
            consolidated = consolidated[-(max_turns * 2) :]

        for role, content in consolidated:
            messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_prompt})
        return messages

    def _stream_single_attempt(
        self,
        chat: genai.chats.Chat,
        message: Any,
        model_name: str,
        turn_config: types.GenerateContentConfig,
        collected_calls: list[types.FunctionCall],
    ) -> Iterator[str]:
        """Tek bir bulut model denemesi için akışı yürütür."""
        stream = chat.send_message_stream(message, config=turn_config)
        for chunk in stream:
            text, calls = self._extract_chunk_text_and_calls(chunk)
            if calls:
                self.last_used_model = model_name
                collected_calls.extend(calls)
            if text:
                self.last_used_model = model_name
                yield text

    def _run_round_with_retry_and_fallback(
        self,
        message: Any,
        turn_config: types.GenerateContentConfig,
        collected_calls: list[types.FunctionCall],
        on_status: StatusCallback | None,
    ) -> Iterator[str]:
        """Tek bir bulut sohbet turunu 429/503 retry ve yedek model desteğiyle çalıştırır."""
        model_chain = self._build_model_chain()
        base_history = self.get_history(curated=True)
        last_exc: Exception | None = None

        for model_idx, candidate_model in enumerate(model_chain):
            is_fallback = model_idx > 0
            if is_fallback:
                self._emit_status(
                    on_status,
                    f"[Bilgi: Ana model yoğun/kota sınırında olduğu için yedek model ({candidate_model}) üzerinden yanıtlanıyor...]",
                )

            for attempt in range(self.max_retries + 1):
                assert self._chat is not None
                candidate_chat = (
                    self._chat
                    if not is_fallback and attempt == 0
                    else self._create_chat(
                        model=candidate_model, history=base_history
                    )
                )
                collected_calls.clear()
                emitted_any_text = False

                try:
                    for text in self._stream_single_attempt(
                        candidate_chat,
                        message,
                        candidate_model,
                        turn_config,
                        collected_calls,
                    ):
                        emitted_any_text = True
                        yield text

                    if candidate_chat is not self._chat:
                        self._chat = self._create_chat(
                            model=self.model,
                            history=candidate_chat.get_history(curated=True),
                        )
                    return

                except genai_errors.APIError as exc:
                    last_exc = exc
                    if (
                        emitted_any_text
                        or collected_calls
                        or not self._is_retryable_api_error(exc)
                    ):
                        raise BrainGenerationError(
                            f"Gemini API hatası (model={candidate_model}, kod={getattr(exc, 'code', 'bilinmiyor')}): {exc}"
                        ) from exc

                    if attempt < self.max_retries:
                        delay = self.retry_base_delay * (2**attempt)
                        reason = self._format_error_reason(exc)
                        self._emit_status(
                            on_status,
                            f"[Bilgi: {candidate_model} ({reason}). {delay:.1f} sn sonra tekrar deneniyor ({attempt + 1}/{self.max_retries})...]",
                        )
                        if delay > 0:
                            time.sleep(delay)
                        continue

                    break

                except Exception as exc:
                    raise BrainGenerationError(
                        f"Yanıt akışı sırasında beklenmeyen hata (model={candidate_model}): {exc}"
                    ) from exc

        raise BrainGenerationError(
            "Birincil ve tüm yedek modeller yoğunluk veya kota sınırı nedeniyle yanıt veremedi."
        ) from last_exc

    def _think_cloud_stream(
        self,
        cleaned_prompt: str,
        rag_context: str,
        on_status: StatusCallback | None,
    ) -> Iterator[str]:
        """Bulut Gemini istemcisiyle araç döngülü akıcı yanıt üretir."""
        if self._client is None:
            raise BrainGenerationError(
                "Bulut modu için geçerli GEMINI_API_KEY bulunamadı."
            )
        if self._chat is None:
            self._chat = self._create_chat(
                model=self.model, history=self._fallback_history
            )

        current_message: Any = cleaned_prompt
        for step in range(self.max_tool_steps + 1):
            allow_tools = bool(self._tools) and (step < self.max_tool_steps)
            turn_config = self._build_config(
                rag_context=rag_context,
                include_tools=allow_tools,
                query=cleaned_prompt,
            )
            collected_calls: list[types.FunctionCall] = []

            for text in self._run_round_with_retry_and_fallback(
                current_message,
                turn_config,
                collected_calls,
                on_status,
            ):
                yield text

            if not collected_calls:
                break

            if step + 1 >= self.max_tool_steps:
                self._emit_status(
                    on_status,
                    f"[Bilgi: Maksimum araç çağırma adımına ({self.max_tool_steps}) ulaşıldı; nihai yanıt hazırlanıyor...]",
                )

            current_message = self._execute_tool_calls(
                collected_calls, on_status
            )

    def _stream_local_round(
        self,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        allow_tools: bool,
    ) -> tuple[Iterator[str], dict[int, dict[str, str]]]:
        """Tek bir yerel Ollama turunu başlatır; araç desteklenmiyorsa araçsız dener."""
        kwargs: dict[str, Any] = {
            "model": self.local_model_name,
            "messages": messages,
            "temperature": self.temperature,
            "stream": True,
            "extra_body": {"keep_alive": self.local_keep_alive},
        }
        if allow_tools and openai_tools:
            kwargs["tools"] = openai_tools

        _ensure_openai_sdk()
        try:
            stream = self._local_client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            if "tools" in kwargs and "tool" in str(exc).lower():
                kwargs.pop("tools", None)
                stream = self._local_client.chat.completions.create(**kwargs)
            else:
                raise

        tool_calls_acc: dict[int, dict[str, str]] = {}

        def _chunk_iter() -> Iterator[str]:
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue

                content = getattr(delta, "content", None)
                if isinstance(content, str) and content:
                    self.last_used_model = self.local_model_name
                    yield content

                delta_calls = getattr(delta, "tool_calls", None) or []
                for tc in delta_calls:
                    idx = int(getattr(tc, "index", 0) or 0)
                    entry = tool_calls_acc.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    if getattr(tc, "id", None):
                        entry["id"] = str(tc.id)
                    func_part = getattr(tc, "function", None)
                    if func_part is not None:
                        if getattr(func_part, "name", None):
                            entry["name"] += str(func_part.name)
                        if getattr(func_part, "arguments", None):
                            entry["arguments"] += str(func_part.arguments)

        return _chunk_iter(), tool_calls_acc

    def _think_local_stream(
        self,
        cleaned_prompt: str,
        rag_context: str,
        on_status: StatusCallback | None,
    ) -> Iterator[str]:
        """Yerel Ollama API'si üzerinden internet olmadan akıcı yanıt üretir."""
        system_prompt = self._compose_system_instruction(
            rag_context, is_local=True, query=cleaned_prompt
        )
        messages = self._history_as_openai_messages(
            system_prompt,
            cleaned_prompt,
            max_turns=self.local_max_history_turns,
        )
        openai_tools = self._build_openai_tools()
        full_reply_parts: list[str] = []

        for step in range(self.max_tool_steps + 1):
            allow_tools = bool(openai_tools) and (step < self.max_tool_steps)
            emitted_in_round = False
            round_text_parts: list[str] = []

            try:
                chunk_iter, tool_calls_acc = self._stream_local_round(
                    messages, openai_tools, allow_tools
                )
                for text in chunk_iter:
                    emitted_in_round = True
                    round_text_parts.append(text)
                    full_reply_parts.append(text)
                    yield text
            except (APIConnectionError, APITimeoutError, OSError, OpenAIError) as exc:
                if step == 0 and not emitted_in_round and self._client is not None:
                    self._emit_status(
                        on_status,
                        f"[Uyarı: Yerel Ollama servisine ({self.local_ollama_url}) ulaşılamadı. Otomatik olarak bulut (cloud) moduna geçiliyor...]",
                    )
                    self.engine_mode = "cloud"
                    yield from self._think_cloud_stream(
                        cleaned_prompt, rag_context, on_status
                    )
                    return
                raise BrainGenerationError(
                    f"Yerel model ({self.local_model_name}) hatası: {exc}"
                ) from exc

            round_text = "".join(round_text_parts)
            if not tool_calls_acc:
                json_calls = (
                    self._extract_json_tool_calls(round_text)
                    if allow_tools
                    else []
                )
                if not json_calls:
                    break

                # JSON tabanlı araç çağrısı köprüsü (native tool_calls yerine düz JSON üreten yerel modeller için)
                tool_outputs: list[str] = []
                for func_name, parsed_args in json_calls:
                    payload = self._invoke_single_tool(
                        func_name, parsed_args, on_status
                    )
                    tool_outputs.append(
                        f"{func_name} çıktısı: {json.dumps(payload, ensure_ascii=False)}"
                    )

                messages.append({"role": "assistant", "content": round_text})
                messages.append(
                    {
                        "role": "user",
                        "content": "Araç sonuçları:\n"
                        + "\n".join(tool_outputs)
                        + "\nBu araç sonuçlarına dayanarak soruyu doğrudan ve net biçimde yanıtla.",
                    }
                )
                full_reply_parts.append("\n")
                yield "\n"
                if step + 1 >= self.max_tool_steps:
                    self._emit_status(
                        on_status,
                        f"[Bilgi: Maksimum araç çağırma adımına ({self.max_tool_steps}) ulaşıldı; nihai yanıt hazırlanıyor...]",
                    )
                continue

            assistant_tool_calls: list[dict[str, Any]] = []
            tool_result_messages: list[dict[str, Any]] = []

            for idx in sorted(tool_calls_acc):
                call_info = tool_calls_acc[idx]
                call_id = call_info["id"] or f"local_call_{step}_{idx}"
                func_name = call_info["name"]
                raw_args = call_info["arguments"] or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}

                assistant_tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": func_name,
                            "arguments": raw_args,
                        },
                    }
                )
                payload = self._invoke_single_tool(
                    func_name, parsed_args, on_status
                )
                tool_result_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(payload, ensure_ascii=False),
                    }
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(round_text_parts) or None,
                    "tool_calls": assistant_tool_calls,
                }
            )
            messages.extend(tool_result_messages)

            if step + 1 >= self.max_tool_steps:
                self._emit_status(
                    on_status,
                    f"[Bilgi: Maksimum araç çağırma adımına ({self.max_tool_steps}) ulaşıldı; nihai yanıt hazırlanıyor...]",
                )

        final_reply = "".join(full_reply_parts)
        self._record_turn_history(cleaned_prompt, final_reply)

    def think_stream(
        self,
        prompt: str,
        *,
        on_status: StatusCallback | None = None,
        smart_route: bool = False,
        task_kind: str = "chat",
    ) -> Iterator[str]:
        """Hibrit motor (Bulut/Yerel), kalıcı bellek, RAG ve araç döngüsüyle yanıt üretir."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Boş istem (prompt) gönderilemez.")

        routed_mode = (
            self.select_hybrid_route(task_kind, cleaned_prompt)
            if smart_route
            else self.engine_mode
        )
        is_local = routed_mode == "local"
        if smart_route and is_local and self.engine_mode == "cloud":
            self._emit_status(
                on_status,
                f"[Akıllı Yönlendirme → Yerel {self.local_model_name}]",
            )

        if is_local and self.memory_graph is not None:
            self.memory_graph.capture_local_decisions(cleaned_prompt)
        elif self.long_term_memory is not None and not is_local:
            self.long_term_memory.extract_and_merge_background(
                cleaned_prompt,
                use_local=False,
            )

        rag_context = ""
        rag_sources: list[str] = []

        if self.web_researcher is not None:
            from core.web_researcher import needs_live_web_research

            mem_hits = (
                len(self.memory_graph.search(cleaned_prompt, top_k=3))
                if self.memory_graph is not None
                else 0
            )
            if is_local and needs_live_web_research(
                cleaned_prompt, existing_memory_hits=mem_hits
            ):
                try:
                    outcome = self.web_researcher.research_and_learn(
                        cleaned_prompt,
                        max_results_per_query=3,
                        max_pages=2,
                        save_to_memory=True,
                        save_to_dataset=True,
                        on_status=on_status,
                    )
                    if outcome.sources:
                        rag_context = (
                            f"Canlı Web Araştırma Özeti:\n{outcome.summary_markdown}"
                        )
                        rag_sources.extend(
                            f"{s.title} ({s.url})" for s in outcome.sources[:3]
                        )
                except Exception:
                    pass

        if self.knowledge_base is not None:
            search_result = self.knowledge_base.search(
                cleaned_prompt,
                allow_remote_embeddings=not is_local,
            )
            if search_result.chunks:
                rag_sources.extend(search_result.sources)
                kb_context = self._format_rag_context(search_result)
                rag_context = (
                    f"{rag_context}\n\n{kb_context}".strip()
                    if rag_context
                    else kb_context
                )
                mode_note = (
                    "anahtar kelime yedek araması"
                    if search_result.used_keyword_fallback
                    else "vektör araması"
                )
                self._emit_status(
                    on_status,
                    f"[Bilgi: Bilgi bankasından {len(search_result.sources)} kaynak bulundu ({', '.join(search_result.sources)}) - {mode_note}.]",
                )

        emitted_chunks: list[str] = []
        stream_iter = (
            self._think_local_stream(cleaned_prompt, rag_context, on_status)
            if is_local
            else self._think_cloud_stream(cleaned_prompt, rag_context, on_status)
        )

        for text in stream_iter:
            emitted_chunks.append(text)
            yield text

        full_text = "".join(emitted_chunks)
        if rag_sources and "kaynak" not in full_text.casefold():
            formatted_sources = ", ".join(f"`{src}`" for src in rag_sources)
            suffix = f"\n\n---\n**Kaynaklar:** {formatted_sources}"
            full_text += suffix
            yield suffix

        if self.evolution_engine is not None and not is_local and full_text:
            self.evolution_engine.append_to_auto_dataset(
                instruction=cleaned_prompt,
                output=full_text,
            )

    def gather_context_for_prompt(self, query: str) -> str:
        """Planner/Executor aşamaları için semantik bellek ve RAG bağlamını toplar."""
        is_local = self.engine_mode == "local"
        sections: list[str] = []

        if self.memory_graph is not None:
            mem_block = self.memory_graph.format_top_k_for_prompt(
                query,
                top_k=5,
                max_chars=self.local_max_memory_chars if is_local else 2000,
            )
            if mem_block:
                sections.append(mem_block)
        elif self.long_term_memory is not None:
            mem_block = self.long_term_memory.format_for_system_instruction()
            if mem_block:
                if is_local:
                    mem_block = self._trim_text_budget(
                        mem_block, self.local_max_memory_chars
                    )
                sections.append(mem_block)

        if self.evolution_engine is not None:
            rules_block = self.evolution_engine.format_rules_for_prompt(
                top_k=10, max_chars=700 if is_local else 1200
            )
            if rules_block:
                sections.append(rules_block)
        else:
            from config import ENABLE_EVOLUTION, LEARNED_RULES_FILE

            if ENABLE_EVOLUTION and LEARNED_RULES_FILE.exists():
                try:
                    raw = json.loads(LEARNED_RULES_FILE.read_text(encoding="utf-8"))
                    active_rules = [
                        str(r.get("rule", "")).strip()
                        for r in raw.get("rules", [])
                        if r.get("active", True) and str(r.get("rule", "")).strip()
                    ][:10]
                    if active_rules:
                        joined = "\n".join(f"- {r}" for r in active_rules)
                        max_r = 700 if is_local else 1200
                        sections.append(
                            f"## Öğrenilen Davranış Kuralları\n{joined[:max_r]}"
                        )
                except Exception:
                    pass

        if self.knowledge_base is not None:
            search_res = self.knowledge_base.search(
                query, allow_remote_embeddings=not is_local
            )
            rag_block = self._format_rag_context(search_res)
            if rag_block:
                if is_local:
                    rag_block = self._trim_text_budget(
                        rag_block, self.local_max_rag_chars
                    )
                sections.append(rag_block)

        return "\n\n".join(sections)

    def record_external_turn(self, user_text: str, model_text: str) -> None:
        """Dış ajan motoru (ReasoningEngine) sonucunu oturum geçmişine işler."""
        self._record_turn_history(user_text, model_text)

    def stream_ephemeral(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """Ana sohbet geçmişini kirletmeden aktif motorda tek turluk akış yürütür."""
        temp = self.temperature if temperature is None else temperature
        if self.engine_mode == "local":
            _ensure_openai_sdk()
            try:
                stream = self._local_client.chat.completions.create(
                    model=self.local_model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temp,
                    stream=True,
                    extra_body={"keep_alive": self.local_keep_alive},
                )
                for chunk in stream:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    content = getattr(delta, "content", None) if delta else None
                    if isinstance(content, str) and content:
                        self.last_used_model = self.local_model_name
                        yield content
                return
            except (APIConnectionError, APITimeoutError, OSError, OpenAIError) as exc:
                if self._client is None:
                    raise BrainGenerationError(
                        f"Yerel model ({self.local_model_name}) hatası: {exc}"
                    ) from exc
                self.engine_mode = "cloud"

        if self._client is None:
            raise BrainGenerationError(
                "Bulut modu için geçerli GEMINI_API_KEY bulunamadı."
            )

        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temp,
        )
        last_exc: Exception | None = None
        for candidate_model in self._build_model_chain():
            for attempt in range(self.max_retries + 1):
                emitted = False
                try:
                    for chunk in self._client.models.generate_content_stream(
                        model=candidate_model,
                        contents=user_prompt,
                        config=cfg,
                    ):
                        text, _ = self._extract_chunk_text_and_calls(chunk)
                        if text:
                            emitted = True
                            self.last_used_model = candidate_model
                            yield text
                    return
                except genai_errors.APIError as exc:
                    last_exc = exc
                    if emitted or not self._is_retryable_api_error(exc):
                        raise BrainGenerationError(f"Gemini API hatası: {exc}") from exc
                    if attempt < self.max_retries:
                        time.sleep(self.retry_base_delay * (2**attempt))
                        continue
                    break
        raise BrainGenerationError(
            "Birincil ve yedek bulut modelleri yanıt veremedi."
        ) from last_exc

    def complete_ephemeral(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> str:
        """stream_ephemeral çıktısını tek metin olarak döndürür."""
        return "".join(
            self.stream_ephemeral(
                system_prompt, user_prompt, temperature=temperature
            )
        )

    def think(
        self,
        prompt: str,
        *,
        on_status: StatusCallback | None = None,
    ) -> str:
        """Akıcı yanıt parçalarını birleştirerek tek seferde tam yanıt döndürür."""
        return "".join(self.think_stream(prompt, on_status=on_status))
