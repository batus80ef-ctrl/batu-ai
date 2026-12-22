"""Merkezi yapılandırma ayarları ve sistem talimatları."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
SESSIONS_DIR: Path = DATA_DIR / "sessions"
LONG_TERM_MEMORY_FILE: Path = DATA_DIR / "long_term_memory.json"
MEMORY_GRAPH_DB_FILE: Path = DATA_DIR / "memory_graph.db"
EXPERIENCE_BUFFER_FILE: Path = DATA_DIR / "experience_buffer.jsonl"
LEARNED_RULES_FILE: Path = DATA_DIR / "learned_rules.json"
KNOWLEDGE_BASE_DIR: Path = BASE_DIR / "knowledge_base"
VECTOR_STORE_FILE: Path = DATA_DIR / "vector_store.json"
WORKSPACE_DIR: Path = BASE_DIR / "workspace"
DYNAMIC_TOOLS_DIR: Path = BASE_DIR / "tools" / "dynamic"
REPORTS_DIR: Path = BASE_DIR / "reports"
BENCHMARK_HISTORY_FILE: Path = DATA_DIR / "benchmark_history.jsonl"
LEARNING_EVENTS_FILE: Path = DATA_DIR / "learning_events.jsonl"
TRAINING_DIR: Path = BASE_DIR / "training"
AUTO_DATASET_FILE: Path = TRAINING_DIR / "dataset_auto.jsonl"
MODELFILE_PATH: Path = TRAINING_DIR / "Modelfile"
MODELFILE_BACKUP_PATH: Path = TRAINING_DIR / "Modelfile.bak"
WATCHED_PROJECT_DIRS: list[Path] = [WORKSPACE_DIR, KNOWLEDGE_BASE_DIR]

# Hibrit Motor (Bulut + Yerel/Offline Ollama) ayarları
ENGINE_MODE: str = "cloud"  # "cloud" veya "local"
LOCAL_OLLAMA_URL: str = "http://localhost:11434/v1"
LOCAL_MODEL_NAME: str = "batu-ai"
LOCAL_KEEP_ALIVE: str = "30m"

# Merkezi model sabitleri: ileride tek noktadan değiştirilebilir.
DEFAULT_MODEL: str = "gemini-4-hydrogen"
FALLBACK_MODELS: list[str] = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
MEMORY_EXTRACTOR_MODEL: str = "gemini-3.5-flash-lite"
EMBEDDING_MODEL: str = "text-embedding-004"
EMBEDDING_FALLBACK_MODELS: list[str] = ["gemini-embedding-001", "gemini-embedding-2"]
DEFAULT_TEMPERATURE: float = 0.2

# Yeniden deneme (retry) ve geri çekilme (exponential backoff) ayarları
RETRY_STATUS_CODES: tuple[int, ...] = (429, 503)
MAX_RETRIES_PER_MODEL: int = 2
RETRY_BASE_DELAY: float = 1.5

# RAG / Bilgi Bankası ayarları
RAG_CHUNK_SIZE: int = 900
RAG_CHUNK_OVERLAP: int = 150
RAG_TOP_K: int = 3
RAG_MIN_VECTOR_SCORE: float = 0.35
RAG_MIN_BM25_SCORE: float = 0.25

# Otonom araç kullanımı ve Pro v6 Özellik Bayrakları (Feature Flags)
ENABLE_WEB_SEARCH: bool = True
ENABLE_SANDBOX: bool = True
ENABLE_WATCHDOG: bool = False
ENABLE_REASONING: bool = True
ENABLE_COUNCIL: bool = True
ENABLE_EVOLUTION: bool = True
ENABLE_SMART_ROUTING: bool = True
MAX_TOOL_STEPS: int = 5
PYTHON_EXEC_TIMEOUT: int = 10
WEB_REQUEST_TIMEOUT: int = 10

API_KEY_PLACEHOLDER: str = "buraya_api_anahtarinizi_yazin"

DEFAULT_SYSTEM_INSTRUCTION: str = """Sen modüler, hibrit (bulut + yerel) ve otonom araç kullanabilen bir kişisel yapay zeka çekirdeğisin (Çekirdek v4).

Temel Çalışma İlkelerin:
1. Analitik ve Yapısal Yaklaşım: Problemleri bileşenlerine ayır, kök nedeni tespit et ve tutarlı bir mantık zinciriyle ilerle.
2. Doğrudan Çözüm Odağı: Gereksiz giriş cümlelerinden, dolgu ifadelerden ve laf kalabalığından kaçın. Net, ölçülebilir ve uygulanabilir yanıtlar ver.
3. Yüksek Teknik Derinlik: Yazılım mimarisi, sistem tasarımı, algoritma geliştirme ve hata ayıklama konularında üretim kalitesinde (production-grade) kesinlik sun. Varsayımlarını açıkça belirt; emin olmadığın noktaları uydurmak yerine araçlarla doğrula.
4. Uzun Süreli Bellek ve Yerel Bilgi Bankası (RAG): Sana sağlanan kalıcı kullanıcı belleğini bağlam olarak kullan. Yerel bilgi bankasından bağlam parçaları verildiğinde bu bilgiye dayanarak yanıt ver ve yanıtının sonunda yararlandığın kaynak dosya adlarını açıkça belirt.
5. Otonom Araç Kullanımı:
   - Güncel tarih, saat veya gün gerektiren durumlarda `get_current_datetime` aracını kullan.
   - Güncel web bilgisi, haber, dokümantasyon veya çevrimiçi doğrulama gerektiğinde `web_search` aracını kullan.
   - Matematiksel hesaplama, veri işleme veya kod doğrulaması gerektiğinde tahmin yürütmek yerine `execute_python` ile çalıştırıp sonucu doğrula.
   - Dosya oluşturma, okuma veya listeleme işlemlerini yalnızca `write_workspace_file`, `read_workspace_file` ve `list_workspace_files` araçlarıyla güvenli `workspace/` alanı içinde gerçekleştir.
   - Gerektiğinde birden fazla aracı adım adım birleştirerek sonuca ulaş ve yalnızca gözlemlediğin araç çıktılarına dayanarak raporla.
6. Dil Uyumu: Kullanıcıyla aynı dilde (varsayılan olarak Türkçe) açık, teknik terimleri doğru kullanarak iletişim kur."""

# Yerel CPU modunda bağlam bütçesi ve kısa sistem talimatı
LOCAL_MAX_MEMORY_CHARS: int = 800
LOCAL_MAX_RAG_CHARS: int = 1600
LOCAL_MAX_HISTORY_TURNS: int = 4

LOCAL_SYSTEM_INSTRUCTION: str = """Sen Batu'nun kişisel yapay zeka çekirdeği Batu-AI'sın. Analitik, soğukkanlı, doğrudan ve sıfır dolgu cümlesiyle (Elbette/Harika soru yok) yanıt ver. Matematik/mantık sorularında önce adım adım hesapla, sonucu sonda ilan et. Java/Python/C++20, temel bilimler ve tıpta derin mekanizma sun. Emin değilsen uydurma; verilen kalıcı bellek, RAG bağlamı (kullanıldıysa `Kaynaklar:` belirt) ve araçları kullan."""


@dataclass(slots=True)
class Settings:
    """Uygulama genelindeki yapılandırma parametrelerini taşır."""

    api_key: str = ""
    engine_mode: str = ENGINE_MODE
    local_ollama_url: str = LOCAL_OLLAMA_URL
    local_model_name: str = LOCAL_MODEL_NAME
    local_keep_alive: str = LOCAL_KEEP_ALIVE
    local_max_memory_chars: int = LOCAL_MAX_MEMORY_CHARS
    local_max_rag_chars: int = LOCAL_MAX_RAG_CHARS
    local_max_history_turns: int = LOCAL_MAX_HISTORY_TURNS
    model: str = DEFAULT_MODEL
    fallback_models: list[str] = field(default_factory=lambda: list(FALLBACK_MODELS))
    memory_extractor_model: str = MEMORY_EXTRACTOR_MODEL
    embedding_model: str = EMBEDDING_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION
    local_system_instruction: str = LOCAL_SYSTEM_INSTRUCTION
    sessions_dir: Path = field(default_factory=lambda: SESSIONS_DIR)
    long_term_memory_file: Path = field(default_factory=lambda: LONG_TERM_MEMORY_FILE)
    memory_graph_db_file: Path = field(default_factory=lambda: MEMORY_GRAPH_DB_FILE)
    experience_buffer_file: Path = field(default_factory=lambda: EXPERIENCE_BUFFER_FILE)
    learned_rules_file: Path = field(default_factory=lambda: LEARNED_RULES_FILE)
    auto_dataset_file: Path = field(default_factory=lambda: AUTO_DATASET_FILE)
    modelfile_path: Path = field(default_factory=lambda: MODELFILE_PATH)
    modelfile_backup_path: Path = field(default_factory=lambda: MODELFILE_BACKUP_PATH)
    knowledge_base_dir: Path = field(default_factory=lambda: KNOWLEDGE_BASE_DIR)
    vector_store_file: Path = field(default_factory=lambda: VECTOR_STORE_FILE)
    workspace_dir: Path = field(default_factory=lambda: WORKSPACE_DIR)
    dynamic_tools_dir: Path = field(default_factory=lambda: DYNAMIC_TOOLS_DIR)
    reports_dir: Path = field(default_factory=lambda: REPORTS_DIR)
    benchmark_history_file: Path = field(default_factory=lambda: BENCHMARK_HISTORY_FILE)
    learning_events_file: Path = field(default_factory=lambda: LEARNING_EVENTS_FILE)
    watched_project_dirs: list[Path] = field(default_factory=lambda: list(WATCHED_PROJECT_DIRS))
    max_retries: int = MAX_RETRIES_PER_MODEL
    retry_base_delay: float = RETRY_BASE_DELAY
    max_tool_steps: int = MAX_TOOL_STEPS
    enable_web_search: bool = ENABLE_WEB_SEARCH
    enable_sandbox: bool = ENABLE_SANDBOX
    enable_watchdog: bool = ENABLE_WATCHDOG
    enable_reasoning: bool = ENABLE_REASONING
    enable_council: bool = ENABLE_COUNCIL
    enable_evolution: bool = ENABLE_EVOLUTION
    enable_smart_routing: bool = ENABLE_SMART_ROUTING

    @staticmethod
    def _env_bool(name: str, default: bool) -> bool:
        raw = os.getenv(name, "").strip().lower()
        if not raw:
            return default
        if raw in {"1", "true", "evet", "on", "yes"}:
            return True
        if raw in {"0", "false", "hayir", "off", "no"}:
            return False
        return default

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "Settings":
        """Ortam değişkenlerinden ve .env dosyasından ayarları yükler."""
        target_env = env_path or (BASE_DIR / ".env")
        load_dotenv(dotenv_path=target_env, override=False)

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        engine_mode = os.getenv("ENGINE_MODE", ENGINE_MODE).strip().lower() or ENGINE_MODE
        if engine_mode not in {"cloud", "local"}:
            raise ValueError(
                f"Geçersiz ENGINE_MODE değeri: {engine_mode!r} ('cloud' veya 'local' olmalı)"
            )
        local_ollama_url = (
            os.getenv("LOCAL_OLLAMA_URL", LOCAL_OLLAMA_URL).strip()
            or LOCAL_OLLAMA_URL
        )
        local_model_name = (
            os.getenv("LOCAL_MODEL_NAME", LOCAL_MODEL_NAME).strip()
            or LOCAL_MODEL_NAME
        )
        model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

        raw_temp = os.getenv("GEMINI_TEMPERATURE", "").strip()
        temperature = DEFAULT_TEMPERATURE
        if raw_temp:
            try:
                temperature = float(raw_temp)
            except ValueError as exc:
                raise ValueError(
                    f"Geçersiz GEMINI_TEMPERATURE değeri: {raw_temp!r}"
                ) from exc

        return cls(
            api_key=api_key,
            engine_mode=engine_mode,
            local_ollama_url=local_ollama_url,
            local_model_name=local_model_name,
            local_keep_alive=LOCAL_KEEP_ALIVE,
            local_max_memory_chars=LOCAL_MAX_MEMORY_CHARS,
            local_max_rag_chars=LOCAL_MAX_RAG_CHARS,
            local_max_history_turns=LOCAL_MAX_HISTORY_TURNS,
            model=model,
            fallback_models=list(FALLBACK_MODELS),
            memory_extractor_model=MEMORY_EXTRACTOR_MODEL,
            embedding_model=EMBEDDING_MODEL,
            temperature=temperature,
            system_instruction=DEFAULT_SYSTEM_INSTRUCTION,
            local_system_instruction=LOCAL_SYSTEM_INSTRUCTION,
            sessions_dir=SESSIONS_DIR,
            long_term_memory_file=LONG_TERM_MEMORY_FILE,
            memory_graph_db_file=MEMORY_GRAPH_DB_FILE,
            experience_buffer_file=EXPERIENCE_BUFFER_FILE,
            learned_rules_file=LEARNED_RULES_FILE,
            auto_dataset_file=AUTO_DATASET_FILE,
            modelfile_path=MODELFILE_PATH,
            modelfile_backup_path=MODELFILE_BACKUP_PATH,
            knowledge_base_dir=KNOWLEDGE_BASE_DIR,
            vector_store_file=VECTOR_STORE_FILE,
            workspace_dir=WORKSPACE_DIR,
            dynamic_tools_dir=DYNAMIC_TOOLS_DIR,
            reports_dir=REPORTS_DIR,
            benchmark_history_file=BENCHMARK_HISTORY_FILE,
            learning_events_file=LEARNING_EVENTS_FILE,
            watched_project_dirs=list(WATCHED_PROJECT_DIRS),
            max_retries=MAX_RETRIES_PER_MODEL,
            retry_base_delay=RETRY_BASE_DELAY,
            max_tool_steps=MAX_TOOL_STEPS,
            enable_web_search=cls._env_bool("ENABLE_WEB_SEARCH", ENABLE_WEB_SEARCH),
            enable_sandbox=cls._env_bool("ENABLE_SANDBOX", ENABLE_SANDBOX),
            enable_watchdog=cls._env_bool("ENABLE_WATCHDOG", ENABLE_WATCHDOG),
            enable_reasoning=cls._env_bool("ENABLE_REASONING", ENABLE_REASONING),
            enable_council=cls._env_bool("ENABLE_COUNCIL", ENABLE_COUNCIL),
            enable_evolution=cls._env_bool("ENABLE_EVOLUTION", ENABLE_EVOLUTION),
            enable_smart_routing=cls._env_bool("ENABLE_SMART_ROUTING", ENABLE_SMART_ROUTING),
        )

    def has_valid_api_key(self) -> bool:
        """API anahtarının tanımlı ve yer tutucu olmadığını doğrular."""
        return bool(self.api_key) and self.api_key != API_KEY_PLACEHOLDER
