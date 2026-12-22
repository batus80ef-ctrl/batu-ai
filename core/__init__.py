"""Çekirdek v5/v6 ana modülleri — PEP 562 tembel (lazy) dışa aktarım."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    # core.brain
    "Brain": "core.brain",
    "BrainConfigurationError": "core.brain",
    "BrainError": "core.brain",
    "BrainGenerationError": "core.brain",
    # core.memory & core.long_term_memory & core.knowledge
    "MemoryError": "core.memory",
    "MemoryManager": "core.memory",
    "SessionData": "core.memory",
    "SessionNotFoundError": "core.memory",
    "SessionSummary": "core.memory",
    "LongTermMemory": "core.long_term_memory",
    "LongTermMemoryError": "core.long_term_memory",
    "MemoryFact": "core.long_term_memory",
    "IndexSyncReport": "core.knowledge",
    "IndexedDocument": "core.knowledge",
    "KnowledgeBase": "core.knowledge",
    "KnowledgeBaseError": "core.knowledge",
    "RetrievedChunk": "core.knowledge",
    "SearchResult": "core.knowledge",
    # core.tools
    "DEFAULT_TOOLS": "core.tools",
    "ToolInfo": "core.tools",
    "ensure_workspace_dir": "core.tools",
    "execute_python": "core.tools",
    "get_current_datetime": "core.tools",
    "get_tool_definitions": "core.tools",
    "inspect_project": "core.tools",
    "list_workspace_files": "core.tools",
    "read_workspace_file": "core.tools",
    "verify_python_code": "core.tools",
    "web_search": "core.tools",
    "write_workspace_file": "core.tools",
    # core diğer yardımcılar
    "AutoTestReport": "core.auto_tester",
    "AutoTester": "core.auto_tester",
    "BENCHMARK_QUESTIONS": "core.benchmark_suite",
    "BenchmarkQuestion": "core.benchmark_suite",
    "BenchmarkQuestionResult": "core.benchmark_suite",
    "BenchmarkReport": "core.benchmark_suite",
    "BenchmarkSuite": "core.benchmark_suite",
    "DaemonMonitor": "core.daemon_monitor",
    "SleepReport": "core.daemon_monitor",
    "DeepResearcher": "core.deep_research",
    "ResearchReport": "core.deep_research",
    "LanguageStat": "core.project_inspector",
    "ProjectInspector": "core.project_inspector",
    "ProjectInspectorError": "core.project_inspector",
    "ProjectReport": "core.project_inspector",
    "SynthesizedToolResult": "core.tool_synthesizer",
    "ToolSafetyError": "core.tool_synthesizer",
    "ToolSynthesizer": "core.tool_synthesizer",
    "validate_tool_ast": "core.tool_synthesizer",
    "LoadedModelInfo": "core.ui_enhancements",
    "OllamaRuntimeStatus": "core.ui_enhancements",
    "get_ollama_runtime_info": "core.ui_enhancements",
    "get_process_ram_mb": "core.ui_enhancements",
    "render_status_dashboard": "core.ui_enhancements",
    "render_telemetry": "core.ui_enhancements",
    # modules/ kanonik modülleri (tembel yüklenir)
    "GraphMemoryRecord": "modules.memory_graph",
    "MemoryGraph": "modules.memory_graph",
    "MemoryMatch": "modules.memory_graph",
    "ExecutionResult": "modules.sandbox_executor",
    "SandboxExecutor": "modules.sandbox_executor",
    "SelfHealResult": "modules.sandbox_executor",
    "extract_python_code": "modules.sandbox_executor",
    "ReasoningEngine": "modules.reasoning_engine",
    "should_use_deep_mode": "modules.reasoning_engine",
    "CouncilMode": "modules.council_mode",
    "CouncilResult": "modules.council_mode",
    "CouncilTurn": "modules.council_mode",
    "FetchedPage": "modules.web_researcher",
    "WebResearchOutcome": "modules.web_researcher",
    "WebResearcher": "modules.web_researcher",
    "WebSource": "modules.web_researcher",
    "append_learning_event": "modules.web_researcher",
    "fetch_and_clean": "modules.web_researcher",
    "fetch_page_details": "modules.web_researcher",
    "load_recent_learning_events": "modules.web_researcher",
    "needs_live_web_research": "modules.web_researcher",
    "sanitize_public_query": "modules.web_researcher",
    "search_web": "modules.web_researcher",
    "LearnNowResult": "modules.os_bridge",
    "OSBridge": "modules.os_bridge",
    "list_running_processes": "modules.os_bridge",
    "open_project_location": "modules.os_bridge",
    "read_clipboard_text": "modules.os_bridge",
    "EvolutionReport": "modules.self_evolution",
    "ExperienceRecord": "modules.self_evolution",
    "LearnedRule": "modules.self_evolution",
    "RegressionCaseResult": "modules.self_evolution",
    "SelfEvolutionEngine": "modules.self_evolution",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_path = _EXPORTS.get(name)
    if mod_path is None:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    mod = importlib.import_module(mod_path)
    value = getattr(mod, name)
    globals()[name] = value
    return value
