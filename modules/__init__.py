"""Batu-AI Pro (v6) modül paketi — tüm ağır modüller PEP 562 ile tembel (lazy) yüklenir."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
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

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_path = _LAZY_EXPORTS.get(name)
    if mod_path is None:
        raise AttributeError(f"module 'modules' has no attribute {name!r}")
    mod = importlib.import_module(mod_path)
    value = getattr(mod, name)
    globals()[name] = value
    return value
