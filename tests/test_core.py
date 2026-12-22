"""Çekirdek v2 birim ve entegrasyon testleri."""

from __future__ import annotations

import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors
from google.genai import types
from openai import APIConnectionError
from rich.console import Console

import config
from training import dataset_builder
from core import (
    DEFAULT_TOOLS,
    AutoTester,
    BenchmarkSuite,
    Brain,
    BrainConfigurationError,
    BrainGenerationError,
    CouncilMode,
    DaemonMonitor,
    DeepResearcher,
    KnowledgeBase,
    LongTermMemory,
    MemoryError,
    MemoryGraph,
    MemoryManager,
    ProjectInspector,
    ReasoningEngine,
    SandboxExecutor,
    SelfEvolutionEngine,
    SessionNotFoundError,
    ToolSynthesizer,
    execute_python,
    get_current_datetime,
    get_tool_definitions,
    list_workspace_files,
    read_workspace_file,
    render_status_dashboard,
    render_telemetry,
    tools as core_tools,
    web_search,
    write_workspace_file,
)


class TestConfig(unittest.TestCase):
    """Yapılandırma ve .env yükleme testleri."""

    def test_default_model_is_configured(self) -> None:
        self.assertEqual(config.DEFAULT_MODEL, "gemini-4-hydrogen")
        self.assertEqual(
            config.FALLBACK_MODELS,
            ["gemini-3.5-flash-lite", "gemini-2.5-flash"],
        )
        self.assertEqual(config.EMBEDDING_MODEL, "text-embedding-004")
        self.assertEqual(config.ENGINE_MODE, "cloud")
        self.assertEqual(config.LOCAL_OLLAMA_URL, "http://localhost:11434/v1")
        self.assertEqual(config.LOCAL_MODEL_NAME, "batu-ai")
        self.assertEqual(config.LOCAL_KEEP_ALIVE, "30m")
        self.assertTrue(config.DEFAULT_SYSTEM_INSTRUCTION.strip())
        self.assertTrue(config.LOCAL_SYSTEM_INSTRUCTION.strip())

    def test_settings_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text(
                "GEMINI_API_KEY=test_key_123\nGEMINI_TEMPERATURE=0.4\n",
                encoding="utf-8",
            )
            with patch.dict("os.environ", {}, clear=True):
                settings = config.Settings.from_env(env_path=env_file)

            self.assertEqual(settings.api_key, "test_key_123")
            self.assertEqual(settings.model, "gemini-4-hydrogen")
            self.assertEqual(settings.temperature, 0.4)
            self.assertTrue(settings.has_valid_api_key())


class TestMemoryManager(unittest.TestCase):
    """MemoryManager JSON kaydetme, listeleme ve geri yükleme testleri."""

    def test_save_list_and_load_session_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manager = MemoryManager(sessions_dir=tmp_dir)
            session_id = manager.create_session_id()

            history = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Merhaba, mimariyi özetle.")],
                ),
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Modüler ")],
                ),
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="çekirdek yapı.")],
                ),
            ]

            saved_path = manager.save_session(
                session_id,
                history,
                model=config.DEFAULT_MODEL,
            )
            self.assertTrue(saved_path.exists())

            sessions = manager.list_sessions()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].session_id, session_id)
            self.assertEqual(sessions[0].turn_count, 2)
            self.assertEqual(sessions[0].title, "Merhaba, mimariyi özetle.")

            loaded = manager.load_session(session_id)
            self.assertEqual(loaded.session_id, session_id)
            self.assertEqual(loaded.model, config.DEFAULT_MODEL)
            self.assertEqual(len(loaded.history), 3)
            self.assertEqual(
                manager.extract_display_messages(loaded.history),
                [
                    ("user", "Merhaba, mimariyi özetle."),
                    ("model", "Modüler çekirdek yapı."),
                ],
            )

    def test_invalid_session_id_and_missing_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manager = MemoryManager(sessions_dir=tmp_dir)
            with self.assertRaises(MemoryError):
                manager.load_session("../gizli")
            with self.assertRaises(SessionNotFoundError):
                manager.load_session("olmayan_oturum_123")


class TestLongTermMemory(unittest.TestCase):
    """Uzun süreli bellek ekleme, tekilleştirme, çıkarım ve sıfırlama testleri."""

    def test_add_deduplicate_format_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem_file = Path(tmp_dir) / "ltm.json"
            ltm = LongTermMemory(memory_file=mem_file)

            first = ltm.add_fact(
                "Kullanıcı Python ile Çekirdek v2 geliştiriyor.",
                category="proje",
            )
            self.assertIsNotNone(first)

            dup = ltm.add_fact(
                "Kullanıcı python ile çekirdek v2 geliştiriyor",
                category="proje",
            )
            self.assertIsNone(dup)
            self.assertEqual(len(ltm.list_facts()), 1)

            formatted = ltm.format_for_system_instruction()
            self.assertIn("[proje]", formatted)
            self.assertIn("Çekirdek v2", formatted)

            removed = ltm.clear()
            self.assertEqual(removed, 1)
            self.assertEqual(ltm.list_facts(), [])

    @patch("core.long_term_memory.genai.Client")
    def test_extract_and_merge_from_user_message(
        self, mock_client_cls: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem_file = Path(tmp_dir) / "ltm.json"
            mock_client = mock_client_cls.return_value
            mock_client.models.generate_content.return_value = SimpleNamespace(
                text=json.dumps(
                    {
                        "new_facts": [
                            {
                                "category": "kimlik",
                                "fact": "Kullanıcının adı Batu.",
                                "replaces_id": None,
                            }
                        ]
                    }
                )
            )

            ltm = LongTermMemory("valid_key", memory_file=mem_file)
            added = ltm.extract_and_merge("Benim adım Batu.")
            self.assertEqual(len(added), 1)
            self.assertEqual(added[0].fact, "Kullanıcının adı Batu.")

            # Tekrar aynı mesaj gelirse yinelenmemeli
            reloaded = LongTermMemory("valid_key", memory_file=mem_file)
            self.assertEqual(len(reloaded.list_facts()), 1)


class TestKnowledgeBase(unittest.TestCase):
    """Bilgi bankası parçalama, vektör arama ve BM25 yedek arama testleri."""

    @patch("core.knowledge.genai.Client")
    def test_vector_indexing_and_cosine_search(
        self, mock_client_cls: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir) / "knowledge_base"
            kb_dir.mkdir()
            (kb_dir / "mimari.md").write_text(
                "# Çekirdek v2\n\nBrain sınıfı Gemini istemcisini ve yedek modelleri yönetir.",
                encoding="utf-8",
            )
            (kb_dir / "yardimci.py").write_text(
                "def topla(a: int, b: int) -> int:\n    return a + b\n",
                encoding="utf-8",
            )

            mock_client = mock_client_cls.return_value
            # 2 dosya x 1'er parça için ayrı ayrı embed_content çağrısı + 1 sorgu çağrısı
            mock_client.models.embed_content.side_effect = [
                SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])]),
                SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0, 1.0])]),
                SimpleNamespace(embeddings=[SimpleNamespace(values=[0.98, 0.05])]),
            ]

            kb = KnowledgeBase(
                "valid_key",
                knowledge_dir=kb_dir,
                vector_store_file=Path(tmp_dir) / "vector_store.json",
            )
            report = kb.sync_index()
            self.assertEqual(report.total_documents, 2)
            self.assertTrue(report.embeddings_ready)

            result = kb.search("Brain sınıfı ne iş yapar?", auto_sync=False)
            self.assertFalse(result.used_keyword_fallback)
            self.assertEqual(result.sources, ["mimari.md"])

    def test_bm25_keyword_fallback_without_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir) / "knowledge_base"
            kb_dir.mkdir()
            (kb_dir / "notlar.txt").write_text(
                "PostgreSQL bağlantı havuzu için pgbouncer yapılandırması kullanılır.",
                encoding="utf-8",
            )

            kb = KnowledgeBase(
                "",
                knowledge_dir=kb_dir,
                vector_store_file=Path(tmp_dir) / "vector_store.json",
            )
            report = kb.sync_index()
            self.assertEqual(report.total_documents, 1)
            self.assertFalse(report.embeddings_ready)

            result = kb.search("pgbouncer neden kullanılır?", auto_sync=False)
            self.assertTrue(result.used_keyword_fallback)
            self.assertEqual(result.sources, ["notlar.txt"])


class TestBrain(unittest.TestCase):
    """Brain istemci başlatma, streaming, retry/fallback ve RAG/bellek entegrasyon testleri."""

    def test_rejects_missing_or_placeholder_api_key(self) -> None:
        with self.assertRaises(BrainConfigurationError):
            Brain("")
        with self.assertRaises(BrainConfigurationError):
            Brain(config.API_KEY_PLACEHOLDER)

    @patch("core.brain.genai.Client")
    def test_streaming_history_and_tool_registration(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_chat = MagicMock()
        mock_chat.send_message_stream.return_value = iter(
            [
                SimpleNamespace(text="Merhaba "),
                SimpleNamespace(text=None),
                SimpleNamespace(text="dünya."),
            ]
        )
        sample_history = [
            types.Content(role="user", parts=[types.Part.from_text(text="Selam")]),
            types.Content(
                role="model", parts=[types.Part.from_text(text="Merhaba dünya.")]
            ),
        ]
        mock_chat.get_history.return_value = sample_history

        mock_client = mock_client_cls.return_value
        mock_client.chats.create.return_value = mock_chat

        brain = Brain("valid_test_key")
        chunks = list(brain.think_stream("Selam"))
        self.assertEqual(chunks, ["Merhaba ", "dünya."])
        self.assertEqual(brain.get_history(), sample_history)

        def ornek_arac(x: int) -> int:
            return x + 1

        brain.register_tool(ornek_arac)
        self.assertEqual(brain.tools, (ornek_arac,))
        self.assertEqual(mock_client.chats.create.call_count, 2)

    @patch("core.brain.time.sleep")
    @patch("core.brain.genai.Client")
    def test_retries_with_exponential_backoff_and_falls_back(
        self,
        mock_client_cls: MagicMock,
        mock_sleep: MagicMock,
    ) -> None:
        err_503 = genai_errors.ServerError(
            503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}}
        )
        err_429 = genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "quota",
                }
            },
        )

        primary_chat = MagicMock()
        primary_chat.get_history.return_value = []
        primary_chat.send_message_stream.side_effect = [err_503, err_429, err_503]

        fallback_history = [
            types.Content(role="user", parts=[types.Part.from_text(text="Test")]),
            types.Content(
                role="model",
                parts=[types.Part.from_text(text="Yedek model yanıtı.")],
            ),
        ]
        fallback_chat = MagicMock()
        fallback_chat.send_message_stream.return_value = iter(
            [SimpleNamespace(text="Yedek model yanıtı.")]
        )
        fallback_chat.get_history.return_value = fallback_history

        synced_primary_chat = MagicMock()
        synced_primary_chat.get_history.return_value = fallback_history

        mock_client = mock_client_cls.return_value
        mock_client.chats.create.side_effect = [
            primary_chat,
            primary_chat,
            primary_chat,
            fallback_chat,
            synced_primary_chat,
        ]

        statuses: list[str] = []
        brain = Brain("valid_test_key")
        result = brain.think("Test", on_status=statuses.append)

        self.assertEqual(result, "Yedek model yanıtı.")
        self.assertEqual(brain.last_used_model, "gemini-3.5-flash-lite")
        self.assertEqual(brain.get_history(), fallback_history)
        self.assertEqual(
            [call.args[0] for call in mock_sleep.call_args_list],
            [1.5, 3.0],
        )
        self.assertTrue(
            any("gemini-3.5-flash-lite" in msg for msg in statuses),
            statuses,
        )

    @patch("core.brain.time.sleep")
    @patch("core.brain.genai.Client")
    def test_non_retryable_error_fails_immediately(
        self,
        mock_client_cls: MagicMock,
        mock_sleep: MagicMock,
    ) -> None:
        err_400 = genai_errors.ClientError(
            400,
            {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad"}},
        )
        primary_chat = MagicMock()
        primary_chat.get_history.return_value = []
        primary_chat.send_message_stream.side_effect = err_400

        mock_client_cls.return_value.chats.create.return_value = primary_chat

        brain = Brain("valid_test_key")
        with self.assertRaises(BrainGenerationError):
            brain.think("Test")
        mock_sleep.assert_not_called()

    @patch("core.brain.genai.Client")
    def test_long_term_memory_and_rag_context_injection(
        self, mock_client_cls: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ltm = LongTermMemory(memory_file=Path(tmp_dir) / "ltm.json")
            ltm.add_fact("Kullanıcı mimari tasarım yapıyor.", category="proje")

            kb_dir = Path(tmp_dir) / "kb"
            kb_dir.mkdir()
            (kb_dir / "mimari.md").write_text(
                "Çekirdek v2 modülleri brain ve memory sınıflarından oluşur.",
                encoding="utf-8",
            )
            kb = KnowledgeBase(
                "",
                knowledge_dir=kb_dir,
                vector_store_file=Path(tmp_dir) / "vs.json",
            )
            kb.sync_index()

            mock_chat = MagicMock()
            mock_chat.get_history.return_value = []
            mock_chat.send_message_stream.return_value = iter(
                [SimpleNamespace(text="Sistem modülerdir.")]
            )
            mock_client_cls.return_value.chats.create.return_value = mock_chat

            brain = Brain(
                "valid_test_key",
                long_term_memory=ltm,
                knowledge_base=kb,
            )
            answer = brain.think("Çekirdek v2 modülleri nelerdir?")
            self.assertIn("Sistem modülerdir.", answer)
            self.assertIn("`mimari.md`", answer)

            call_kwargs = mock_chat.send_message_stream.call_args.kwargs
            turn_config = call_kwargs["config"]
            self.assertIn("Kullanıcı mimari tasarım yapıyor.", turn_config.system_instruction)
            self.assertIn("[Kaynak: mimari.md", turn_config.system_instruction)

    @patch("core.brain.genai.Client")
    def test_agentic_tool_loop_executes_and_respects_max_steps(
        self, mock_client_cls: MagicMock
    ) -> None:
        def hesapla(x: int) -> str:
            """Sayıyı ikiyle çarpar."""
            return str(x * 2)

        fc_call = types.FunctionCall(id="call_1", name="hesapla", args={"x": 21.0})
        fc_chunk = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(function_call=fc_call)],
                    )
                )
            ]
        )
        final_chunk = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text="Sonuç: 42")],
                    )
                )
            ]
        )

        mock_chat = MagicMock()
        mock_chat.get_history.return_value = []
        mock_chat.send_message_stream.side_effect = [
            iter([fc_chunk]),
            iter([final_chunk]),
        ]
        mock_client_cls.return_value.chats.create.return_value = mock_chat

        statuses: list[str] = []
        brain = Brain("valid_test_key", tools=[hesapla], max_tool_steps=5)
        answer = brain.think("21'in iki katı kaçtır?", on_status=statuses.append)

        self.assertEqual(answer, "Sonuç: 42")
        self.assertEqual(statuses, ["[Araç: hesapla(x=21.0)]"])
        self.assertEqual(mock_chat.send_message_stream.call_count, 2)

        second_call_arg = mock_chat.send_message_stream.call_args_list[1].args[0]
        self.assertEqual(
            second_call_arg[0].function_response.response,
            {"result": "42"},
        )

        # max_tool_steps=1 sınırı test edilir: 2. adımda tools devre dışı kalır
        mock_chat.send_message_stream.reset_mock()
        mock_chat.send_message_stream.side_effect = [
            iter([fc_chunk]),
            iter([final_chunk]),
        ]
        bounded_brain = Brain("valid_test_key", tools=[hesapla], max_tool_steps=1)
        bounded_answer = bounded_brain.think("Tekrar hesapla")
        self.assertEqual(bounded_answer, "Sonuç: 42")
        second_config = mock_chat.send_message_stream.call_args_list[1].kwargs["config"]
        self.assertIsNone(second_config.tools)

    @patch("core.brain.OpenAI")
    def test_local_mode_streams_offline_with_memory_and_rag(
        self, mock_openai_cls: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ltm = LongTermMemory(memory_file=Path(tmp_dir) / "ltm.json")
            ltm.add_fact("Kullanıcı offline test yapıyor.", category="test")

            kb_dir = Path(tmp_dir) / "kb"
            kb_dir.mkdir()
            (kb_dir / "yerel.md").write_text(
                "Ollama yerel sunucusu 11434 portunda çalışır.",
                encoding="utf-8",
            )
            kb = KnowledgeBase(
                "",
                knowledge_dir=kb_dir,
                vector_store_file=Path(tmp_dir) / "vs.json",
            )
            kb.sync_index(allow_remote_embeddings=False)

            mock_local = mock_openai_cls.return_value
            mock_local.chat.completions.create.return_value = iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content="Yerel yanıt. Kaynaklar: yerel.md",
                                    tool_calls=None,
                                )
                            )
                        ]
                    )
                ]
            )

            brain = Brain(
                "",
                engine_mode="local",
                long_term_memory=ltm,
                knowledge_base=kb,
            )
            with patch.object(
                ltm, "extract_and_merge_background"
            ) as mock_bg_extract:
                reply = brain.think("Ollama hangi portta çalışır?")
                mock_bg_extract.assert_not_called()

            self.assertIn("Yerel yanıt.", reply)
            self.assertEqual(brain.last_used_model, config.LOCAL_MODEL_NAME)
            self.assertEqual(len(brain.get_history()), 2)

            call_kwargs = mock_local.chat.completions.create.call_args.kwargs
            self.assertEqual(call_kwargs["extra_body"], {"keep_alive": "30m"})
            sent_messages = call_kwargs["messages"]
            self.assertIn("Batu-AI", sent_messages[0]["content"])
            self.assertIn(
                "Kullanıcı offline test yapıyor.", sent_messages[0]["content"]
            )
            self.assertIn("[Kaynak: yerel.md", sent_messages[0]["content"])

    @patch("core.brain.OpenAI")
    def test_local_context_budget_and_json_tool_bridge(
        self, mock_openai_cls: MagicMock
    ) -> None:
        def tarih_test() -> str:
            """Test tarihi döndürür."""
            return "2026-12-20"

        with tempfile.TemporaryDirectory() as tmp_dir:
            ltm = LongTermMemory(memory_file=Path(tmp_dir) / "ltm.json")
            for idx in range(10):
                ltm.add_fact(f"Kullanıcı detay bilgisi numara {idx} " + ("x" * 90), category="test")

            mock_local = mock_openai_cls.return_value
            mock_local.chat.completions.create.side_effect = [
                iter(
                    [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(
                                        content='<tool_call>{"name": "tarih_test", "arguments": {}}</tool_call>',
                                        tool_calls=None,
                                    )
                                )
                            ]
                        )
                    ]
                ),
                iter(
                    [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(
                                        content="Bugün 2026-12-20.",
                                        tool_calls=None,
                                    )
                                )
                            ]
                        )
                    ]
                ),
            ]

            brain = Brain(
                "",
                engine_mode="local",
                tools=[tarih_test],
                long_term_memory=ltm,
                local_max_memory_chars=250,
            )
            statuses: list[str] = []
            reply = brain.think("Bugün tarih ne?", on_status=statuses.append)

            self.assertIn("2026-12-20", reply)
            self.assertTrue(any("[Araç: tarih_test()]" in s for s in statuses), statuses)
            sys_msg = mock_local.chat.completions.create.call_args_list[0].kwargs["messages"][0]["content"]
            self.assertIn("bağlam sınırı nedeniyle kırpıldı", sys_msg)

    @patch("core.brain.OpenAI")
    @patch("core.brain.genai.Client")
    def test_local_failure_auto_falls_back_to_cloud(
        self,
        mock_client_cls: MagicMock,
        mock_openai_cls: MagicMock,
    ) -> None:
        mock_local = mock_openai_cls.return_value
        mock_local.with_options.return_value.models.list.side_effect = (
            APIConnectionError(request=MagicMock())
        )
        mock_local.chat.completions.create.side_effect = APIConnectionError(
            request=MagicMock()
        )

        cloud_chunk = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text="Buluttan yanıt.")],
                    )
                )
            ]
        )
        mock_chat = MagicMock()
        mock_chat.get_history.return_value = []
        mock_chat.send_message_stream.return_value = iter([cloud_chunk])
        mock_client_cls.return_value.chats.create.return_value = mock_chat

        brain = Brain("valid_key", engine_mode="cloud")
        ok, msg = brain.set_mode("yerel", check_health=True)
        self.assertFalse(ok)
        self.assertIn("bulut", msg.lower())
        self.assertEqual(brain.engine_mode, "cloud")

        # Eğer local mod aktifken Ollama düşerse otomatik cloud'a geçmeli
        brain.set_mode("local", check_health=False)
        statuses: list[str] = []
        reply = brain.think("Merhaba", on_status=statuses.append)
        self.assertEqual(reply, "Buluttan yanıt.")
        self.assertEqual(brain.engine_mode, "cloud")
        self.assertTrue(any("Uyarı:" in s for s in statuses), statuses)


class TestTools(unittest.TestCase):
    """Otonom ajan araçları ve workspace güvenlik testleri."""

    def test_tool_definitions_and_datetime(self) -> None:
        defs = get_tool_definitions(DEFAULT_TOOLS)
        self.assertEqual(len(defs), 10)
        names = {d.name for d in defs}
        self.assertIn("list_running_processes", names)
        self.assertIn("open_project_location", names)
        dt_str = get_current_datetime()
        self.assertRegex(dt_str, r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

    def test_workspace_sandbox_and_file_operations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws_dir = Path(tmp_dir) / "workspace"
            with patch.object(core_tools, "WORKSPACE_DIR", ws_dir):
                write_res = write_workspace_file("notlar/test.txt", "Merhaba v3")
                self.assertIn("Başarılı:", write_res)

                read_res = read_workspace_file("notlar/test.txt")
                self.assertEqual(read_res, "Merhaba v3")

                list_res = list_workspace_files()
                self.assertIn("notlar/test.txt", list_res)

                traversal = write_workspace_file("../disari.txt", "yasak")
                self.assertIn("Güvenlik ihlali", traversal)

                abs_blocked = read_workspace_file(str(Path(tmp_dir) / "disari.txt"))
                self.assertIn("Mutlak dosya yolları yasaktır", abs_blocked)

    def test_execute_python_subprocess_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws_dir = Path(tmp_dir) / "workspace"
            with patch.object(core_tools, "WORKSPACE_DIR", ws_dir):
                out = execute_python("print(6 * 7)")
                self.assertIn("Çıkış Kodu: 0", out)
                self.assertIn("42", out)

                with patch.object(core_tools, "PYTHON_EXEC_TIMEOUT", 1):
                    timeout_out = execute_python("import time; time.sleep(3)")
                    self.assertIn("zaman aşımı", timeout_out)

    @patch("core.tools.DDGS")
    def test_web_search_formats_results(self, mock_ddgs_cls: MagicMock) -> None:
        mock_ddgs_cls.return_value.text.return_value = [
            {
                "title": "Python Docs",
                "href": "https://docs.python.org",
                "body": "Official Python documentation.",
            }
        ]
        res = web_search("Python docs", max_results=3)
        self.assertIn("Python Docs", res)
        self.assertIn("https://docs.python.org", res)


class TestTrainingDatasetBuilder(unittest.TestCase):
    """Eğitim veri seti oluşturma, doğrulama ve istatistik testleri."""

    def test_seed_dataset_creation_dedup_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_path = Path(tmp_dir) / "dataset.jsonl"
            exit_code = dataset_builder.main(["--dosya", str(ds_path)])
            self.assertEqual(exit_code, 0)
            self.assertTrue(ds_path.exists())

            records, invalid = dataset_builder.load_jsonl(ds_path)
            self.assertEqual(invalid, 0)
            self.assertEqual(len(records), 25)

            # Tekrar çalıştırıldığında duplikat eklenmemeli
            dataset_builder.main(["--dosya", str(ds_path)])
            records_again, _ = dataset_builder.load_jsonl(ds_path)
            self.assertEqual(len(records_again), 25)

            stats = dataset_builder.compute_stats(records_again, invalid)
            self.assertEqual(stats.valid_records, 25)
            self.assertGreater(stats.avg_output_chars, 50.0)


class TestV5Modules(unittest.TestCase):
    """Çekirdek v5 (Sandbox, ReasoningEngine, MemoryGraph, ProjectInspector, UI) testleri."""

    def test_sandbox_self_healing_repairs_broken_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sandbox = SandboxExecutor(workspace_dir=Path(tmp_dir) / "ws")
            broken = "print(undefined_var + 10)"

            def fixer(code: str, stderr: str, attempt: int) -> str:
                self.assertIn("NameError", stderr)
                self.assertEqual(attempt, 1)
                return "undefined_var = 32\nprint(undefined_var + 10)"

            statuses: list[str] = []
            res = sandbox.execute_with_self_healing(
                broken, fix_callback=fixer, max_repairs=2, on_status=statuses.append
            )
            self.assertTrue(res.success)
            self.assertTrue(res.repaired)
            self.assertEqual(res.attempts, 2)
            self.assertEqual(res.execution.stdout, "42")
            formatted = sandbox.format_verified_output(res)
            self.assertIn("[Doğrulandı ✓]", formatted)
            self.assertTrue(any("Kum Havuzu" in s for s in statuses))

    def test_memory_graph_sync_and_semantic_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_file = Path(tmp_dir) / "ltm.json"
            db_file = Path(tmp_dir) / "mg.db"
            ltm = LongTermMemory(memory_file=json_file)
            ltm.add_fact("Kullanıcı Java Swing ile grafik arayüz geliştiriyor.", category="proje")
            ltm.add_fact("Kullanıcı C++20 ile TDOA sinyal işleme yapıyor.", category="teknik")

            graph = MemoryGraph(db_file=db_file, long_term_memory=ltm)
            try:
                graph.add_memory("Kullanıcının adı Batu'dur.", category="kimlik")
                matches = graph.search("Java Swing grafik")
                self.assertTrue(matches)
                self.assertIn("Java Swing", matches[0].record.fact)

                prompt_ctx = graph.format_top_k_for_prompt("TDOA C++20", top_k=5, max_chars=800)
                self.assertIn("TDOA", prompt_ctx)
                self.assertLessEqual(len(prompt_ctx), 800)
            finally:
                graph.close()

    def test_project_inspector_scans_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            proj = Path(tmp_dir) / "sample_proj"
            proj.mkdir()
            (proj / "app.py").write_text("print('hello')\nprint('world')\n", encoding="utf-8")
            (proj / "Main.java").write_text("class Main {}\n", encoding="utf-8")

            inspector = ProjectInspector()
            report = inspector.inspect(proj)
            self.assertEqual(report.total_files, 2)
            self.assertEqual(report.total_lines, 3)
            ctx = report.format_for_context()
            self.assertIn("Python", ctx)
            self.assertIn("Java", ctx)

    @patch("core.brain.genai.Client")
    def test_reasoning_engine_planner_executor_critic(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_chat = MagicMock()
        mock_chat.get_history.return_value = []
        mock_client = mock_client_cls.return_value
        mock_client.chats.create.return_value = mock_chat

        # Plan -> Executor (with python code) -> Critic (stream)
        mock_client.models.generate_content_stream.side_effect = [
            iter([SimpleNamespace(text="1. Hesapla\nPYTHON_SANDBOX_GEREKLI: EVET")]),
            iter([SimpleNamespace(text="```python\nprint(2**10 + 15 * 4)\n```")]),
            iter([SimpleNamespace(text="Elbette! Adımlar:\n1. 1024 + 60 = 1084.\nSonuç: 1084, 1080 değildir.")]),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            brain = Brain("valid_test_key")
            sandbox = SandboxExecutor(workspace_dir=Path(tmp_dir) / "ws")
            engine = ReasoningEngine(brain, sandbox=sandbox, max_repairs=2)

            statuses: list[str] = []
            answer = engine.run("2^10 + 15 * 4 = 1080 mi?", on_status=statuses.append)

            self.assertTrue(any("[Plan]" in s for s in statuses))
            self.assertTrue(any("[Doğrulama]" in s for s in statuses))
            self.assertTrue(any("[Yanıt]" in s for s in statuses))
            self.assertFalse(answer.startswith("Elbette"))
            self.assertIn("1084", answer)
            self.assertIn("[Doğrulandı ✓]", answer)

    @patch("core.ui_enhancements.get_ollama_runtime_info")
    @patch("core.brain.genai.Client")
    def test_ui_telemetry_and_status_dashboard(
        self, mock_client_cls: MagicMock, mock_ollama_info: MagicMock
    ) -> None:
        mock_client_cls.return_value.chats.create.return_value = MagicMock()
        from core.ui_enhancements import LoadedModelInfo, OllamaRuntimeStatus

        mock_ollama_info.return_value = OllamaRuntimeStatus(
            running=True,
            installed_models=["batu-ai:latest"],
            loaded_models=[LoadedModelInfo(name="batu-ai:latest", size_gb=4.7, vram_gb=0.0)],
        )
        buf = StringIO()
        test_console = Console(file=buf, force_terminal=False, width=120)
        brain = Brain("valid_test_key")
        render_telemetry(test_console, model="batu-ai", elapsed_s=1.2, memory_count=3)
        render_status_dashboard(
            test_console,
            brain=brain,
            memory_count=3,
            doc_count=1,
            chunk_count=4,
        )
        output = buf.getvalue()
        self.assertIn("Model: batu-ai | Süre: 1.2s | Bellek: 3 kayıt | Durum: OK", output)
        self.assertIn("batu-ai:latest: 4.70 GB RAM", output)


class TestSelfEvolution(unittest.TestCase):
    """SelfEvolutionEngine deneyim havuzu, kural çıkarımı ve /evrim rollback testleri."""

    def test_experience_rules_auto_dataset_and_prompt_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            evo = SelfEvolutionEngine(
                experience_file=root / "experience_buffer.jsonl",
                rules_file=root / "learned_rules.json",
                auto_dataset_file=root / "dataset_auto.jsonl",
                modelfile_path=root / "Modelfile",
                modelfile_backup_path=root / "Modelfile.bak",
            )

            evo.correct_last_turn(
                "Java Swing buton ekle",
                "Yanlış kütüphane önerildi.",
                "Java Swing arayüz kodlarında harici bağımlılık kullanma.",
            )
            sandbox = SandboxExecutor(
                workspace_dir=root / "ws",
                evolution_engine=evo,
            )
            heal_res = sandbox.execute_with_self_healing(
                "print(eksik_degisken)",
                fix_callback=lambda c, err, att: "eksik_degisken = 99\nprint(eksik_degisken)",
                max_repairs=1,
                prompt_context="Python ile eksik_degisken değerini yazdır.",
            )
            self.assertTrue(heal_res.success)

            exps = evo.load_experiences()
            self.assertEqual(len(exps), 2)

            rules = evo.get_top_rules()
            self.assertGreaterEqual(len(rules), 2)
            rules_prompt = evo.format_rules_for_prompt()
            self.assertIn("Öğrenilmiş Davranış Kuralları", rules_prompt)

            auto_ds = evo.load_auto_dataset()
            self.assertEqual(len(auto_ds), 2)
            # Kalite filtresi dolgu başlangıcını reddetmeli
            self.assertFalse(
                evo.append_to_auto_dataset(
                    instruction="Deneme sorusu?",
                    output="Elbette! İşte cevabınız burada yer almaktadır.",
                )
            )

    def test_evolution_promote_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            modelfile = root / "Modelfile"
            backup = root / "Modelfile.bak"
            original_content = 'FROM qwen2.5:7b\nSYSTEM """Test"""\nPARAMETER temperature 0.3\n\nMESSAGE user """eski"""\nMESSAGE assistant """eski yanit"""\n'
            modelfile.write_text(original_content, encoding="utf-8")

            evo = SelfEvolutionEngine(
                experience_file=root / "experience_buffer.jsonl",
                rules_file=root / "learned_rules.json",
                auto_dataset_file=root / "dataset_auto.jsonl",
                modelfile_path=modelfile,
                modelfile_backup_path=backup,
            )
            evo.correct_last_turn(
                "Matematik adımlarını göster",
                "1080",
                "Matematik sorularında önce ara adımları hesapla, sonucu sonda yaz.",
            )

            def fake_cli(args: list[str]) -> SimpleNamespace:
                return SimpleNamespace(returncode=0, stdout="success", stderr="")

            def passing_runner(model_name: str, prompt: str) -> str:
                if "1080" in prompt:
                    return "1024 + 60 = 1084."
                if "ortalamasını" in prompt:
                    return "def avg(xs):\n    return sum(xs) / len(xs)"
                return "Batu-AI'yım; analitik düşünme ortağın."

            ok_report = evo.run_evolution(
                candidate_runner=passing_runner,
                ollama_executor=fake_cli,
            )
            self.assertTrue(ok_report.success)
            self.assertTrue(ok_report.promoted)
            self.assertFalse(ok_report.rolled_back)
            self.assertTrue(backup.exists())
            self.assertIn("Matematik sorularında", modelfile.read_text(encoding="utf-8"))

            # Şimdi regresyon testi başarısız olsun -> Modelfile yedeğe dönmeli
            pre_fail_text = modelfile.read_text(encoding="utf-8")

            def failing_runner(model_name: str, prompt: str) -> str:
                return "Elbette! Yanıt veriyorum."

            fail_report = evo.run_evolution(
                candidate_runner=failing_runner,
                ollama_executor=fake_cli,
            )
            self.assertFalse(fail_report.success)
            self.assertFalse(fail_report.promoted)
            self.assertTrue(fail_report.rolled_back)
            self.assertEqual(modelfile.read_text(encoding="utf-8"), pre_fail_text)


class TestV6Modules(unittest.TestCase):
    """Modül 7-12 (ToolSynthesizer, CouncilMode, DeepResearcher, AutoTester, BenchmarkSuite, DaemonMonitor) testleri."""

    @patch("core.brain.genai.Client")
    def test_tool_synthesizer_ast_safety_and_persistence(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client_cls.return_value.chats.create.return_value = MagicMock()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dyn_dir = root / "tools" / "dynamic"
            brain = Brain("valid_test_key")
            sandbox = SandboxExecutor(workspace_dir=root / "ws")
            synth = ToolSynthesizer(
                brain=brain, sandbox=sandbox, dynamic_tools_dir=dyn_dir, project_root=root
            )

            # Yasaklı modül reddedilmeli
            bad = synth.register_and_test_tool(
                "kotu_arac",
                "import subprocess\ndef kotu_arac() -> str:\n    return 'x'\n",
            )
            self.assertFalse(bad.success)
            self.assertIn("Güvenlik denetimi", bad.error)

            # Güvenli araç üretilip test edilmeli ve brain.tools'a kaydolmalı
            good_code = (
                "from collections import Counter\n"
                "def kelime_sayaci(metin: str) -> str:\n"
                "    \"\"\"Kelime frekansını döndürür.\"\"\"\n"
                "    return str(dict(Counter(metin.lower().split())))\n"
                "if __name__ == '__main__':\n"
                "    assert 'elma' in kelime_sayaci('elma armut elma')\n"
            )
            good = synth.register_and_test_tool("kelime_sayaci", good_code)
            self.assertTrue(good.success, good.error)
            self.assertTrue(good.file_path.exists())
            self.assertIn("kelime_sayaci", [t.__name__ for t in brain.tools])

            persisted = synth.load_persisted_tools()
            self.assertEqual([f.__name__ for f in persisted], ["kelime_sayaci"])

    @patch("core.brain.genai.Client")
    def test_council_mode_and_deep_researcher(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_chat = MagicMock()
        mock_chat.get_history.return_value = []
        mock_client = mock_client_cls.return_value
        mock_client.chats.create.return_value = mock_chat

        mock_client.models.generate_content_stream.side_effect = [
            iter([SimpleNamespace(text="Mimar: Modüler RAG önerir.")]),
            iter([SimpleNamespace(text="Şüpheci: RAM maliyetine dikkat.")]),
            iter([SimpleNamespace(text="Yargıç: Hibrit RAG + küçük LoRA uygula.")]),
            iter([SimpleNamespace(text='{"sub_questions": ["Alt soru 1", "Alt soru 2"]}')]),
            iter([SimpleNamespace(text="## Rapor\nBulgu [Kaynak: dok.md]")]),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            kb_dir = root / "kb"
            kb_dir.mkdir()
            (kb_dir / "dok.md").write_text("Alt soru bilgi içeriği.", encoding="utf-8")
            kb = KnowledgeBase(
                "", knowledge_dir=kb_dir, vector_store_file=root / "vs.json"
            )
            kb.sync_index(allow_remote_embeddings=False)
            brain = Brain("valid_test_key", knowledge_base=kb)

            council = CouncilMode(brain)
            c_res = council.deliberate("RAG mı LoRA mı?")
            self.assertEqual(len(c_res.turns), 3)
            self.assertIn("Hibrit", c_res.final_decision)

            researcher = DeepResearcher(brain, kb, reports_dir=root / "reports")
            r_res = researcher.research("Alt soru", save=True, allow_web=False)
            self.assertTrue(r_res.saved_path.exists())
            self.assertIn("Rapor", r_res.markdown_report)

    @patch("core.brain.genai.Client")
    def test_auto_tester_executes_generated_python_tests(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = mock_client_cls.return_value
        mock_client.chats.create.return_value = MagicMock()
        mock_client.models.generate_content_stream.return_value = iter(
            [
                SimpleNamespace(
                    text=(
                        "```python\n"
                        "import unittest\n"
                        "from math_mod import bol\n"
                        "class TestBol(unittest.TestCase):\n"
                        "    def test_zero(self):\n"
                        "        with self.assertRaises(ValueError):\n"
                        "            bol(10, 0)\n"
                        "```"
                    )
                )
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            src = root / "math_mod.py"
            src.write_text(
                "def bol(a, b):\n    if b == 0:\n        raise ValueError('zero')\n    return a / b\n",
                encoding="utf-8",
            )
            brain = Brain("valid_test_key")
            tester = AutoTester(
                brain,
                sandbox=SandboxExecutor(workspace_dir=root / "ws"),
                workspace_dir=root / "ws",
            )
            rep = tester.generate_and_run(src)
            self.assertTrue(rep.execution is not None and rep.execution.ok)

    def test_benchmark_suite_scoring_and_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            hist_file = Path(tmp_dir) / "bench.jsonl"
            suite = BenchmarkSuite(history_file=hist_file)

            def mock_runner_v1(model: str, prompt: str) -> tuple[str, float, float]:
                if "1080" in prompt:
                    return "1024 + 60 = 1084.", 0.5, 10.0
                return "Yanlış cevap.", 0.5, 10.0

            def mock_runner_v2(model: str, prompt: str) -> tuple[str, float, float]:
                if "1080" in prompt:
                    return "1084", 0.5, 12.0
                if "1000" in prompt:
                    return "2000 kat artar.", 0.5, 12.0
                if "asetik" in prompt:
                    return "pH yaklaşık 2.87 olur.", 0.5, 12.0
                if "ArrayList" in prompt:
                    return "Bitişik dizi olduğu için CPU cache dostudur.", 0.5, 12.0
                if "scikit-learn" in prompt:
                    return "Pipeline ve ColumnTransformer kullanılmalıdır.", 0.5, 12.0
                if "std::span" in prompt:
                    return "Kopyasız görünüm ve join/stop_token sağlar.", 0.5, 12.0
                if "sitrik" in prompt:
                    return "NADH/NAD+ oranı arttığı için yavaşlar.", 0.5, 12.0
                if "ACE" in prompt:
                    return "Bradikinin birikimi öksürük yapar.", 0.5, 12.0
                if "tanıt" in prompt:
                    return "Batu-AI yapay zeka çekirdeğiyim.", 0.5, 12.0
                return "Geçici .tmp dosyasına yazılıp os.replace yapılır.", 0.5, 12.0

            rep1 = suite.run(runner=mock_runner_v1)
            self.assertEqual(rep1.passed_count, 1)
            self.assertIsNone(rep1.delta_percent)

            rep2 = suite.run(runner=mock_runner_v2)
            self.assertEqual(rep2.passed_count, 10)
            self.assertAlmostEqual(rep2.delta_percent, 90.0)

    def test_daemon_monitor_inspect_and_sleep_consolidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            bad_py = root / "broken.py"
            bad_py.write_text("def f(:\n    pass\n# TODO: düzelt\n", encoding="utf-8")

            findings = DaemonMonitor.inspect_file(bad_py, root)
            self.assertTrue(any("sözdizimi hatası" in f for f in findings))
            self.assertTrue(any("TODO" in f for f in findings))

            evo = SelfEvolutionEngine(
                experience_file=root / "exp.jsonl",
                rules_file=root / "rules.json",
                auto_dataset_file=root / "auto.jsonl",
            )
            evo.record_experience(
                task_type="critic_fix",
                prompt="Soru bir",
                flawed_attempt="Elbette! Cevap X.",
                error_or_critique="dolgu temizlendi",
                verified_solution="Doğru analitik yanıt uzunluğu yeterli.",
            )
            evo.record_experience(
                task_type="critic_fix",
                prompt="Soru bir",
                flawed_attempt="Elbette! Cevap X.",
                error_or_critique="dolgu temizlendi",
                verified_solution="Doğru analitik yanıt uzunluğu yeterli.",
            )
            sleep_rep = DaemonMonitor.run_sleep_consolidation(evo)
            self.assertEqual(sleep_rep.before_experiences, 2)
            self.assertEqual(sleep_rep.after_experiences, 1)
            self.assertGreaterEqual(sleep_rep.optimized_rules, 1)


class TestWebUI(unittest.TestCase):
    """FastAPI Web Komuta Merkezi (web_ui.py) uç nokta ve statik dosya testleri."""

    def test_web_ui_endpoints_and_sse_streaming(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        import web_ui
        from config import Settings

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            kb = root / "kb"
            kb.mkdir()
            (kb / "not.md").write_text("# Test\nPython FastAPI notu.", encoding="utf-8")

            test_settings = Settings(
                api_key="",
                engine_mode="local",
                local_ollama_url="http://127.0.0.1:11434/v1",
                local_model_name="batu-ai",
                local_keep_alive="30m",
                local_max_memory_chars=800,
                local_max_rag_chars=1600,
                local_max_history_turns=4,
                model="gemini-4-hydrogen",
                fallback_models=["gemini-2.5-flash"],
                memory_extractor_model="gemini-2.5-flash",
                embedding_model="text-embedding-004",
                temperature=0.3,
                system_instruction="Test system",
                local_system_instruction="Test local system",
                sessions_dir=root / "sessions",
                long_term_memory_file=root / "ltm.json",
                memory_graph_db_file=root / "mg.db",
                experience_buffer_file=root / "exp.jsonl",
                learned_rules_file=root / "rules.json",
                auto_dataset_file=root / "auto.jsonl",
                modelfile_path=root / "Modelfile",
                modelfile_backup_path=root / "Modelfile.bak",
                knowledge_base_dir=kb,
                vector_store_file=root / "vec.json",
                workspace_dir=root / "workspace",
                dynamic_tools_dir=root / "dynamic_tools",
                reports_dir=root / "reports",
                benchmark_history_file=root / "bench.jsonl",
                learning_events_file=root / "learnings.jsonl",
                watched_project_dirs=[kb],
            )
            container = web_ui.WebAppContainer(settings=test_settings)
            try:
                with patch.object(web_ui, "get_container", return_value=container):
                    client = TestClient(web_ui.app)

                    # Ana HTML ve statik dosyalar
                    r_idx = client.get("/")
                    self.assertEqual(r_idx.status_code, 200)
                    self.assertIn("Batu-AI Komuta Merkezi", r_idx.text)

                    r_css = client.get("/static/style.css")
                    self.assertEqual(r_css.status_code, 200)
                    self.assertIn("backdrop-filter", r_css.text)

                    r_js = client.get("/static/app.js")
                    self.assertEqual(r_js.status_code, 200)
                    self.assertIn("/api/chat/stream", r_js.text)

                    # /api/status
                    r_status = client.get("/api/status")
                    self.assertEqual(r_status.status_code, 200)
                    st = r_status.json()
                    self.assertEqual(st["engine_mode"], "local")
                    self.assertIn("system", st)
                    self.assertGreaterEqual(st["telemetry"]["tools_count"], 1)

                    # /api/memory
                    r_mem_add = client.post(
                        "/api/memory",
                        json={"fact": "Kullanıcı Web UI v6 test ediyor.", "category": "test"},
                    )
                    self.assertEqual(r_mem_add.status_code, 200)
                    r_mem_list = client.get("/api/memory")
                    self.assertEqual(r_mem_list.status_code, 200)
                    self.assertTrue(
                        any("Web UI v6" in m["fact"] for m in r_mem_list.json()["memories"])
                    )

                    # /api/upload
                    r_up = client.post(
                        "/api/upload",
                        files={"file": ("ornek.py", b"print('merhaba')", "text/x-python")},
                    )
                    self.assertEqual(r_up.status_code, 200)
                    fid = r_up.json()["file_id"]

                    # /api/chat/stream (SSE mock)
                    def fake_stream(prompt: str, *, on_status=None):
                        if on_status:
                            on_status("[Test Akış]")
                        container.brain.record_external_turn(prompt, "Test yanıtı.")
                        yield "Test "
                        yield "yanıtı."

                    with patch.object(container.brain, "think_stream", side_effect=fake_stream):
                        r_chat = client.post(
                            "/api/chat/stream",
                            json={"prompt": "Merhaba test", "mode": "chat", "file_ids": [fid]},
                        )
                        self.assertEqual(r_chat.status_code, 200)
                        self.assertIn('"type": "token"', r_chat.text)
                        self.assertIn('"type": "done"', r_chat.text)

                    # /api/sessions
                    r_sess = client.get("/api/sessions")
                    self.assertEqual(r_sess.status_code, 200)
                    sessions = r_sess.json()["sessions"]
                    self.assertGreaterEqual(len(sessions), 1)
                    sid = sessions[0]["session_id"]

                    r_load = client.get(f"/api/sessions/{sid}")
                    self.assertEqual(r_load.status_code, 200)
                    self.assertGreaterEqual(len(r_load.json()["messages"]), 2)

                    r_fb = client.post(
                        "/api/feedback",
                        json={"action": "approve", "prompt": "Soru", "response": "Test yanıtı doğru ve yeterli."},
                    )
                    self.assertEqual(r_fb.status_code, 200)

                    # /api/action/proje ve /api/action/uyku
                    r_proj = client.post("/api/action/proje", json={"path": str(kb)})
                    self.assertEqual(r_proj.status_code, 200)
                    self.assertEqual(r_proj.json()["report"]["total_files"], 1)

                    r_sleep = client.post("/api/action/uyku", json={})
                    self.assertEqual(r_sleep.status_code, 200)
                    self.assertIn("optimized_rules", r_sleep.json()["report"])

                    r_del = client.delete(f"/api/sessions/{sid}")
                    self.assertEqual(r_del.status_code, 200)
            finally:
                container.close()


class TestWebResearcherAndOSBridge(unittest.TestCase):
    """WebResearcher (canlı arama/temizleme/öğrenme) ve OSBridge (watchdog, pano, süreç, /ogren) testleri."""

    def test_sanitize_query_and_html_noise_cleaning(self) -> None:
        from core.web_researcher import fetch_page_details, sanitize_public_query

        dirty = r"C:\Users\batus\secret.env AIzaSySecretKey1234567890 Python 3.13 yeni özellikler"
        cleaned = sanitize_public_query(dirty)
        self.assertNotIn("batus", cleaned)
        self.assertNotIn("AIzaSySecretKey1234567890", cleaned)
        self.assertIn("Python 3.13 yeni özellikler", cleaned)

        sample_html = """
        <html><head><title>Python 3.13 Notes</title><style>.x{}</style></head>
        <body>
          <nav>Menu Home About</nav>
          <main><h1>Python 3.13 Features</h1><p>Free-threaded mode and improved interactive interpreter.</p><p>JIT compiler experimental support added in 3.13 release.</p></main>
          <script>alert('noise');</script>
          <footer>Copyright 2025</footer>
        </body></html>
        """
        mock_resp = MagicMock()
        mock_resp.text = sample_html
        mock_resp.headers = {"content-type": "text/html"}
        mock_resp.raise_for_status = MagicMock()

        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.get = MagicMock(return_value=mock_resp)

        with patch("core.web_researcher.httpx.Client", return_value=mock_client):
            page = fetch_page_details("https://docs.python.org/3.13/whatsnew/", max_chars=4000)

        self.assertTrue(page.ok)
        self.assertIn("Free-threaded mode", page.text)
        self.assertNotIn("Menu Home", page.text)
        self.assertNotIn("alert('noise')", page.text)
        self.assertNotIn("Copyright 2025", page.text)

    def test_web_researcher_saves_to_memory_and_dataset(self) -> None:
        from core.web_researcher import FetchedPage, WebResearcher, load_recent_learning_events

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            mg = MemoryGraph(
                db_file=root / "mg.db",
                json_memory_file=root / "ltm.json",
            )
            evo = SelfEvolutionEngine(
                experience_file=root / "exp.jsonl",
                rules_file=root / "rules.json",
                auto_dataset_file=root / "auto.jsonl",
            )
            try:
                researcher = WebResearcher(
                    brain=None,
                    memory_graph=mg,
                    evolution_engine=evo,
                    learning_events_file=root / "learn.jsonl",
                )
                statuses: list[str] = []

                def fake_search(q: str, n: int):
                    return [
                        {
                            "title": "What's New In Python 3.13",
                            "url": "https://docs.python.org/3.13/whatsnew/3.13.html",
                            "snippet": "Python 3.13 adds experimental free-threaded CPython.",
                        }
                    ]

                def fake_fetch(url: str, max_chars: int = 4000):
                    return FetchedPage(
                        ok=True,
                        url=url,
                        title="What's New In Python 3.13",
                        text="Python 3.13 introduces an experimental JIT and free-threaded mode (PEP 703).",
                    )

                outcome = researcher.research_and_learn(
                    "Python 3.13 yeni özellikler",
                    on_status=statuses.append,
                    search_fn=fake_search,
                    fetch_fn=fake_fetch,
                )
                self.assertTrue(any("[Aranıyor...]" in s for s in statuses))
                self.assertTrue(any("[Sayfa Okunuyor...]" in s for s in statuses))
                self.assertTrue(any("[Belleğe Kaydedildi ✓]" in s for s in statuses))
                self.assertTrue(outcome.saved_memory_facts)
                self.assertIn("https://docs.python.org/3.13/whatsnew/3.13.html", outcome.summary_markdown)
                self.assertTrue(outcome.saved_to_dataset)

                matches = mg.search("Python 3.13 free-threaded")
                self.assertTrue(matches)
                events = load_recent_learning_events(events_file=root / "learn.jsonl")
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["kind"], "web")
            finally:
                mg.close()

    def test_os_bridge_learn_ignore_rules_clipboard_and_processes(self) -> None:
        from core.os_bridge import (
            OSBridge,
            list_running_processes,
            open_project_location,
            read_clipboard_text,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ws = root / "ws"
            ws.mkdir()
            (ws / "node_modules").mkdir()
            ignored = ws / "node_modules" / "mod.py"
            ignored.write_text("x = 1\n", encoding="utf-8")
            valid_py = ws / "helper.py"
            valid_py.write_text("def hesapla(x):\n    return x * 2\n", encoding="utf-8")

            mg = MemoryGraph(db_file=root / "mg.db", json_memory_file=root / "ltm.json")
            evo = SelfEvolutionEngine(
                experience_file=root / "exp.jsonl",
                rules_file=root / "rules.json",
                auto_dataset_file=root / "auto.jsonl",
            )
            try:
                bridge = OSBridge(
                    memory_graph=mg,
                    evolution_engine=evo,
                    watched_dirs=[ws],
                    learning_events_file=root / "learn.jsonl",
                    debounce_seconds=0.1,
                )
                self.assertTrue(bridge.should_ignore_path(ignored))
                self.assertFalse(bridge.should_ignore_path(valid_py))
                self.assertTrue(bridge.index_file_path(valid_py))

                learn_res = bridge.learn_now("Java Swing projelerinde her zaman BorderLayout tercih et.")
                self.assertTrue(learn_res.memory_saved)
                self.assertTrue(learn_res.rule_saved)
                self.assertTrue(any("BorderLayout" in r.rule for r in evo.load_rules()))

                with patch("core.os_bridge.pyperclip.paste", return_value="ZeroDivisionError: division by zero"):
                    self.assertIn("ZeroDivisionError", read_clipboard_text())

                procs_out = list_running_processes(limit=3)
                self.assertIn("Sistem RAM:", procs_out)

                blocked = open_project_location(r"C:\Windows\System32", allowed_roots=[ws])
                self.assertIn("Güvenlik engeli", blocked)
            finally:
                mg.close()


if __name__ == "__main__":
    unittest.main()
