"""Çekirdek v5 — Otonom Mühendislik & Bilim Çekirdeği terminal sohbet arayüzü."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from typing import NoReturn

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from config import Settings
from core import (
    DEFAULT_TOOLS,
    Brain,
    BrainConfigurationError,
    BrainGenerationError,
    KnowledgeBase,
    KnowledgeBaseError,
    LongTermMemory,
    LongTermMemoryError,
    MemoryError,
    MemoryGraph,
    MemoryManager,
    ensure_workspace_dir,
    get_tool_definitions,
    render_status_dashboard,
    render_telemetry,
)

console = Console()


def render_banner(
    brain: Brain,
    session_id: str,
    *,
    fact_count: int = 0,
    doc_count: int = 0,
) -> None:
    """Başlangıç bilgi panelini ve komut özetini ekrana basar."""
    mode_label = (
        "BULUT (Cloud)" if brain.engine_mode == "cloud" else "YEREL (Offline)"
    )
    header = Text()
    header.append(
        "Çekirdek v5 – Otonom Mühendislik & Bilim Çekirdeği\n",
        style="bold cyan",
    )
    header.append("Mod: ", style="dim")
    header.append(
        mode_label,
        style="bold green" if brain.engine_mode == "cloud" else "bold yellow",
    )
    header.append("  |  Model: ", style="dim")
    header.append(f"{brain.active_model}", style="bold green")
    if brain.engine_mode == "cloud" and brain.fallback_models:
        header.append(
            f" (Yedek: {', '.join(brain.fallback_models)})", style="dim"
        )
    header.append("  |  Oturum: ", style="dim")
    header.append(f"{session_id}\n", style="bold yellow")
    header.append("Bellek: ", style="dim")
    header.append(f"{fact_count} kayıt", style="green")
    header.append("  |  Bilgi Bankası: ", style="dim")
    header.append(f"{doc_count} belge", style="green")
    header.append("  |  Araçlar: ", style="dim")
    header.append(f"{len(brain.tools)} aktif\n", style="green")
    header.append("Komutlar: ", style="dim")
    for idx, cmd in enumerate(
        (
            "/derin",
            "/konsey",
            "/arastir",
            "/pano",
            "/ogren",
            "/test-yaz",
            "/benchmark",
            "/izle",
            "/uyku",
            "/proje",
            "/durum",
            "/hafiza",
            "/evrim",
            "/arac-uret",
            "/belgeler",
            "/araclar",
            "/mod",
            "/yeni",
            "/gecmis",
            "/temizle",
            "/yardim",
            "/cikis",
        )
    ):
        if idx > 0:
            header.append("  ")
        header.append(cmd, style="bold magenta")

    console.print(Panel(header, border_style="cyan", padding=(0, 2)))


def render_help() -> None:
    """Kullanılabilir terminal komutlarını tablo halinde gösterir."""
    table = Table(title="Kullanılabilir Komutlar (Çekirdek v5)", border_style="magenta")
    table.add_column("Komut", style="bold magenta", no_wrap=True)
    table.add_column("Açıklama", style="white")
    table.add_row("/derin <soru>", "Plan -> Doğrulama (Kum Havuzu) -> Eleştir (Critic) 3 fazlı ajan döngüsünü çalıştırır.")
    table.add_row("/konsey <soru>", "Mimar -> Performans/Şüpheci -> Yargıç 3'lü uzman tartışma konseyini çalıştırır.")
    table.add_row("/arastir <konu>", "Canlı web'de arar, sayfaları okuyup sentezler ve belleğe kaydeder (--kaydet ile dosyalar).")
    table.add_row("/pano <soru>", "Windows panosundaki (clipboard) son metni/kodu okuyup doğrudan analiz eder.")
    table.add_row("/ogren <bilgi>", "Verilen bilgiyi/kuralı anında semantik belleğe ve learned_rules.json'a kaydeder.")
    table.add_row("/test-yaz <dosya>", "Python/Java/C++20 dosyası için sınır-durum testleri üretir ve Python'da çalıştırır.")
    table.add_row("/benchmark", "batu-ai üzerinde 10 soruluk sınavı koşturup hız ve gelişim yüzdesini raporlar.")
    table.add_row("/izle <yol|durdur>", "Proje klasörünü arka planda izleyip sözdizimi hatası / TODO bildirimleri üretir.")
    table.add_row("/uyku", "Deneyim havuzunu temizler, kuralları optimize eder ve otomatik veri setini hazırlar.")
    table.add_row("/arac-uret <ad>|<açık.>", "Yeni Python aracı üretir, kum havuzunda test eder ve /araclar'a kalıcı ekler.")
    table.add_row("/proje <yol>", "Yerel proje ağacı, dil/satır metrikleri ve Git durumunu inceleyip modele bağlam verir.")
    table.add_row("/durum", "Ollama servisi, aktif model, RAM/VRAM, bellek ve araçların özet panosunu gösterir.")
    table.add_row("/hafiza", "Semantik uzun süreli bellekteki tüm kayıtları listeler.")
    table.add_row("/hafiza ekle <bilgi>", "Kalıcı belleğe yeni bilgi ekler.")
    table.add_row("/hafiza ara <sorgu>", "Semantik (TF-IDF + n-gram) arama ile en alakalı bellek kayıtlarını bulur.")
    table.add_row("/hafiza temizle", "Uzun süreli bellekteki tüm kayıtları sıfırlar.")
    table.add_row("/begen", "Son yanıtı yüksek öncelikli deneyim olarak kaydeder (eşanlam: /kaydet).")
    table.add_row("/duzelt <cevap>", "Son yanıtı düzelterek deneyim havuzuna ve öğrenilmiş kurallara işler.")
    table.add_row("/evrim", "Modelfile yedeği alıp aday modeli test eder; geçerse batu-ai'yi günceller.")
    table.add_row("/belgeler", "knowledge_base/ içindeki belgeleri tarar, indeksler ve listeler.")
    table.add_row("/araclar", "Sistemde aktif olan otonom ajan araçlarını ve açıklamalarını listeler.")
    table.add_row("/mod", "Aktif motor modunu ve model adını gösterir.")
    table.add_row("/mod bulut", "Bulut tabanlı Gemini motoruna geçer.")
    table.add_row("/mod yerel", "İnternetsiz çalışan yerel Ollama modeline geçer.")
    table.add_row("/yeni", "Mevcut oturumu kaydeder ve sıfırdan yeni sohbet başlatır.")
    table.add_row("/gecmis", "Kayıtlı oturumları listeler ve seçilen oturumu geri yükler.")
    table.add_row("/temizle", "Terminal ekranını temizler.")
    table.add_row("/yardim", "Bu yardım tablosunu gösterir.")
    table.add_row("/cikis", "Oturumu kaydedip uygulamadan güvenli çıkış yapar.")
    console.print(table)


def save_if_non_empty(
    memory: MemoryManager,
    brain: Brain,
    session_id: str,
) -> None:
    """Aktif oturumda konuşma varsa diske kaydeder."""
    history = brain.get_history(curated=True)
    if not history:
        return
    try:
        memory.save_session(
            session_id,
            history,
            model=brain.last_used_model or brain.active_model,
        )
    except MemoryError as exc:
        console.print(f"[bold red]Oturum kayıt hatası:[/] {exc}")


def handle_history_command(
    memory: MemoryManager,
    brain: Brain,
    current_session_id: str,
) -> str:
    """Kayıtlı oturumları listeler ve kullanıcının seçtiği oturumu yükler."""
    sessions = memory.list_sessions()
    if not sessions:
        console.print("[yellow]Henüz kayıtlı bir oturum bulunmuyor.[/]")
        return current_session_id

    table = Table(title="Kayıtlı Oturumlar", border_style="cyan")
    table.add_column("#", style="bold cyan", justify="right", no_wrap=True)
    table.add_column("Oturum ID", style="yellow", no_wrap=True)
    table.add_column("Başlık", style="white")
    table.add_column("Mesaj", justify="right", style="green")
    table.add_column("Güncelleme", style="dim", no_wrap=True)

    for idx, item in enumerate(sessions, start=1):
        marker = " *" if item.session_id == current_session_id else ""
        table.add_row(
            str(idx),
            f"{item.session_id}{marker}",
            item.title,
            str(item.turn_count),
            item.updated_at.replace("T", " "),
        )

    console.print(table)
    choice = Prompt.ask(
        "[cyan]Yüklenecek oturum numarası veya ID[/] (iptal için Enter)",
        default="",
        console=console,
    ).strip()

    if not choice:
        return current_session_id

    target_id = choice
    if choice.isdigit():
        index = int(choice) - 1
        if 0 <= index < len(sessions):
            target_id = sessions[index].session_id
        else:
            console.print("[red]Geçersiz oturum numarası.[/]")
            return current_session_id

    try:
        loaded = memory.load_session(target_id)
    except MemoryError as exc:
        console.print(f"[bold red]Oturum yüklenemedi:[/] {exc}")
        return current_session_id

    save_if_non_empty(memory, brain, current_session_id)
    brain.reset_session(history=loaded.history)

    console.print(
        Panel(
            f"[bold green]Oturum yüklendi:[/] {loaded.title} ([yellow]{loaded.session_id}[/])",
            border_style="green",
        )
    )

    messages = memory.extract_display_messages(loaded.history)
    if messages:
        console.print("[dim]--- Son mesajlar ---[/]")
        for role, text in messages[-6:]:
            if role == "user":
                console.print(f"[bold blue]Sen:[/] {text}")
            else:
                console.print("[bold green]Asistan:[/]")
                console.print(Markdown(text))
        console.print("[dim]--------------------[/]")

    return loaded.session_id


def handle_memory_command(
    long_term_memory: LongTermMemory,
    memory_graph: MemoryGraph,
    subcommand: str = "",
) -> None:
    """Semantik uzun süreli belleği listeler, ekler, arar veya temizler."""
    long_term_memory.wait_for_pending(timeout=2.0)
    memory_graph.sync_from_long_term_memory()
    cleaned = subcommand.strip()
    lowered = cleaned.lower()

    if lowered == "temizle":
        try:
            removed = memory_graph.clear()
            console.print(
                f"[bold green]Uzun süreli bellek temizlendi[/] ({removed} kayıt silindi)."
            )
        except LongTermMemoryError as exc:
            console.print(f"[bold red]Bellek temizleme hatası:[/] {exc}")
        return

    if lowered == "ekle" or lowered.startswith("ekle "):
        fact_text = cleaned[len("ekle") :].strip()
        if not fact_text:
            console.print("[yellow]Kullanım:[/] /hafiza ekle <kalıcı bilgi>")
            return
        added = memory_graph.add_memory(fact_text, category="kullanici")
        if added is None:
            console.print("[yellow]Bu bilgi bellekte zaten mevcut veya boş.[/]")
        else:
            console.print(
                f"[bold green]Belleğe kaydedildi[/] ([magenta]{added.category}[/]): {added.fact}"
            )
        return

    if lowered == "ara" or lowered.startswith("ara "):
        query = cleaned[len("ara") :].strip()
        if not query:
            console.print("[yellow]Kullanım:[/] /hafiza ara <sorgu>")
            return
        matches = memory_graph.search(query, top_k=5)
        if not matches:
            console.print(f"[yellow]'{query}' için eşleşen bellek kaydı bulunamadı.[/]")
            return
        table = Table(
            title=f"Semantik Bellek Arama Sonuçları: '{query}'",
            border_style="cyan",
        )
        table.add_column("#", style="bold cyan", justify="right", no_wrap=True)
        table.add_column("Skor", style="green", justify="right", no_wrap=True)
        table.add_column("Kategori", style="magenta", no_wrap=True)
        table.add_column("Bilgi", style="white")
        for idx, match in enumerate(matches, start=1):
            table.add_row(
                str(idx),
                f"{match.score:.3f}",
                match.record.category,
                match.record.fact,
            )
        console.print(table)
        return

    records = memory_graph.list_memories()
    if not records:
        console.print(
            "[yellow]Uzun süreli bellekte henüz kayıtlı bilgi bulunmuyor.[/]"
        )
        return

    table = Table(title="Semantik Uzun Süreli Bellek", border_style="green")
    table.add_column("#", style="bold cyan", justify="right", no_wrap=True)
    table.add_column("Kategori", style="magenta", no_wrap=True)
    table.add_column("Bilgi", style="white")
    table.add_column("Kayıt", style="dim", no_wrap=True)

    for idx, rec in enumerate(records, start=1):
        table.add_row(
            str(idx),
            rec.category,
            rec.fact,
            rec.created_at.replace("T", " "),
        )
    console.print(table)


def handle_documents_command(
    knowledge_base: KnowledgeBase,
    *,
    allow_remote_embeddings: bool = True,
) -> None:
    """knowledge_base/ klasörünü tarar, indeksler ve belgeleri tablo halinde gösterir."""
    try:
        with console.status(
            "[cyan]Bilgi bankası taranıyor ve indeksleniyor...[/]",
            spinner="dots",
        ):
            report = knowledge_base.sync_index(
                allow_remote_embeddings=allow_remote_embeddings
            )
    except KnowledgeBaseError as exc:
        console.print(f"[bold red]Bilgi bankası hatası:[/] {exc}")
        return

    docs = knowledge_base.list_documents()
    if not docs:
        console.print(
            f"[yellow]'{knowledge_base.knowledge_dir}' içinde desteklenen (.pdf, .txt, .md, .py) belge bulunamadı.[/]"
        )
        return

    table = Table(
        title=f"Yerel Bilgi Bankası ({report.total_documents} belge, {report.total_chunks} parça)",
        border_style="cyan",
    )
    table.add_column("#", style="bold cyan", justify="right", no_wrap=True)
    table.add_column("Dosya", style="yellow")
    table.add_column("Tür", style="magenta", no_wrap=True)
    table.add_column("Parça", justify="right", style="green")
    table.add_column("İndeks Modu", style="white", no_wrap=True)
    table.add_column("Güncelleme", style="dim", no_wrap=True)

    for idx, doc in enumerate(docs, start=1):
        mode = (
            "Vektör + BM25" if doc.has_embeddings else "Anahtar Kelime (BM25)"
        )
        table.add_row(
            str(idx),
            doc.source,
            doc.file_type.upper(),
            str(doc.chunk_count),
            mode,
            doc.updated_at.replace("T", " "),
        )

    console.print(table)
    if report.reindexed_documents > 0:
        console.print(
            f"[dim]{report.reindexed_documents} belge yeni/güncel olarak indekslendi.[/]"
        )


def handle_tools_command(brain: Brain) -> None:
    """Sistemde aktif olan ajan araçlarını ve açıklamalarını tablo halinde gösterir."""
    tool_defs = get_tool_definitions(brain.tools)
    if not tool_defs:
        console.print("[yellow]Sistemde kayıtlı aktif araç bulunmuyor.[/]")
        return

    table = Table(
        title=f"Aktif Ajan Araçları ({len(tool_defs)})",
        border_style="cyan",
    )
    table.add_column("#", style="bold cyan", justify="right", no_wrap=True)
    table.add_column("Araç", style="bold green", no_wrap=True)
    table.add_column("İmza", style="yellow")
    table.add_column("Açıklama", style="white")

    for idx, item in enumerate(tool_defs, start=1):
        table.add_row(str(idx), item.name, item.signature, item.description)

    console.print(table)


def handle_mode_command(brain: Brain, subcommand: str = "") -> None:
    """Aktif motor modunu gösterir veya '/mod bulut' / '/mod yerel' ile değiştirir."""
    arg = subcommand.strip().lower()
    if not arg:
        mode_text = (
            "Bulut (Cloud / Gemini)"
            if brain.engine_mode == "cloud"
            else "Yerel (Offline / Ollama)"
        )
        info = Text()
        info.append("Aktif Motor Modu: ", style="dim")
        info.append(f"{mode_text}\n", style="bold green")
        info.append("Aktif Model: ", style="dim")
        info.append(f"{brain.active_model}\n", style="bold yellow")
        info.append("Bulut Modeli: ", style="dim")
        info.append(
            f"{brain.model} (Yedek: {', '.join(brain.fallback_models)})\n",
            style="white",
        )
        info.append("Yerel Ollama: ", style="dim")
        info.append(
            f"{brain.local_model_name} @ {brain.local_ollama_url}",
            style="white",
        )
        console.print(Panel(info, title="Hibrit Beyin Durumu", border_style="cyan"))
        return

    if arg not in {"bulut", "cloud", "yerel", "local"}:
        console.print(
            "[yellow]Geçersiz alt komut.[/] Kullanım: [bold]/mod[/], [bold]/mod bulut[/] veya [bold]/mod yerel[/]"
        )
        return

    ok, message = brain.set_mode(arg, check_health=True)
    if ok:
        console.print(Panel(message, title="Mod Değiştirildi", border_style="green"))
    else:
        console.print(Panel(message, title="Mod Uyarısı", border_style="yellow"))


def handle_project_command(
    inspector: ProjectInspector,
    brain: Brain,
    memory_graph: MemoryGraph,
    raw_arg: str,
) -> None:
    """/proje <yol> komutunu çalıştırır; proje özetini basar ve modele analiz ettirir."""
    arg = raw_arg.strip()
    question = ""
    if "|" in arg:
        path_part, question_part = arg.split("|", 1)
        target_path = path_part.strip() or "."
        question = question_part.strip()
    else:
        target_path = arg or "."

    try:
        report = inspector.inspect(target_path)
    except ProjectInspectorError as exc:
        console.print(f"[bold red]Proje inceleme hatası:[/] {exc}")
        return

    table = Table(
        title=f"Proje Özeti: {report.root_path.name}",
        border_style="cyan",
    )
    table.add_column("Dil / Tür", style="bold green")
    table.add_column("Dosya", justify="right", style="yellow")
    table.add_column("Satır", justify="right", style="cyan")
    table.add_column("Boyut (KB)", justify="right", style="white")
    for stat in report.languages[:8]:
        table.add_row(
            stat.language,
            str(stat.file_count),
            str(stat.line_count),
            f"{stat.total_bytes / 1024:.1f}",
        )
    console.print(table)
    if report.git_status:
        console.print(
            Panel(
                report.git_status,
                title="Git Durumu",
                border_style="bright_black",
            )
        )

    analysis_prompt = question or (
        "Bu projenin dosya yapısını, dil dağılımını ve mevcut durumunu analiz et; "
        "mimari güçlü yönleri ve varsa iyileştirme önerilerini kısa maddelerle özetle."
    )
    grounded_prompt = (
        f"{report.format_for_context()}\n\n"
        f"Kullanıcı İsteği: {analysis_prompt}"
    )
    console.print()
    stream_assistant_reply(
        brain,
        grounded_prompt,
        memory_count=len(memory_graph.list_memories()),
    )


def handle_evolution_command(evolution: SelfEvolutionEngine) -> None:
    """/evrim komutunu çalıştırır ve regresyon test tablosunu gösterir."""
    report = evolution.run_evolution(on_status=_print_status_note)

    if report.regression_results:
        table = Table(
            title=f"Evrim Regresyon Testleri ({report.candidate_model})",
            border_style="cyan",
        )
        table.add_column("Test", style="bold white")
        table.add_column("Sonuç", no_wrap=True)
        table.add_column("Detay", style="dim")
        for res in report.regression_results:
            badge = "[bold green]GEÇTİ[/]" if res.passed else "[bold red]KALDI[/]"
            table.add_row(res.name, badge, res.detail)
        console.print(table)

    style = "green" if report.success else "yellow"
    title = "Evrim Tamamlandı" if report.success else "Evrim Geri Alındı (Rollback)"
    console.print(Panel(report.message, title=title, border_style=style))


def handle_council_command(council: CouncilMode, question: str) -> str:
    """/konsey <soru> komutunu 3 uzman paneliyle çalıştırır."""
    def _render_role(role: str, border_style: str, content: str) -> None:
        console.print(
            Panel(Markdown(content), title=role, border_style=border_style, padding=(0, 2))
        )

    result = council.deliberate(
        question, on_role=_render_role, on_status=_print_status_note
    )
    return result.final_decision


def handle_research_command(
    web_researcher: WebResearcher,
    deep_researcher: DeepResearcher,
    raw_arg: str,
) -> str:
    """/arastir [--kaydet] <konu> komutunu canlı web + bellek öğrenme akışıyla çalıştırır."""
    arg = raw_arg.strip()
    save_report = False
    if arg.startswith("--kaydet "):
        save_report = True
        arg = arg[len("--kaydet ") :].strip()
    elif arg.endswith(" --kaydet"):
        save_report = True
        arg = arg[: -len(" --kaydet")].strip()

    if not arg:
        console.print("[yellow]Kullanım:[/] /arastir [--kaydet] <konu>")
        return ""

    outcome = web_researcher.research_and_learn(
        arg, save_to_memory=True, save_to_dataset=True, on_status=_print_status_note
    )
    console.print(
        Panel(
            Markdown(outcome.summary_markdown),
            title=f"Canlı Web Araştırma Özeti: {outcome.topic}",
            border_style="cyan",
            padding=(0, 2),
        )
    )
    if outcome.sources:
        links = ", ".join(f"{s.title} ({s.url})" for s in outcome.sources[:3])
        console.print(f"[dim]Kaynaklar: {links}[/]")
    if outcome.saved_memory_facts:
        console.print("[green]✓ Kalıcı semantik belleğe işlendi.[/]")

    if save_report:
        saved = deep_researcher.save_report(outcome.topic, outcome.summary_markdown)
        console.print(f"[bold green]Rapor kaydedildi:[/] {saved}")
    elif sys.stdin.isatty():
        ans = Prompt.ask(
            "[cyan]Raporu reports/ klasörüne Markdown olarak kaydetmek ister misiniz?[/] (e/H)",
            default="h",
            console=console,
        ).strip().lower()
        if ans in {"e", "evet", "y", "yes"}:
            saved = deep_researcher.save_report(outcome.topic, outcome.summary_markdown)
            console.print(f"[bold green]Rapor kaydedildi:[/] {saved}")
    return outcome.summary_markdown


def handle_autotest_command(auto_tester: AutoTester, file_arg: str) -> None:
    """/test-yaz <dosya_yolu> komutunu çalıştırır."""
    target = file_arg.strip()
    if not target:
        console.print("[yellow]Kullanım:[/] /test-yaz <dosya_yolu>")
        return

    try:
        res = auto_tester.generate_and_run(target, on_status=_print_status_note)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Test üretim hatası:[/] {exc}")
        return

    if res.language != "Python":
        console.print(
            Panel(
                Markdown(res.generated_test_code),
                title=f"Üretilen {res.language} Testleri ({res.source_path.name})",
                border_style="cyan",
            )
        )
        return

    status_badge = (
        "[bold green]TÜM TESTLER GEÇTİ ✓[/]"
        if (res.execution and res.execution.ok)
        else "[bold red]BAŞARISIZ TESTLER VAR[/]"
    )
    console.print(f"{status_badge}  [dim](Dosya: {res.test_file_path})[/]")
    if res.execution is not None:
        out_text = (res.execution.stdout or "") + "\n" + (res.execution.stderr or "")
        console.print(
            Panel(out_text.strip() or "(Çıktı yok)", title="Kum Havuzu Test Çıktısı", border_style="green" if res.execution.ok else "red")
        )
    if res.root_cause_analysis:
        console.print(
            Panel(
                Markdown(res.root_cause_analysis),
                title="Kök Neden Analizi",
                border_style="yellow",
            )
        )


def handle_benchmark_command(benchmark: BenchmarkSuite, model_name: str) -> None:
    """/benchmark komutunu çalıştırır ve regresyon/hız tablosunu gösterir."""
    report = benchmark.run(model_name=model_name, on_status=_print_status_note)

    table = Table(
        title=f"Batu-AI Zekâ & Hız Benchmark ({report.model})",
        border_style="cyan",
    )
    table.add_column("ID", style="bold cyan", no_wrap=True)
    table.add_column("Kategori", style="magenta", no_wrap=True)
    table.add_column("Sonuç", no_wrap=True)
    table.add_column("Süre", justify="right", style="yellow", no_wrap=True)
    table.add_column("Hız", justify="right", style="green", no_wrap=True)
    table.add_column("Detay", style="dim")

    for r in report.results:
        badge = "[bold green]GEÇTİ[/]" if r.passed else "[bold red]KALDI[/]"
        tok_str = f"{r.tokens_per_sec:.1f} tok/s" if r.tokens_per_sec > 0 else "-"
        table.add_row(
            r.id, r.category, badge, f"{r.elapsed_s:.1f}s", tok_str, r.detail
        )
    console.print(table)

    delta_text = (
        f" | Öncekiye Göre: {report.delta_percent:+.1f}%"
        if report.delta_percent is not None
        else " | İlk Baseline Koşusu"
    )
    console.print(
        Panel(
            f"[bold green]Skor: {report.passed_count}/{report.total_questions} ({report.score_percent:.1f}%)[/]"
            f" | Ort. Hız: {report.avg_tokens_per_sec:.1f} tok/s"
            f" | Toplam Süre: {report.total_elapsed_s:.1f}s{delta_text}",
            title="Benchmark Özeti",
            border_style="green",
        )
    )


def handle_tool_synth_command(synthesizer: ToolSynthesizer, raw_arg: str) -> None:
    """/arac-uret <ad> | <açıklama> komutunu çalıştırır."""
    if "|" not in raw_arg:
        console.print("[yellow]Kullanım:[/] /arac-uret <fonksiyon_adi> | <arac_aciklamasi>")
        return
    name_part, spec_part = raw_arg.split("|", 1)
    res = synthesizer.synthesize_with_llm(
        name_part.strip(), spec_part.strip(), on_status=_print_status_note
    )
    if res.success:
        console.print(
            Panel(
                f"Araç '{res.tool_name}' üretildi, test edildi ve /araclar listesine eklendi.\n"
                f"Dosya: {res.file_path}\nTest: {res.test_output}",
                title="Dinamik Araç Hazır",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel(res.error or "Araç üretilemedi.", title="Araç Üretim Hatası", border_style="red")
        )


def _print_status_note(message: str) -> None:
    """Araç çağrısı, plan adımı, evrim, uyarı veya RAG bilgisini ekrana basar."""
    if (
        message.startswith("[Araç:")
        or message.startswith("[Kum Havuzu:")
        or message.startswith("[Araç Üretici:")
        or message.startswith("[Test Avcısı]")
    ):
        console.print(f"[bold cyan]{message}[/]")
    elif (
        message.startswith("[Plan]")
        or message.startswith("[Evrim]")
        or message.startswith("[Konsey")
        or message.startswith("[Araştır")
        or message.startswith("[Benchmark")
    ):
        console.print(f"[bold magenta]{message}[/]")
    elif message.startswith("[Uyarı:") or message.startswith("[İzleyici]"):
        console.print(f"[bold yellow]{message}[/]")
    else:
        console.print(f"[italic yellow]{message}[/]")


def stream_assistant_reply(
    brain: Brain,
    user_input: str,
    *,
    stream_iter: Iterator[str] | None = None,
    memory_count: int = 0,
    smart_route: bool = False,
    task_kind: str = "chat",
) -> str:
    """Asistan yanıtını Live Markdown ile akıcı biçimde basar ve telemetri ekler."""
    started_at = time.perf_counter()
    collected: list[str] = []
    stream = (
        stream_iter
        if stream_iter is not None
        else brain.think_stream(
            user_input,
            on_status=_print_status_note,
            smart_route=smart_route,
            task_kind=task_kind,
        )
    )
    iterator = iter(stream)

    try:
        with console.status(
            f"[cyan]{brain.active_model} düşünüyor...[/]",
            spinner="dots",
        ):
            first_chunk = next(iterator)
    except StopIteration:
        elapsed = time.perf_counter() - started_at
        console.print(f"[bold green]Asistan[/] [dim]({brain.last_used_model})[/]")
        render_telemetry(
            console,
            model=brain.last_used_model,
            elapsed_s=elapsed,
            memory_count=memory_count,
            status="OK",
        )
        console.print()
        return ""

    collected.append(first_chunk)
    console.print(f"[bold green]Asistan[/] [dim]({brain.last_used_model})[/]")
    with Live(
        Markdown(first_chunk),
        console=console,
        refresh_per_second=20,
        vertical_overflow="visible",
    ) as live:
        for chunk in iterator:
            collected.append(chunk)
            live.update(Markdown("".join(collected)))

    elapsed = time.perf_counter() - started_at
    render_telemetry(
        console,
        model=brain.last_used_model,
        elapsed_s=elapsed,
        memory_count=memory_count,
        status="OK",
    )
    console.print()
    return "".join(collected)


def exit_with_error(message: str) -> NoReturn:
    """Hata mesajını gösterip çıkış kodu 1 ile sonlandırır."""
    console.print(Panel(message, title="Başlatma Hatası", border_style="red"))
    sys.exit(1)


def main() -> None:
    """Ana terminal sohbet döngüsü."""
    try:
        settings = Settings.from_env()
        ensure_workspace_dir(settings.workspace_dir)
        memory = MemoryManager(settings.sessions_dir)
        long_term_memory = LongTermMemory(
            api_key=settings.api_key,
            memory_file=settings.long_term_memory_file,
            extractor_model=settings.memory_extractor_model,
            fallback_models=settings.fallback_models,
            retry_base_delay=settings.retry_base_delay,
        )
        memory_graph = MemoryGraph(
            db_file=settings.memory_graph_db_file,
            long_term_memory=long_term_memory,
            json_memory_file=settings.long_term_memory_file,
        )
        knowledge_base = KnowledgeBase(
            api_key=settings.api_key,
            knowledge_dir=settings.knowledge_base_dir,
            vector_store_file=settings.vector_store_file,
            embedding_model=settings.embedding_model,
            retry_base_delay=settings.retry_base_delay,
        )
        brain = Brain.from_settings(
            settings,
            tools=DEFAULT_TOOLS,
            long_term_memory=long_term_memory,
            memory_graph=memory_graph,
            knowledge_base=knowledge_base,
        )

        # Ağır modüller için tembel (lazy) örnekleyiciler: açılışta sıfır ağır import
        _lazy: dict[str, object] = {}

        def _get_evolution():
            if "evolution" not in _lazy:
                from modules.self_evolution import SelfEvolutionEngine

                evo = SelfEvolutionEngine(
                    experience_file=settings.experience_buffer_file,
                    rules_file=settings.learned_rules_file,
                    auto_dataset_file=settings.auto_dataset_file,
                    modelfile_path=settings.modelfile_path,
                    modelfile_backup_path=settings.modelfile_backup_path,
                    local_ollama_url=settings.local_ollama_url,
                    target_model_name=settings.local_model_name,
                )
                _lazy["evolution"] = evo
                brain.evolution_engine = evo
            return _lazy["evolution"]

        def _get_sandbox():
            if "sandbox" not in _lazy:
                from modules.sandbox_executor import SandboxExecutor

                _lazy["sandbox"] = SandboxExecutor(
                    workspace_dir=settings.workspace_dir,
                    evolution_engine=_get_evolution() if settings.enable_evolution else None,
                )
            return _lazy["sandbox"]

        def _get_reasoning():
            if "reasoning" not in _lazy:
                from modules.reasoning_engine import ReasoningEngine

                _lazy["reasoning"] = ReasoningEngine(
                    brain,
                    sandbox=_get_sandbox() if settings.enable_sandbox else None,
                    max_repairs=2,
                )
            return _lazy["reasoning"]

        def _get_inspector():
            if "inspector" not in _lazy:
                from core.project_inspector import ProjectInspector

                _lazy["inspector"] = ProjectInspector()
            return _lazy["inspector"]

        def _get_council():
            if "council" not in _lazy:
                from modules.council_mode import CouncilMode

                _lazy["council"] = CouncilMode(brain)
            return _lazy["council"]

        def _get_deep_researcher():
            if "deep_researcher" not in _lazy:
                from core.deep_research import DeepResearcher

                _lazy["deep_researcher"] = DeepResearcher(
                    brain,
                    knowledge_base,
                    reports_dir=settings.reports_dir,
                )
            return _lazy["deep_researcher"]

        def _get_auto_tester():
            if "auto_tester" not in _lazy:
                from core.auto_tester import AutoTester

                _lazy["auto_tester"] = AutoTester(
                    brain, sandbox=_get_sandbox(), workspace_dir=settings.workspace_dir
                )
            return _lazy["auto_tester"]

        def _get_benchmark_suite():
            if "benchmark" not in _lazy:
                from core.benchmark_suite import BenchmarkSuite

                _lazy["benchmark"] = BenchmarkSuite(
                    local_ollama_url=settings.local_ollama_url,
                    model_name=settings.local_model_name,
                    history_file=settings.benchmark_history_file,
                )
            return _lazy["benchmark"]

        def _get_daemon_monitor():
            if "daemon" not in _lazy:
                from core.daemon_monitor import DaemonMonitor

                _lazy["daemon"] = DaemonMonitor()
            return _lazy["daemon"]

        def _get_tool_synthesizer():
            if "tool_synth" not in _lazy:
                from core.tool_synthesizer import ToolSynthesizer

                ts = ToolSynthesizer(
                    brain=brain,
                    sandbox=_get_sandbox(),
                    dynamic_tools_dir=settings.dynamic_tools_dir,
                )
                for dyn_tool in ts.load_persisted_tools():
                    if getattr(dyn_tool, "__name__", "") not in {
                        getattr(t, "__name__", "") for t in brain.tools
                    }:
                        brain.register_tool(dyn_tool)
                _lazy["tool_synth"] = ts
            return _lazy["tool_synth"]

        def _get_web_researcher():
            if "web_researcher" not in _lazy:
                from modules.web_researcher import WebResearcher

                wr = WebResearcher(
                    brain=brain,
                    memory_graph=memory_graph,
                    evolution_engine=_get_evolution() if settings.enable_evolution else None,
                    learning_events_file=settings.learning_events_file,
                )
                _lazy["web_researcher"] = wr
                brain.web_researcher = wr
            return _lazy["web_researcher"]

        def _get_os_bridge():
            if "os_bridge" not in _lazy:
                from modules.os_bridge import OSBridge

                _lazy["os_bridge"] = OSBridge(
                    memory_graph=memory_graph,
                    evolution_engine=_get_evolution() if settings.enable_evolution else None,
                    watched_dirs=settings.watched_project_dirs,
                    learning_events_file=settings.learning_events_file,
                )
            return _lazy["os_bridge"]

        def synthesize_tool_capability(tool_name: str, specification: str) -> str:
            """Eksik bir yetenek gerektiğinde güvenli Python aracı üretip test eder ve kalıcı ekler."""
            res = _get_tool_synthesizer().synthesize_with_llm(
                tool_name, specification, on_status=_print_status_note
            )
            if res.success:
                return f"Başarılı: '{res.tool_name}' aracı üretildi, test edildi ve kaydedildi ({res.file_path})."
            return f"Hata: {res.error}"

        brain.register_tool(synthesize_tool_capability)

        if settings.enable_watchdog:
            try:
                _get_os_bridge().start_watching()
            except Exception:
                pass
    except BrainConfigurationError as exc:
        exit_with_error(
            f"[bold red]{exc}[/]\n\n"
            "Proje kök dizinindeki [yellow].env[/] dosyasını açıp "
            "[bold]GEMINI_API_KEY[/] değerini geçerli anahtarınızla güncelleyin."
        )
    except Exception as exc:
        exit_with_error(f"[bold red]Beklenmeyen başlatma hatası:[/] {exc}")

    if brain.engine_mode == "local" and not brain.is_local_port_open(timeout=0.15):
        console.print(
            Panel(
                f"Yerel Ollama servisine ({settings.local_ollama_url}) ulaşılamadı.\n"
                "Otomatik olarak bulut (cloud) moduna geçiliyor...",
                title="Yerel Ollama Uyarısı",
                border_style="yellow",
            )
        )
        if brain.has_cloud_client:
            brain.set_mode("cloud", check_health=False)

    doc_count = len(knowledge_base.list_documents())

    session_id = memory.create_session_id()
    last_user_prompt = ""
    last_assistant_reply = ""
    render_banner(
        brain,
        session_id,
        fact_count=len(memory_graph.list_memories()),
        doc_count=doc_count,
    )

    try:
        while True:
            if "daemon" in _lazy:
                for note in _get_daemon_monitor().drain_notifications():
                    console.print(f"[bold yellow]{note}[/]")

            try:
                user_input = (
                    Prompt.ask("\n[bold blue]Sen[/]", console=console)
                    .lstrip("\ufeff")
                    .strip()
                )
            except (KeyboardInterrupt, EOFError):
                console.print("\n[yellow]Oturum sonlandırılıyor...[/]")
                long_term_memory.wait_for_pending(timeout=2.5)
                save_if_non_empty(memory, brain, session_id)
                break

            if not user_input:
                continue

            command = user_input.lower()

            if command in {"/cikis", "/exit", "/quit"}:
                long_term_memory.wait_for_pending(timeout=2.5)
                save_if_non_empty(memory, brain, session_id)
                console.print("[bold cyan]Güvenli çıkış yapıldı.[/]")
                break

            if command == "/yeni":
                long_term_memory.wait_for_pending(timeout=2.0)
                save_if_non_empty(memory, brain, session_id)
                session_id = memory.create_session_id()
                brain.reset_session()
                console.print(
                    f"[bold green]Yeni oturum başlatıldı:[/] [yellow]{session_id}[/]"
                )
                continue

            if command == "/gecmis":
                session_id = handle_history_command(memory, brain, session_id)
                continue

            if command == "/hafiza" or command.startswith("/hafiza "):
                subcmd = user_input[len("/hafiza") :].strip()
                handle_memory_command(long_term_memory, memory_graph, subcmd)
                continue

            if command == "/belgeler":
                handle_documents_command(
                    knowledge_base,
                    allow_remote_embeddings=(brain.engine_mode == "cloud"),
                )
                continue

            if command == "/araclar":
                handle_tools_command(brain)
                continue

            if command == "/mod" or command.startswith("/mod "):
                subcmd = user_input[len("/mod") :].strip()
                handle_mode_command(brain, subcmd)
                continue

            if command == "/durum":
                docs = knowledge_base.list_documents()
                total_chunks = sum(d.chunk_count for d in docs)
                render_status_dashboard(
                    console,
                    brain=brain,
                    memory_count=len(memory_graph.list_memories()),
                    doc_count=len(docs),
                    chunk_count=total_chunks,
                )
                continue

            if command == "/proje" or command.startswith("/proje "):
                raw_arg = user_input[len("/proje") :].strip()
                try:
                    handle_project_command(
                        _get_inspector(), brain, memory_graph, raw_arg
                    )
                    save_if_non_empty(memory, brain, session_id)
                except Exception as exc:
                    console.print(f"[bold red]Proje analizi başarısız:[/] {exc}")
                continue

            if command in {"/begen", "/kaydet"}:
                if not settings.enable_evolution:
                    console.print("[yellow]Evrim özelliği config.py içinde devre dışı.[/]")
                    continue
                if not last_user_prompt or not last_assistant_reply:
                    console.print("[yellow]Kaydedilecek son soru-cevap çifti henüz yok.[/]")
                    continue
                _get_evolution().approve_last_turn(
                    last_user_prompt, last_assistant_reply
                )
                console.print(
                    "[bold green]Son yanıt yüksek öncelikli deneyim ve eğitim verisi olarak kaydedildi.[/]"
                )
                continue

            if command == "/duzelt" or command.startswith("/duzelt "):
                if not settings.enable_evolution:
                    console.print("[yellow]Evrim özelliği config.py içinde devre dışı.[/]")
                    continue
                corrected = user_input[len("/duzelt") :].strip()
                if not corrected:
                    console.print("[yellow]Kullanım:[/] /duzelt <doğru cevap>")
                    continue
                if not last_user_prompt:
                    console.print("[yellow]Düzeltilecek önceki bir soru henüz yok.[/]")
                    continue
                evo = _get_evolution()
                evo.correct_last_turn(
                    last_user_prompt, last_assistant_reply, corrected
                )
                rules_count = len(evo.get_top_rules())
                console.print(
                    f"[bold green]Düzeltme deneyim havuzuna işlendi[/] (aktif kural sayısı: {rules_count})."
                )
                continue

            if command == "/evrim":
                if not settings.enable_evolution:
                    console.print("[yellow]Evrim özelliği config.py içinde devre dışı.[/]")
                    continue
                try:
                    handle_evolution_command(_get_evolution())
                except Exception as exc:
                    console.print(f"[bold red]Evrim hatası:[/] {exc}")
                continue

            if command == "/konsey" or command.startswith("/konsey "):
                if not settings.enable_council:
                    console.print("[yellow]Konsey özelliği config.py içinde devre dışı.[/]")
                    continue
                q = user_input[len("/konsey") :].strip()
                if not q:
                    console.print("[yellow]Kullanım:[/] /konsey <soru>")
                    continue
                try:
                    console.print()
                    ans = handle_council_command(_get_council(), q)
                    last_user_prompt = q
                    last_assistant_reply = ans
                    save_if_non_empty(memory, brain, session_id)
                except Exception as exc:
                    console.print(f"[bold red]Konsey hatası:[/] {exc}")
                continue

            if command == "/arastir" or command.startswith("/arastir "):
                if not settings.enable_web_search:
                    console.print("[yellow]Web arama özelliği config.py içinde devre dışı (ENABLE_WEB_SEARCH=False).[/]")
                    continue
                raw_arg = user_input[len("/arastir") :].strip()
                try:
                    console.print()
                    rep = handle_research_command(
                        _get_web_researcher(), _get_deep_researcher(), raw_arg
                    )
                    if rep:
                        brain.record_external_turn(f"/arastir {raw_arg}", rep)
                        last_user_prompt = raw_arg
                        last_assistant_reply = rep
                        save_if_non_empty(memory, brain, session_id)
                except Exception as exc:
                    console.print(f"[bold red]Araştırma hatası (sohbete devam edebilirsiniz):[/] {exc}")
                continue

            if command == "/pano" or command.startswith("/pano "):
                from modules.os_bridge import read_clipboard_text

                pano_q = user_input[len("/pano") :].strip() or "Bu içeriği analiz et ve sorun varsa çözüm üret."
                try:
                    clip_text = read_clipboard_text()
                except Exception as exc:
                    console.print(f"[bold red]{exc}[/]")
                    continue
                if not clip_text:
                    console.print("[yellow]Windows panosu (clipboard) şu anda boş.[/]")
                    continue
                combined_pano = (
                    f"{pano_q}\n\n## Windows Panosu İçeriği\n```\n{clip_text}\n```"
                )
                try:
                    console.print()
                    reply = stream_assistant_reply(
                        brain,
                        combined_pano,
                        memory_count=len(memory_graph.list_memories()),
                        smart_route=settings.enable_smart_routing,
                        task_kind="pano",
                    )
                    last_user_prompt = pano_q
                    last_assistant_reply = reply
                    save_if_non_empty(memory, brain, session_id)
                except Exception as exc:
                    console.print(f"[bold red]Pano analizi başarısız:[/] {exc}")
                continue

            if command == "/ogren" or command.startswith("/ogren "):
                info = user_input[len("/ogren") :].strip()
                if not info:
                    console.print("[yellow]Kullanım:[/] /ogren <kalıcı bilgi veya kural>")
                    continue
                res = _get_os_bridge().learn_now(info)
                console.print(
                    Panel(
                        f"[bold green]✓ Kalıcı bilgi kaydedildi:[/] {res.fact}\n"
                        f"[dim]Bellek: {'✓' if res.memory_saved else '-'} | Aktif Kural: {'✓' if res.rule_saved else '-'}[/]",
                        title="Anlık Öğrenme (/ogren)",
                        border_style="green",
                    )
                )
                continue

            if command == "/test-yaz" or command.startswith("/test-yaz "):
                file_arg = user_input[len("/test-yaz") :].strip()
                try:
                    handle_autotest_command(_get_auto_tester(), file_arg)
                except Exception as exc:
                    console.print(f"[bold red]Test üretim hatası:[/] {exc}")
                continue

            if command == "/benchmark":
                try:
                    handle_benchmark_command(_get_benchmark_suite(), brain.local_model_name)
                except Exception as exc:
                    console.print(f"[bold red]Benchmark hatası:[/] {exc}")
                continue

            if command == "/izle" or command.startswith("/izle "):
                watch_arg = user_input[len("/izle") :].strip()
                dm = _get_daemon_monitor()
                if watch_arg.lower() == "durdur":
                    stopped = dm.stop_watching()
                    if "os_bridge" in _lazy:
                        _get_os_bridge().stop_watching()
                    console.print(
                        "[yellow]Arka plan izleyici durduruldu.[/]"
                        if stopped
                        else "[dim]Aktif izleyici yok.[/]"
                    )
                    continue
                target_dir = watch_arg or "."
                try:
                    resolved = dm.start_watching(target_dir)
                    if settings.enable_watchdog:
                        _get_os_bridge().start_watching()
                    console.print(
                        f"[bold green]Arka plan proje izleyicisi aktif:[/] [yellow]{resolved}[/] (durdurmak için: /izle durdur)"
                    )
                except FileNotFoundError as exc:
                    console.print(f"[bold red]İzleme hatası:[/] {exc}")
                continue

            if command == "/uyku":
                sleep_rep = _get_daemon_monitor().run_sleep_consolidation(_get_evolution())
                console.print(
                    Panel(
                        f"Deneyim Havuzu: {sleep_rep.before_experiences} → {sleep_rep.after_experiences} benzersiz kayıt\n"
                        f"Optimize Edilen Kural: {sleep_rep.optimized_rules}\n"
                        f"Hazır Eğitim Örneği (dataset_auto): {sleep_rep.auto_dataset_count}",
                        title="Uyku Konsolidasyonu Tamamlandı (/uyku)",
                        border_style="green",
                    )
                )
                continue

            if command == "/arac-uret" or command.startswith("/arac-uret "):
                raw_arg = user_input[len("/arac-uret") :].strip()
                try:
                    handle_tool_synth_command(_get_tool_synthesizer(), raw_arg)
                except Exception as exc:
                    console.print(f"[bold red]Araç üretme hatası:[/] {exc}")
                continue

            if command == "/derin" or command.startswith("/derin "):
                if not settings.enable_reasoning:
                    console.print("[yellow]Derin akıl yürütme özelliği config.py içinde devre dışı.[/]")
                    continue
                deep_query = user_input[len("/derin") :].strip()
                if not deep_query:
                    console.print("[yellow]Kullanım:[/] /derin <soru>")
                    continue
                try:
                    console.print()
                    deep_stream = _get_reasoning().run_stream(
                        deep_query, on_status=_print_status_note
                    )
                    reply = stream_assistant_reply(
                        brain,
                        deep_query,
                        stream_iter=deep_stream,
                        memory_count=len(memory_graph.list_memories()),
                    )
                    last_user_prompt = deep_query
                    last_assistant_reply = reply
                    save_if_non_empty(memory, brain, session_id)
                except Exception as exc:
                    console.print(f"[bold red]Derin analiz hatası:[/] {exc}")
                except KeyboardInterrupt:
                    console.print("\n[yellow]Derin analiz durduruldu.[/]")
                continue

            if command == "/temizle":
                console.clear()
                render_banner(
                    brain,
                    session_id,
                    fact_count=len(memory_graph.list_memories()),
                    doc_count=len(knowledge_base.list_documents()),
                )
                continue

            if command in {"/yardim", "/help"}:
                render_help()
                continue

            if user_input.startswith("/"):
                console.print(
                    f"[yellow]Bilinmeyen komut:[/] {user_input} "
                    "(komutlar için [bold]/yardim[/] yazın)"
                )
                continue

            try:
                console.print()
                mem_count = len(memory_graph.list_memories())
                lowered_input = user_input.casefold()
                needs_deep = settings.enable_reasoning and any(
                    cue in lowered_input
                    for cue in (
                        "mimari tasarla",
                        "sistem tasarla",
                        "adım adım ispat",
                        "derin analiz",
                        "kendi kendini doğrula",
                    )
                )
                if needs_deep:
                    deep_stream = _get_reasoning().run_stream(
                        user_input, on_status=_print_status_note
                    )
                    reply = stream_assistant_reply(
                        brain,
                        user_input,
                        stream_iter=deep_stream,
                        memory_count=mem_count,
                    )
                else:
                    reply = stream_assistant_reply(
                        brain,
                        user_input,
                        memory_count=mem_count,
                        smart_route=settings.enable_smart_routing,
                        task_kind="chat",
                    )
                last_user_prompt = user_input
                last_assistant_reply = reply
                save_if_non_empty(memory, brain, session_id)
            except Exception as exc:
                console.print(f"[bold red]Yanıt üretilemedi:[/] {exc}")
            except KeyboardInterrupt:
                console.print("\n[yellow]Yanıt akışı kullanıcı tarafından durduruldu.[/]")
    finally:
        if "os_bridge" in _lazy:
            _lazy["os_bridge"].stop_watching()
        if "daemon" in _lazy:
            _lazy["daemon"].stop_watching()
        memory_graph.close()


if __name__ == "__main__":
    main()
