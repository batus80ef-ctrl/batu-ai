"""API anahtarsız otonom web arama, sayfa temizleme ve öğrenme motoru."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS

from config import LEARNING_EVENTS_FILE

if TYPE_CHECKING:
    from core.brain import Brain
    from core.memory_graph import MemoryGraph
    from core.self_evolution import SelfEvolutionEngine

StatusCallback = Callable[[str], None]

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'`]+")
_POSIX_HOME_RE = re.compile(r"/(?:Users|home|etc|var|opt)/[^\s\"'`]+")
_SECRET_TOKEN_RE = re.compile(
    r"(?:AQ\.[A-Za-z0-9._-]{12,}|AIza[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{16,})"
)

_LIVE_WEB_CUES: tuple[str, ...] = (
    "son sürüm",
    "en yeni sürüm",
    "yeni özellikler",
    "yeni özellikleri",
    "ne zaman çıktı",
    "bugün",
    "güncel fiyat",
    "güncel haber",
    "release notes",
    "changelog",
    "resmi dokümantasyon",
    "2025",
    "2026",
    "2027",
)

_NOISE_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "nav",
    "footer",
    "header",
    "aside",
    "noscript",
    "svg",
    "iframe",
    "form",
)

_LEARNING_LOCK = threading.RLock()


@dataclass(frozen=True, slots=True)
class WebSource:
    """Arama sonucu olarak dönen tek web kaynağı."""

    title: str
    url: str
    snippet: str


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """İndirilip gürültülerden temizlenmiş sayfa sonucu."""

    ok: bool
    url: str
    title: str
    text: str
    error: str = ""


@dataclass(frozen=True, slots=True)
class WebResearchOutcome:
    """/arastir veya otonom web öğrenme çıktısı."""

    topic: str
    queries: list[str]
    sources: list[WebSource]
    pages_read: list[FetchedPage]
    summary_markdown: str
    saved_memory_facts: list[str]
    saved_to_dataset: bool


def sanitize_public_query(query: str, *, max_chars: int = 180) -> str:
    """Yerel dosya yolu veya gizli anahtarların dış ağ sorgusuna sızmasını engeller."""
    cleaned = _SECRET_TOKEN_RE.sub("", query or "")
    cleaned = _WIN_PATH_RE.sub("", cleaned)
    cleaned = _POSIX_HOME_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].strip() or cleaned[:max_chars]
    return cleaned


def append_learning_event(
    *,
    kind: str,
    title: str,
    detail: str,
    source: str = "",
    events_file: Path | str = LEARNING_EVENTS_FILE,
) -> dict[str, str]:
    """Web ve dosya indeksleme öğrenmelerini son öğrenilenler günlüğüne ekler."""
    target = Path(events_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "kind": kind.strip() or "genel",
        "title": " ".join(title.split())[:140],
        "detail": " ".join(detail.split())[:260],
        "source": " ".join(source.split())[:220],
    }
    line = json.dumps(record, ensure_ascii=False)
    with _LEARNING_LOCK:
        existing = target.read_text(encoding="utf-8") if target.exists() else ""
        lines = [ln for ln in existing.splitlines() if ln.strip()]
        lines.append(line)
        # Hafif boyut sınırı (son 200 olay)
        lines = lines[-200:]
        payload = "\n".join(lines) + "\n"
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
    return record


def load_recent_learning_events(
    *,
    limit: int = 15,
    events_file: Path | str = LEARNING_EVENTS_FILE,
) -> list[dict[str, str]]:
    """En güncel web + dosya öğrenme olaylarını tersten (yeni -> eski) döndürür."""
    target = Path(events_file)
    with _LEARNING_LOCK:
        if not target.exists():
            return []
        records: list[dict[str, str]] = []
        for raw in target.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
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
        return list(reversed(records[-max(1, limit) :]))


def _search_ddg_html(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """DDGS başarısız veya boş olduğunda DuckDuckGo HTML uç noktasından hafif yedek arama yapar."""
    try:
        with httpx.Client(
            timeout=8.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BatuAI/1.0"},
        ) as client:
            resp = client.post("https://html.duckduckgo.com/html/", data={"q": query})
            resp.raise_for_status()
    except Exception:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for block in soup.select(".result"):
        link_el = block.select_one("a.result__a")
        if link_el is None:
            continue
        href = str(link_el.get("href") or "").strip()
        if "duckduckgo.com/l/?" in href or href.startswith("/l/?"):
            qs = parse_qs(urlparse(href).query)
            if "uddg" in qs and qs["uddg"]:
                href = unquote(qs["uddg"][0])
        parsed = urlparse(href)
        if parsed.scheme not in {"http", "https"} or href in seen:
            continue
        seen.add(href)
        title = " ".join(link_el.get_text(" ", strip=True).split())
        snip_el = block.select_one(".result__snippet")
        snippet = " ".join(snip_el.get_text(" ", strip=True).split()) if snip_el else ""
        results.append(
            {
                "title": title or parsed.netloc or href,
                "url": href,
                "snippet": snippet,
            }
        )
        if len(results) >= max_results:
            break
    return results


def search_web(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """DuckDuckGo üzerinden API anahtarsız canlı arama yapar."""
    safe_query = sanitize_public_query(query)
    if not safe_query:
        return []

    limit = max(1, min(int(max_results), 10))
    raw_results: list[Any] = []
    try:
        raw_results = list(DDGS(timeout=6).text(safe_query, max_results=limit) or [])
    except Exception:
        raw_results = []

    if not raw_results:
        return _search_ddg_html(safe_query, max_results=limit)

    cleaned: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in raw_results or []:
        url = str(item.get("href") or item.get("link") or "").strip()
        title = " ".join(str(item.get("title") or "").split()).strip()
        snippet = " ".join(str(item.get("body") or item.get("snippet") or "").split()).strip()
        if not url or url in seen_urls:
            continue
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            continue
        seen_urls.add(url)
        cleaned.append(
            {
                "title": title or parsed.netloc or url,
                "url": url,
                "snippet": snippet,
            }
        )
    return cleaned


def fetch_page_details(
    url: str,
    *,
    max_chars: int = 4000,
    timeout: float = 10.0,
) -> FetchedPage:
    """Hedef URL'nin HTML içeriğini indirir, gürültüyü temizler ve ana metni çıkarır."""
    cleaned_url = (url or "").strip()
    parsed = urlparse(cleaned_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return FetchedPage(
            ok=False,
            url=cleaned_url,
            title="",
            text="",
            error="Geçersiz HTTP/HTTPS URL.",
        )

    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BatuAI-Researcher/1.0",
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
            },
        ) as client:
            resp = client.get(cleaned_url)
            resp.raise_for_status()
            content_type = (resp.headers.get("content-type") or "").lower()
            raw_text = resp.text
    except Exception as exc:
        return FetchedPage(
            ok=False,
            url=cleaned_url,
            title="",
            text="",
            error=str(exc),
        )

    if "text/plain" in content_type or "application/json" in content_type:
        plain = "\n".join(ln.strip() for ln in raw_text.splitlines() if ln.strip())
        return FetchedPage(
            ok=bool(plain),
            url=cleaned_url,
            title=parsed.netloc,
            text=plain[:max_chars],
        )

    soup = BeautifulSoup(raw_text, "html.parser")
    page_title = ""
    if soup.title and soup.title.string:
        page_title = " ".join(soup.title.string.split()).strip()

    for tag_name in _NOISE_TAGS:
        for node in soup.find_all(tag_name):
            node.decompose()

    main_node = soup.find("main") or soup.find("article")
    if main_node is not None:
        candidate = main_node.get_text(separator="\n", strip=True)
        if len(candidate) >= 180:
            raw_extracted = candidate
        else:
            raw_extracted = (soup.body or soup).get_text(separator="\n", strip=True)
    else:
        raw_extracted = (soup.body or soup).get_text(separator="\n", strip=True)

    clean_lines: list[str] = []
    for line in raw_extracted.splitlines():
        compact = " ".join(line.split()).strip()
        if len(compact) >= 3:
            clean_lines.append(compact)
    normalized = "\n".join(clean_lines)
    if len(normalized) > max_chars:
        normalized = normalized[:max_chars].rsplit(" ", 1)[0].strip() + "..."

    return FetchedPage(
        ok=bool(normalized),
        url=cleaned_url,
        title=page_title or parsed.netloc,
        text=normalized,
        error="" if normalized else "Sayfadan okunabilir metin çıkarılamadı.",
    )


def fetch_and_clean(url: str, max_chars: int = 4000) -> str:
    """URL içeriğini temizleyip düz teknik metin olarak döndürür (hata durumunda boş metin)."""
    return fetch_page_details(url, max_chars=max_chars).text


def needs_live_web_research(prompt: str, *, existing_memory_hits: int = 0) -> bool:
    """Yerel modelin güncel/harici web verisi gerektiren bir soruyu tespit etmesini sağlar."""
    cleaned = (prompt or "").strip()
    if not cleaned or cleaned.startswith("/") or existing_memory_hits >= 2:
        return False
    lowered = cleaned.casefold()
    return any(cue in lowered for cue in _LIVE_WEB_CUES)


_QUERY_PLAN_SYSTEM = """Sen arama sorgusu planlayıcısısın.
Verilen teknik konu için DuckDuckGo'da aranacak 2 veya 3 kısa, net, gizli bilgi içermeyen arama sorgusu üret.
Yalnızca JSON ver: {"queries": ["sorgu 1", "sorgu 2"]}"""

_WEB_SYNTH_SYSTEM = """Sen Batu-AI Otonom Web Araştırma Sentezleyicisisin.
Kurallar:
- Dolgu cümlesi ("Elbette", "Harika soru") kullanma.
- Verilen web kaynakları ve temizlenmiş sayfa içeriklerinden net, teknik, doğrulanmış özet çıkar.
- Her önemli bilginin yanında mutlaka `[Kaynak: başlık](url)` biçiminde gerçek kaynak linki ver.
- En sonda `ÖĞRENİLEN_GERÇEK:` satırıyla tek cümlelik kalıcı özet yaz (en fazla 200 karakter)."""


class WebResearcher:
    """Canlı web araması, sayfa temizleme, sentez ve memory_graph kalıcılaştırma akışı."""

    def __init__(
        self,
        *,
        brain: Brain | None = None,
        memory_graph: MemoryGraph | None = None,
        evolution_engine: SelfEvolutionEngine | None = None,
        learning_events_file: Path | str = LEARNING_EVENTS_FILE,
    ) -> None:
        self.brain = brain
        self.memory_graph = memory_graph
        self.evolution_engine = evolution_engine
        self.learning_events_file = Path(learning_events_file)

    @staticmethod
    def _emit(cb: StatusCallback | None, msg: str) -> None:
        if cb is not None:
            cb(msg)

    def plan_queries(self, topic: str) -> list[str]:
        """Konuyu 2–3 hedefli ve güvenli genel arama sorgusuna böler."""
        safe_topic = sanitize_public_query(topic)
        if not safe_topic:
            return []

        if self.brain is not None:
            try:
                raw = self.brain.complete_ephemeral(
                    _QUERY_PLAN_SYSTEM, f"Konu: {safe_topic}", temperature=0.1
                ).strip()
                if raw.startswith("```"):
                    raw = re.sub(
                        r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL
                    ).strip()
                parsed = json.loads(raw)
                items = parsed.get("queries", [])
                if isinstance(items, list):
                    planned: list[str] = []
                    for item in items:
                        sq = sanitize_public_query(str(item))
                        if sq and sq not in planned:
                            planned.append(sq)
                    if planned:
                        return planned[:3]
            except Exception:
                pass

        return [
            safe_topic,
            sanitize_public_query(f"{safe_topic} official documentation summary"),
        ][:2]

    @staticmethod
    def _build_offline_digest(
        topic: str,
        sources: list[WebSource],
        pages: list[FetchedPage],
    ) -> str:
        if not sources:
            return f"**{topic}** için canlı web sonucu bulunamadı."
        lines = [f"### Web Araştırma Özeti: {topic}", ""]
        for idx, src in enumerate(sources[:3], start=1):
            matched_page = next((p for p in pages if p.url == src.url and p.ok), None)
            excerpt = (
                matched_page.text[:480].replace("\n", " ")
                if matched_page
                else src.snippet
            )
            lines.append(
                f"{idx}. **{src.title}** — {excerpt} [Kaynak: {src.title}]({src.url})"
            )
        lines.append("")
        lines.append(
            f"ÖĞRENİLEN_GERÇEK: {topic} hakkında başlıca kaynak: {sources[0].title} ({sources[0].url})."
        )
        return "\n".join(lines)

    def research_and_learn(
        self,
        topic: str,
        *,
        max_results_per_query: int = 4,
        max_pages: int = 3,
        save_to_memory: bool = True,
        save_to_dataset: bool = True,
        on_status: StatusCallback | None = None,
        search_fn: Callable[[str, int], list[dict[str, str]]] | None = None,
        fetch_fn: Callable[..., FetchedPage] | None = None,
    ) -> WebResearchOutcome:
        """Canlı arama -> sayfa temizleme -> sentez -> memory_graph/dataset_auto kalıcılaştırma."""
        cleaned_topic = sanitize_public_query(topic, max_chars=240)
        if not cleaned_topic:
            raise ValueError("Araştırma konusu boş veya geçersiz.")

        search_impl = search_fn or search_web
        fetch_impl = fetch_fn or fetch_page_details

        self._emit(on_status, f"[Aranıyor...] '{cleaned_topic}' için sorgular planlanıyor...")
        queries = self.plan_queries(cleaned_topic)

        sources: list[WebSource] = []
        seen_urls: set[str] = set()
        for q in queries:
            self._emit(on_status, f"[Aranıyor...] DuckDuckGo: {q}")
            for row in search_impl(q, max_results_per_query):
                url = str(row.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                sources.append(
                    WebSource(
                        title=str(row.get("title") or url),
                        url=url,
                        snippet=str(row.get("snippet") or ""),
                    )
                )

        pages_read: list[FetchedPage] = []
        for src in sources[: max(1, max_pages)]:
            self._emit(on_status, f"[Sayfa Okunuyor...] {src.url}")
            page = fetch_impl(src.url, max_chars=4000)
            pages_read.append(page)
            if len(pages_read) >= max_pages:
                break

        evidence_parts: list[str] = []
        for src in sources[:5]:
            matched = next((p for p in pages_read if p.url == src.url and p.ok), None)
            if matched is not None:
                evidence_parts.append(
                    f"Başlık: {src.title}\nURL: {src.url}\nİçerik:\n{matched.text[:1600]}"
                )
            else:
                evidence_parts.append(
                    f"Başlık: {src.title}\nURL: {src.url}\nÖzet: {src.snippet}"
                )

        summary_markdown = ""
        if self.brain is not None and evidence_parts:
            synth_input = (
                f"Araştırma Konusu: {cleaned_topic}\n"
                f"Tarih: {datetime.now().strftime('%Y-%m-%d')}\n\n"
                + "\n\n---\n\n".join(evidence_parts)[:4200]
            )
            try:
                summary_markdown = self.brain.complete_ephemeral(
                    _WEB_SYNTH_SYSTEM, synth_input, temperature=0.2
                ).strip()
            except Exception:
                summary_markdown = ""

        if not summary_markdown:
            summary_markdown = self._build_offline_digest(
                cleaned_topic, sources, pages_read
            )

        # Öğrenilen gerçek bilgisini ayıkla (bağlamı şişirmeyen kompakt boyut)
        learned_line = ""
        for line in summary_markdown.splitlines():
            if line.strip().startswith("ÖĞRENİLEN_GERÇEK:"):
                learned_line = line.split(":", 1)[1].strip()
                break
        if not learned_line and sources:
            first_snippet = sources[0].snippet[:140]
            learned_line = f"{cleaned_topic}: {first_snippet}"
        elif not learned_line:
            learned_line = summary_markdown.splitlines()[0][:180]

        today_str = datetime.now().strftime("%Y-%m-%d")
        top_url = sources[0].url if sources else ""
        saved_facts: list[str] = []
        saved_to_dataset = False

        if save_to_memory and sources:
            fact_text = (
                f"[Web {today_str}] {learned_line[:220]}"
                + (f" (Kaynak: {top_url})" if top_url else "")
            )
            if self.memory_graph is not None:
                rec = self.memory_graph.add_memory(
                    fact_text, category="web_arastirma", weight=1.35
                )
                if rec is not None:
                    saved_facts.append(rec.fact)
            append_learning_event(
                kind="web",
                title=cleaned_topic,
                detail=learned_line[:220],
                source=top_url or "DuckDuckGo",
                events_file=self.learning_events_file,
            )

            if (
                save_to_dataset
                and self.evolution_engine is not None
                and len(summary_markdown) >= 60
                and sources
            ):
                clean_for_ds = re.sub(
                    r"^ÖĞRENİLEN_GERÇEK:.*$", "", summary_markdown, flags=re.MULTILINE
                ).strip()
                saved_to_dataset = self.evolution_engine.append_to_auto_dataset(
                    instruction=cleaned_topic,
                    output=clean_for_ds[:1800],
                )

            self._emit(on_status, "[Belleğe Kaydedildi ✓]")

        return WebResearchOutcome(
            topic=cleaned_topic,
            queries=queries,
            sources=sources,
            pages_read=pages_read,
            summary_markdown=summary_markdown,
            saved_memory_facts=saved_facts,
            saved_to_dataset=saved_to_dataset,
        )
