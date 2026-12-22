# Batu AI — Hibrit Bulut & Yerel RAG Kişisel Yapay Zeka Asistanı

**Google GenAI SDK ve yerel Ollama (`gemma3:4b` / `batu-ai`) hibrit mimarisiyle çalışan; vektör + BM25 tabanlı RAG, kalıcı bellek grafiği ve otonom araç çağırma (tool-calling) destekli kişisel AI çekirdeği.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Gemini API](https://img.shields.io/badge/Google_GenAI-Gemini-4285F4?style=flat-square&logo=google&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-18181B?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE_WebUI-009688?style=flat-square&logo=fastapi&logoColor=white)
[![Canlı Portfolyo](https://img.shields.io/badge/Portfolyo-batu--portfolio--jet.vercel.app-6366f1?style=flat-square)](https://batu-portfolio-jet.vercel.app)

---

## Screenshots

> Terminal Rich TUI ve FastAPI Web Komuta Merkezi ekran görüntülerini `docs/screenshots/` altına ekleyebilirsiniz.

<!-- Örnek:
![Batu AI Web UI](./docs/screenshots/webui.png)
-->

---

## Özellikler (Key Features)

- **Hibrit Motor Yönlendirmesi (`cloud` / `local`):** Bulut muhakemesi (`Google GenAI SDK`) ile çevrimdışı yerel `Ollama` (`http://localhost:11434/v1`) çıkarımı arasında akıllı geçiş ve otomatik geri çekilme (exponential backoff).
- **Hibrit RAG Bilgi Bankası:** `knowledge_base/` ve `workspace/` belgelerini parçalayan (`chunk=900`, `overlap=150`), hem **vektör benzerliği** (`text-embedding-004`) hem de **BM25** skorlamasıyla kaynaklı yanıt üreten arama hattı.
- **Kalıcı Bellek Grafiği & Deneyim Tamponu:** `memory_graph.db`, `long_term_memory.json` ve `learned_rules.json` ile oturumlar arası kalıcı kullanıcı belleği.
- **Otonom Araç Çağırma & Çoklu Modlar:** Çok adımlı `tool-calling` (`web_search`, sandbox Python çalıştırma, tarih/dosya araçları), **Konsey Modu** (`council_mode.py`) ve **Derin Araştırma** (`deep_research.py`).
- **Çift Arayüz (CLI + Web UI):** Zenginleştirilmiş `Rich` terminal arayüzü (`main.py`) ve `FastAPI + SSE` akışlı modern Web Komuta Merkezi (`web_ui.py`).

## Mimari & Teknik Detaylar

```text
Yapay zeka/
├── main.py                  # Rich tabanlı otonom terminal sohbet arayüzü
├── web_ui.py                # FastAPI + SSE Streaming Web Komuta Merkezi
├── config.py                # Hibrit bulut/yerel model & RAG yapılandırması
├── core/
│   ├── brain.py             # Orkestratör, akıllı yönlendirme ve tool-calling döngüsü
│   ├── knowledge.py         # Vektör + BM25 hibrit RAG dizinleyici
│   ├── memory_graph.py      # SQLite tabanlı kalıcı bellek grafiği
│   ├── council_mode.py      # Çoklu perspektif karar / konsey değerlendirmesi
│   ├── deep_research.py     # Çok adımlı otonom araştırma boru hattı
│   └── daemon_monitor.py    # Arka plan izleme ve otomatik test/benchmark suite
└── tools/                   # Web arama, sandbox yürütme ve dinamik araçlar
```

## Kurulum & Çalıştırma (Quick Start)

```bash
# 1. Sanal ortamı kurun ve bağımlılıkları yükleyin
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Ortam değişkenlerini şablondan kopyalayın (.env dosyasını asla repoya eklemeyin)
copy .env.example .env

# 3. Terminal arayüzünü veya Web Komuta Merkezini başlatın
python main.py
# veya Web UI için:
uvicorn web_ui:app --host 127.0.0.1 --port 8000 --reload
```
