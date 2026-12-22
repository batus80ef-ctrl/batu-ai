# Çekirdek v2 — Sistem Mimarisi Özeti

## Genel Bakış
Çekirdek v2, Python ve resmi `google-genai` SDK'sı üzerine kurulmuş modüler, genişletilebilir bir kişisel yapay zeka asistanıdır.

## Çekirdek Bileşenler
1. **config.py**:
   - Merkezi model yapılandırmasını (`gemini-4-hydrogen`), yedek modelleri (`gemini-3.5-flash-lite`, `gemini-2.5-flash`), embedding modelini (`text-embedding-004`) ve sistem talimatlarını yönetir.
2. **core/brain.py (`Brain`)**:
   - Gemini API istemcisini başlatır, konuşma geçmişini SDK `Content` formatında tutar.
   - `429 RESOURCE_EXHAUSTED` ve `503 UNAVAILABLE` hatalarında exponential backoff (`1.5 sn`, `3.0 sn`) ve otomatik yedek model geçişi uygular.
   - Uzun süreli belleği sistem talimatına enjekte eder ve yerel bilgi bankasından gelen RAG bağlamını yanıtlara dahil eder.
3. **core/memory.py (`MemoryManager`)**:
   - Oturum bazlı sohbet geçmişlerini `data/sessions/` altında JSON formatında atomik olarak saklar ve geri yükler.
4. **core/long_term_memory.py (`LongTermMemory`)**:
   - Kullanıcıya ait kalıcı bilgileri (`isim`, `tercihler`, `projeler`, `hedefler`) `data/long_term_memory.json` içinde saklar.
   - Her kullanıcı mesajından sonra arka planda hafif bir çağrıyla yeni gerçekleri çıkarıp tekrarları önleyerek birleştirir.
5. **core/knowledge.py (`KnowledgeBase`)**:
   - `knowledge_base/` dizinindeki `.pdf`, `.txt`, `.md` ve `.py` dosyalarını okur ve parçalara (chunk) ayırır.
   - `text-embedding-004` ile vektör indeksi oluşturup `data/vector_store.json` dosyasına kaydeder; embedding servisi erişilemezse BM25 tabanlı anahtar kelime aramasına geçer.
6. **main.py**:
   - `rich` tabanlı terminal sohbet arayüzüdür. `/yeni`, `/gecmis`, `/hafiza`, `/belgeler`, `/yardim`, `/temizle` ve `/cikis` komutlarını sunar.
