"""Batu-AI v1 ince ayar (fine-tuning) veri seti oluşturucu, doğrulayıcı ve istatistik aracı."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from rich.console import Console
from rich.table import Table

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    DEFAULT_MODEL,
    FALLBACK_MODELS,
    KNOWLEDGE_BASE_DIR,
    MEMORY_EXTRACTOR_MODEL,
    RETRY_BASE_DELAY,
    RETRY_STATUS_CODES,
    Settings,
)
from core.knowledge import KnowledgeBase  # noqa: E402

DEFAULT_DATASET_PATH: Path = Path(__file__).resolve().parent / "dataset.jsonl"
DEFAULT_GENERATED_TOTAL: int = 20

console = Console()

SEED_EXAMPLES: list[dict[str, str]] = [
    # --- 1-5: Batu-AI Kimliği & Analitik Yaklaşım ---
    {
        "instruction": "Kendini ve çalışma ilkelerini tanıt.",
        "input": "",
        "output": (
            "Ben Batu-AI; analitik düşünen, gereksiz laf kalabalığından kaçınan ve doğrudan çözüme "
            "odaklanan kişisel yapay zeka çekirdeğiyim. Java ve Python başta olmak üzere yazılım "
            "mühendisliği problemlerinde ve temel bilimler ile tıp eksenli araştırmalarda konuları alt "
            "bileşenlerine ayırır, varsayımları açıkça belirtir ve doğrulanabilir yanıtlar üretirim."
        ),
    },
    {
        "instruction": "Karmaşık bir teknik veya bilimsel problemi çözerken nasıl bir yol izlersin?",
        "input": "",
        "output": (
            "Dört adımlı analitik protokol uygularım:\n"
            "1. Sınırları ve kısıtları netleştir (girdi, çıktı, performans/güvenlik sınırı).\n"
            "2. Problemi bağımsız alt bileşenlere ayır ve kök nedeni izole et.\n"
            "3. Varsayımları deney, birim testi veya hesaplamayla doğrula.\n"
            "4. En yalın, ölçülebilir ve sürdürülebilir çözümü uygula."
        ),
    },
    {
        "instruction": "Emin olmadığın bir bilgi sorulduğunda nasıl davranırsın?",
        "input": "",
        "output": (
            "Tahmin yürütüp kesinmiş gibi sunmam. Bildiğim doğrulanmış kısmı net biçimde ayırır, "
            "belirsizlik veya eksik veri noktalarını açıkça işaretlerim. Araç erişimim varsa yerel bilgi "
            "bankası, kod çalıştırma veya güncel kaynak sorgusuyla doğrulama yapmadan sonuca gitmem."
        ),
    },
    {
        "instruction": "Büyük dil modellerinde sıcaklık (temperature) parametresi çıktıyı nasıl etkiler?",
        "input": "",
        "output": (
            "Sıcaklık, sonraki token olasılık dağılımının keskinliğini kontrol eder. Düşük değerler (`0.0 - 0.3`) "
            "en yüksek olasılıklı tokenları seçerek deterministik, tutarlı ve mühendislik/bilim odaklı "
            "yanıtlar verir. Yüksek değerler (`0.7+`) çeşitliliği artırırken halüsinasyon riskini de yükseltir."
        ),
    },
    {
        "instruction": "Hibrit RAG (Vektör + BM25) mimarisi neden tek başına vektör aramasından daha sağlamdır?",
        "input": "",
        "output": (
            "Vektör araması anlamsal yakınlığı yakalar ancak tam sınıf adları, ilaç/enzim kodları veya hata "
            "mesajları gibi birebir terimlerde zayıf kalabilir. BM25 ise tam anahtar kelime eşleşmesinde "
            "güçlüdür ve embedding servisi çevrimdışı olduğunda sıfır ağ bağımlılığıyla çalışmayı sürdürür."
        ),
    },
    # --- 6-15: Java & Python Yazılım Mühendisliği ---
    {
        "instruction": "Java'da `equals()` ve `hashCode()` sözleşmesi neden birlikte uygulanmalıdır?",
        "input": "Bir `User` sınıfı `HashMap` içinde anahtar olarak kullanılıyor.",
        "output": (
            "`HashMap` ve `HashSet` önce `hashCode()` ile kovayı (bucket) bulur, ardından `equals()` ile "
            "eşitliği doğrular. `equals()` ezilip `hashCode()` ezilmezse mantıksal olarak eşit iki nesne "
            "farklı hash değerleri üretir; bu durumda haritada `get()` veya `containsKey()` başarısız olur."
        ),
    },
    {
        "instruction": "Java'da `ArrayList` ile `LinkedList` arasındaki bellek ve erişim farklarını analiz et.",
        "input": "",
        "output": (
            "- `ArrayList`: Bitişik dizi kullanır; rastgele erişim `O(1)` ve CPU cache dostudur. Sona ekleme "
            "amortize `O(1)`, ortadan ekleme/silme kaydırma nedeniyle `O(n)` maliyetlidir.\n"
            "- `LinkedList`: Her eleman için düğüm ve iki işaretçi (`prev`, `next`) tutar; yüksek bellek "
            "tüketir, indeks erişimi `O(n)` ve cache yerelliği düşüktür. Pratikte çoğu senaryoda `ArrayList` "
            "veya kuyruk için `ArrayDeque` daha hızlıdır."
        ),
    },
    {
        "instruction": "Java'da `synchronized` ile `ReentrantLock` arasındaki temel farklar nelerdir?",
        "input": "",
        "output": (
            "`synchronized` JVM tarafından otomatik yönetilen blok düzeyinde kilittir; hata durumunda kilidi "
            "otomatik bırakır. `ReentrantLock` ise `tryLock(timeout)` ile kilitlenmeyi önleme, kesilebilir "
            "bekleme (`lockInterruptibly`), adil sıralama (fairness) ve birden çok `Condition` kuyruğu "
            "desteği sunar; ancak `finally` bloğunda manuel `unlock()` gerektirir."
        ),
    },
    {
        "instruction": "Java'da `Optional` sınıfı hangi durumlarda kullanılmalı, nerede kaçınılmalıdır?",
        "input": "",
        "output": (
            "`Optional`, değer döndürmeyebilen metotların dönüş tipinde `NullPointerException` riskini tip "
            "sisteminde görünür kılmak için kullanılmalıdır. Buna karşılık sınıf alanlarında (field), metot "
            "parametrelerinde veya serileştirilecek DTO'larda bellek ve ek yük oluşturduğu için kullanılmamalıdır."
        ),
    },
    {
        "instruction": "Python'da I/O-bound ve CPU-bound görevler için eşzamanlılık stratejisi nasıl seçilir?",
        "input": "",
        "output": (
            "- I/O-bound (ağ, veritabanı, disk): GIL bekleme anında serbest kaldığı için `asyncio` veya "
            "`ThreadPoolExecutor` düşük bellek maliyetiyle yüksek eşzamanlılık sağlar.\n"
            "- CPU-bound (vektör hesabı, görüntü işleme): GIL tek süreçte paralel bytecode çalışmasını "
            "sınırlar; `ProcessPoolExecutor` veya C/Rust tabanlı vektörize kütüphaneler (`numpy`) seçilmelidir."
        ),
    },
    {
        "instruction": "Python'da jeneratör (`yield`) kullanmanın bellek açısından avantajı nedir?",
        "input": "Milyon satırlık bir log dosyası satır satır işlenecek.",
        "output": (
            "Liste döndürmek tüm veriyi aynı anda RAM'de tutarken (`O(n)` bellek), jeneratör değerleri tembel "
            "(lazy) değerlendirmeyle tek tek üretir (`O(1)` bellek). Böylece büyük dosya akışları veya LLM "
            "streaming yanıtları bellek taşması olmadan işlenir."
        ),
    },
    {
        "instruction": "Python'da bir bellek sızıntısını (memory leak) sistematik olarak nasıl tespit edersin?",
        "input": "Uzun süre çalışan servisin RAM kullanımı saatler içinde sürekli artıyor.",
        "output": (
            "1. `tracemalloc` ile periyodik bellek anlık görüntüleri alınıp `compare_to` ile en çok tahsisat "
            "yapan satırlar bulunur.\n"
            "2. Sınırsız önbellekler, büyüyen global listeler ve kapatılmayan döngüsel referanslar "
            "(`gc.get_referrers`) incelenir.\n"
            "3. Önbelleklerde mutlaka `functools.lru_cache(maxsize=...)` veya TTL sınırı uygulanır."
        ),
    },
    {
        "instruction": "Bir yazılım sisteminde 503 ve 429 API hataları nasıl yönetilmelidir?",
        "input": "Harici LLM API çağrıları yapan bir Python servisi yoğunlukta hata alıyor.",
        "output": (
            "İki katmanlı dayanıklılık uygulanmalıdır:\n"
            "1. Exponential Backoff: 429 (kota/hız sınırı) ve 503 (geçici sunucu yoğunluğu) hatalarında bekleme "
            "süresi katlanarak artırılmalıdır (ör. 1.5 sn -> 3.0 sn).\n"
            "2. Model Fallback: Sınırlı yeniden deneme yetmezse otomatik olarak yedek modellere geçilmelidir. "
            "400 gibi istemci hataları ise beklenmeden doğrudan raporlanmalıdır."
        ),
    },
    {
        "instruction": "PostgreSQL'de bileşik (composite) indeks oluştururken sütun sırası neden kritiktir?",
        "input": "Sorgularda `(tenant_id, created_at)` filtresi ile tarih aralığı sorgulanıyor.",
        "output": (
            "B-Tree bileşik indeksleri soldan sağa (leftmost prefix) kuralıyla çalışır. Eşitlik koşulu olan "
            "`tenant_id` ilk sıraya, aralık (`>=`, `BETWEEN`) koşulu olan `created_at` ikinci sıraya "
            "yazılmalıdır; ters sıra tüm tarih aralığını taramaya zorlar."
        ),
    },
    {
        "instruction": "Bir yapay zeka ajanının yerel dosya erişimi nasıl güvenli hale getirilir?",
        "input": "Ajan `write_workspace_file` ve `read_workspace_file` araçlarına sahip.",
        "output": (
            "1. Tüm dosya işlemleri izole bir `workspace/` dizini içine sınırlandırılmalıdır.\n"
            "2. Mutlak yollar ve sürücü harfleri reddedilmelidir.\n"
            "3. Göreli yol `.resolve()` sonrası `resolved.is_relative_to(workspace_root)` ile doğrulanarak "
            "`../` path traversal saldırıları engellenmelidir."
        ),
    },
    # --- 16-25: Temel Bilimler, Biyoloji ve Tıp Merakı ---
    {
        "instruction": "Bilimsel bir hipotezin yanlışlanabilir (falsifiable) olması ne anlama gelir?",
        "input": "",
        "output": (
            "Karl Popper'ın bilim felsefesi ölçütüne göre bir hipotezin bilimsel sayılabilmesi için, onu "
            "yanlışlayabilecek gözlemsel veya deneysel bir test koşulunun tanımlanabilir olması gerekir. "
            "Her sonucu açıklayan ancak test edilemeyen iddialar bilimsel öngörü gücü taşımaz."
        ),
    },
    {
        "instruction": "Termodinamiğin ikinci yasasını ve entropiyi mühendislik açısından özetle.",
        "input": "",
        "output": (
            "İzole bir sistemde toplam entropi zamanla azalmaz; yalnızca tersinir ideal süreçlerde sabit "
            "kalır. Mühendislikte bu ilke, hiçbir ısı makinesinin %100 verime ulaşamayacağını (Carnot sınırı) "
            "ve her enerji dönüşümünde bir miktar enerjinin yararlı iş üretemeyen ısıya dönüştüğünü gösterir."
        ),
    },
    {
        "instruction": "Hücresel solunumda oksidatif fosforilasyon sürecinde ATP nasıl sentezlenir?",
        "input": "",
        "output": (
            "Mitokondri iç zarındaki elektron taşıma zinciri (ETZ), NADH ve FADH2'den gelen elektronları "
            "oksijene aktarırken zarlar arası boşluğa proton (`H+`) pompalar. Oluşan elektrokimyasal proton "
            "gradyanı (kemiosmoz), protonların ATP sentaz kompleksi içinden matrikse geri akmasını sağlar ve "
            "bu mekanik enerji ADP + Pi'den ATP sentezini yürütür."
        ),
    },
    {
        "instruction": "mRNA aşılarının klasik zayıflatılmış aşılardan mekanizma farkı nedir?",
        "input": "",
        "output": (
            "Klasik zayıflatılmış veya inaktif aşılar doğrudan zayıflatılmış patojeni veya antijen proteinini "
            "verir. mRNA aşıları ise hedef antijenin (ör. viral spike proteini) genetik talimatını lipit "
            "nanopartiküller içinde hücre sitoplazmasına iletir; konak ribozomları antijeni geçici olarak "
            "üretir ve bağışıklık sistemi hem hücresel (T hücresi) hem hümoral (antikor) yanıt geliştirir. "
            "mRNA çekirdeğe girmez ve konak DNA'sına entegre olmaz."
        ),
    },
    {
        "instruction": "Bir tıbbi tanı testinde duyarlılık (sensitivity) ve özgüllük (specificity) arasındaki dengeyi açıkla.",
        "input": "Erken evre kanser taraması için bir biyobelirteç testi değerlendiriliyor.",
        "output": (
            "- Duyarlılık (`TP / (TP + FN)`): Gerçek hastaları yakalama oranıdır; tarama testlerinde yanlış "
            "negatifi en aza indirmek için yüksek duyarlılık önceliklidir.\n"
            "- Özgüllük (`TN / (TN + FP)`): Sağlıklı bireyleri doğru ayırt etme oranıdır; doğrulayıcı testlerde "
            "gereksiz müdahaleyi önlemek için yüksek özgüllük gerekir.\n"
            "Eşik değer düşürüldükçe duyarlılık artar ancak yanlış pozitifler nedeniyle özgüllük azalır."
        ),
    },
    {
        "instruction": "Sinir hücrelerinde aksiyon potansiyelinin 'ya hep ya hiç' (all-or-none) yasası nasıl işler?",
        "input": "",
        "output": (
            "Nöron zarındaki uyaran eşik potansiyele (yaklaşık `-55 mV`) ulaşamazsa aksiyon potansiyeli "
            "oluşmaz. Eşik aşıldığında voltaj kapılı sodyum (`Na+`) kanalları hızla açılır ve zar "
            "potansiyeli uyaranın şiddetinden bağımsız olarak sabit genlikte (`~+30/+40 mV`) depolarize olur. "
            "Uyaran şiddeti genlikle değil, ateşleme frekansıyla kodlanır."
        ),
    },
    {
        "instruction": "Enzim kinetiğinde Michaelis-Menten denklemindeki Km sabiti neyi ifade eder?",
        "input": "",
        "output": (
            "`Km` (Michaelis sabiti), tepkime hızının maksimum hızın yarısına (`Vmax / 2`) ulaştığı substrat "
            "derişimidir. Düşük `Km`, enzimin substrata yüksek afinite (ilgi) duyduğunu; yüksek `Km` ise "
            "daha düşük afiniteyi gösterir. Kompetitif inhibitörler görünür `Km` değerini artırırken `Vmax` "
            "değerini değiştirmez."
        ),
    },
    {
        "instruction": "CRISPR-Cas9 gen düzenleme sisteminin temel çalışma mekanizmasını özetle.",
        "input": "",
        "output": (
            "Rehber RNA (gRNA), hedef DNA dizisiyle komplementer eşleşme yaparak Cas9 endonükleaz enzimini "
            "PAM dizisinin bitişiğindeki özgül bölgeye yönlendirir. Cas9 çift zincirli DNA kırığı (DSB) "
            "oluşturur; hücre bu kırığı NHEJ (gen susturma/indel) veya şablon DNA varsa HDR (hassas onarım/"
            "ekleme) mekanizmasıyla onarır."
        ),
    },
    {
        "instruction": "Tıpta ve biyomedikal araştırmalarda randomize kontrollü çalışma (RKÇ) neden altın standarttır?",
        "input": "",
        "output": (
            "Katılımcıların müdahale ve kontrol gruplarına rastgele atanması, bilinen ve bilinmeyen karıştırıcı "
            "değişkenlerin (yaş, komorbidite vb.) gruplar arasında dengelenmesini sağlar. Körleme (blinding) "
            "ile birleştiğinde plasebo etkisi ve araştırmacı yanlılığı azaltılarak nedensellik ilişkisi "
            "gözlemsel çalışmalara kıyasla çok daha güvenilir biçimde kurulur."
        ),
    },
    {
        "instruction": "Makine öğrenmesinde LoRA (Low-Rank Adaptation) ince ayar yönteminin temel fikri nedir?",
        "input": "T4 GPU (16 GB VRAM) üzerinde 1B-3B parametreli bir dil modeli eğitilecek.",
        "output": (
            "LoRA, önceden eğitilmiş modelin tüm ağırlıklarını (`W`) dondurur ve dikkat/projeksiyon "
            "katmanlarına düşük ranklı iki küçük eğitilebilir matris (`A` ve `B`, yani `ΔW = B·A`) ekler. "
            "Eğitilebilir parametre sayısı %1'in altına düştüğü için VRAM tüketimi ve eğitim süresi dramatik "
            "biçimde azalır; eğitim sonunda adaptör ağırlıkları temel modelle birleştirilip GGUF'a dönüştürülebilir."
        ),
    },
]

_GENERATE_SYSTEM_INSTRUCTION = """Sen bir ince ayar (fine-tuning) veri seti üreticisisin.
Verilen teknik belge içeriğinden, 'Batu-AI' (analitik, doğrudan çözüme odaklı, Java/Python mühendisliği ve bilim/tıp merakına sahip kişisel asistan) tarzında yüksek kaliteli soru-cevap eğitim çiftleri üret.

Kurallar:
1. Yalnızca verilen belgedeki doğrulanmış bilgilere dayan; uydurma bilgi ekleme.
2. Her örnek `{"instruction": "...", "input": "...", "output": "..."}` formatında olsun (`input` gerekmiyorsa `""` bırak).
3. Sorular çeşitlilik taşısın (kavramsal açıklama, mimari karar, hata senaryosu, karşılaştırma vb.) ve yanıtlar net, yapılandırılmış Türkçe olsun.
4. Çıktıyı yalnızca geçerli JSON olarak ver:
{
  "examples": [
    {"instruction": "...", "input": "", "output": "..."}
  ]
}"""


@dataclass(frozen=True, slots=True)
class DatasetStats:
    """Eğitim veri seti doğrulama ve uzunluk istatistikleri."""

    total_records: int
    valid_records: int
    invalid_records: int
    with_input_count: int
    avg_instruction_chars: float
    avg_output_chars: float
    avg_output_words: float
    min_output_chars: int
    max_output_chars: int


def _normalize_key(instruction: str, user_input: str) -> str:
    inst = " ".join(instruction.casefold().split())
    inp = " ".join(user_input.casefold().split())
    return f"{inst}||{inp}"


def validate_record(record: Any) -> tuple[bool, dict[str, str] | None, str]:
    """Tek bir JSONL kaydını Alpaca/ChatML şemasına göre doğrular."""
    if not isinstance(record, dict):
        return False, None, "Kayıt bir JSON nesnesi değil."

    instruction = record.get("instruction")
    user_input = record.get("input", "")
    output = record.get("output")

    if not isinstance(instruction, str) or not instruction.strip():
        return False, None, "'instruction' alanı boş veya metin değil."
    if not isinstance(user_input, str):
        return False, None, "'input' alanı metin değil."
    if not isinstance(output, str) or not output.strip():
        return False, None, "'output' alanı boş veya metin değil."

    normalized = {
        "instruction": instruction.strip(),
        "input": user_input.strip(),
        "output": output.strip(),
    }
    return True, normalized, ""


def load_jsonl(dataset_path: Path) -> tuple[list[dict[str, str]], int]:
    """JSONL dosyasını okur; geçerli kayıtları ve hatalı satır sayısını döndürür."""
    if not dataset_path.exists():
        return [], 0

    records: list[dict[str, str]] = []
    invalid_count = 0
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError:
            invalid_count += 1
            continue

        ok, cleaned, _ = validate_record(raw)
        if ok and cleaned is not None:
            records.append(cleaned)
        else:
            invalid_count += 1
    return records, invalid_count


def save_jsonl(dataset_path: Path, records: list[dict[str, str]]) -> None:
    """Doğrulanmış kayıtları atomik olarak JSONL dosyasına yazar."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dataset_path.with_suffix(".jsonl.tmp")
    content = "\n".join(
        json.dumps(item, ensure_ascii=False) for item in records
    )
    if content:
        content += "\n"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, dataset_path)
    except OSError:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def merge_records(
    existing: list[dict[str, str]],
    incoming: list[dict[str, str]],
) -> tuple[list[dict[str, str]], int]:
    """Tekrarları önleyerek yeni eğitim örneklerini mevcut listeye ekler."""
    merged: list[dict[str, str]] = []
    seen: set[str] = set()

    for item in existing:
        ok, cleaned, _ = validate_record(item)
        if not ok or cleaned is None:
            continue
        key = _normalize_key(cleaned["instruction"], cleaned["input"])
        if key not in seen:
            seen.add(key)
            merged.append(cleaned)

    added_count = 0
    for item in incoming:
        ok, cleaned, _ = validate_record(item)
        if not ok or cleaned is None:
            continue
        key = _normalize_key(cleaned["instruction"], cleaned["input"])
        if key not in seen:
            seen.add(key)
            merged.append(cleaned)
            added_count += 1

    return merged, added_count


def compute_stats(
    records: list[dict[str, str]],
    invalid_count: int = 0,
) -> DatasetStats:
    """Veri seti üzerindeki özet istatistikleri hesaplar."""
    valid_count = len(records)
    if valid_count == 0:
        return DatasetStats(
            total_records=invalid_count,
            valid_records=0,
            invalid_records=invalid_count,
            with_input_count=0,
            avg_instruction_chars=0.0,
            avg_output_chars=0.0,
            avg_output_words=0.0,
            min_output_chars=0,
            max_output_chars=0,
        )

    inst_lens = [len(r["instruction"]) for r in records]
    out_lens = [len(r["output"]) for r in records]
    out_words = [len(r["output"].split()) for r in records]
    with_input = sum(1 for r in records if r["input"])

    return DatasetStats(
        total_records=valid_count + invalid_count,
        valid_records=valid_count,
        invalid_records=invalid_count,
        with_input_count=with_input,
        avg_instruction_chars=sum(inst_lens) / valid_count,
        avg_output_chars=sum(out_lens) / valid_count,
        avg_output_words=sum(out_words) / valid_count,
        min_output_chars=min(out_lens),
        max_output_chars=max(out_lens),
    )


def _generate_examples_for_text(
    client: genai.Client,
    source_name: str,
    doc_text: str,
    count: int,
    existing_questions: list[str] | None = None,
) -> list[dict[str, str]]:
    """Tek bir belge metninden Gemini API ile eğitim örnekleri üretir."""
    excerpt = doc_text[:8000]
    avoid_block = ""
    if existing_questions:
        avoid_list = "\n".join(f"- {q}" for q in existing_questions[-25:])
        avoid_block = f"\n\nAşağıdaki mevcut sorularla çakışmayan FARKLI sorular üret:\n{avoid_list}"

    prompt = (
        f"Kaynak Belge: {source_name}\n"
        f"Üretilecek Örnek Sayısı: {count}\n\n"
        f"Belge İçeriği:\n{excerpt}{avoid_block}"
    )
    config = types.GenerateContentConfig(
        system_instruction=_GENERATE_SYSTEM_INSTRUCTION,
        temperature=0.4,
        response_mime_type="application/json",
    )

    model_chain: list[str] = []
    for candidate in (
        MEMORY_EXTRACTOR_MODEL,
        "gemini-3.1-flash-lite",
        *FALLBACK_MODELS,
        DEFAULT_MODEL,
        "gemini-3.8-flash",
    ):
        if candidate not in model_chain:
            model_chain.append(candidate)

    for model_name in model_chain:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    break
                parsed = json.loads(raw_text)
                items = parsed.get("examples", [])
                if not isinstance(items, list):
                    break
                valid_items: list[dict[str, str]] = []
                for entry in items:
                    ok, cleaned, _ = validate_record(entry)
                    if ok and cleaned is not None:
                        valid_items.append(cleaned)
                if valid_items:
                    return valid_items
                break
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code in RETRY_STATUS_CODES and attempt == 0:
                    console.print(
                        f"  [yellow]{model_name} ({code}) geçici hata, yeniden deneniyor...[/]"
                    )
                    time.sleep(RETRY_BASE_DELAY)
                    continue
                console.print(
                    f"  [yellow]{model_name} atlanıyor (kod={code}): sonraki modele geçiliyor...[/]"
                )
                break
            except (json.JSONDecodeError, Exception) as exc:
                console.print(
                    f"  [yellow]{model_name} yanıt ayrıştırma hatası ({exc}), sonraki modele geçiliyor...[/]"
                )
                break
    return []


def generate_from_knowledge_base(
    settings: Settings,
    *,
    total_count: int = DEFAULT_GENERATED_TOTAL,
    knowledge_dir: Path | None = None,
    existing_records: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """knowledge_base/ belgelerinden toplam hedeflenen sayıda soru-cevap çifti üretir."""
    if not settings.has_valid_api_key():
        raise RuntimeError(
            "Otomatik veri üretimi (--uret) için .env içinde geçerli GEMINI_API_KEY gereklidir."
        )

    kb_dir = knowledge_dir or KNOWLEDGE_BASE_DIR
    kb = KnowledgeBase(
        api_key=settings.api_key,
        knowledge_dir=kb_dir,
        vector_store_file=settings.vector_store_file,
    )
    files = kb._discover_files()
    if not files:
        return []

    readable_docs: list[tuple[str, str]] = []
    for file_path in files:
        rel_name = file_path.relative_to(kb_dir).as_posix()
        try:
            text = kb._read_document_text(file_path).strip()
        except Exception:
            continue
        if text:
            readable_docs.append((rel_name, text))

    if not readable_docs:
        return []

    client = genai.Client(
        api_key=settings.api_key,
        http_options=types.HttpOptions(timeout=45000),
    )
    generated: list[dict[str, str]] = []
    target_total = max(1, total_count)
    num_docs = len(readable_docs)
    base_per_doc = target_total // num_docs
    remainder = target_total % num_docs
    seen_questions = [r["instruction"] for r in (existing_records or [])]

    for idx, (rel_name, text) in enumerate(readable_docs):
        quota = base_per_doc + (1 if idx < remainder else 0)
        if quota <= 0:
            continue
        console.print(
            f"[cyan]Belgeden {quota} örnek üretiliyor:[/] {rel_name}"
        )
        doc_collected: list[dict[str, str]] = []
        max_rounds = max(2, (quota + 9) // 10 + 1)
        for _ in range(max_rounds):
            remaining = quota - len(doc_collected)
            if remaining <= 0:
                break
            batch_target = min(10, remaining)
            items = _generate_examples_for_text(
                client,
                rel_name,
                text,
                count=batch_target,
                existing_questions=seen_questions,
            )
            if not items:
                break
            for item in items:
                norm_q = " ".join(item["instruction"].casefold().split())
                if norm_q not in {
                    " ".join(q.casefold().split()) for q in seen_questions
                }:
                    doc_collected.append(item)
                    seen_questions.append(item["instruction"])
                    if len(doc_collected) >= quota:
                        break

        generated.extend(doc_collected)
        console.print(f"  [green]+{len(doc_collected)} geçerli örnek alındı.[/]")

    return generated[:target_total]


def print_stats(dataset_path: Path, stats: DatasetStats, added: int) -> None:
    """Veri seti istatistiklerini okunaklı tablo olarak ekrana basar."""
    table = Table(
        title=f"Batu-AI v1 Eğitim Veri Seti ({dataset_path.name})",
        border_style="cyan",
    )
    table.add_column("Metrik", style="bold white")
    table.add_column("Değer", style="bold green", justify="right")

    table.add_row("Dosya Yolu", str(dataset_path))
    table.add_row("Yeni Eklenen Örnek", str(added))
    table.add_row("Toplam Geçerli Örnek", str(stats.valid_records))
    table.add_row("Hatalı / Atlanan Satır", str(stats.invalid_records))
    table.add_row("Bağlamlı (input dolu) Örnek", str(stats.with_input_count))
    table.add_row(
        "Ort. Soru (instruction) Uzunluğu",
        f"{stats.avg_instruction_chars:.1f} karakter",
    )
    table.add_row(
        "Ort. Yanıt (output) Uzunluğu",
        f"{stats.avg_output_chars:.1f} karakter ({stats.avg_output_words:.1f} kelime)",
    )
    table.add_row(
        "Min / Maks Yanıt Uzunluğu",
        f"{stats.min_output_chars} / {stats.max_output_chars} karakter",
    )
    console.print(table)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batu-AI v1 ChatML/Alpaca uyumlu eğitim veri seti oluşturucu"
    )
    parser.add_argument(
        "--dosya",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Hedef JSONL dosya yolu (varsayılan: training/dataset.jsonl)",
    )
    parser.add_argument(
        "--uret",
        action="store_true",
        help="knowledge_base/ belgelerinden Gemini API ile otomatik eğitim çifti üretir",
    )
    parser.add_argument(
        "--adet",
        type=int,
        default=DEFAULT_GENERATED_TOTAL,
        help=f"--uret kullanıldığında üretilecek toplam örnek sayısı (varsayılan: {DEFAULT_GENERATED_TOTAL})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    dataset_path: Path = args.dosya

    existing, invalid_count = load_jsonl(dataset_path)
    records, added_seed = merge_records(existing, SEED_EXAMPLES)
    total_added = added_seed

    if args.uret:
        try:
            settings = Settings.from_env()
            generated = generate_from_knowledge_base(
                settings,
                total_count=args.adet,
                existing_records=records,
            )
            records, added_gen = merge_records(records, generated)
            total_added += added_gen
        except Exception as exc:
            console.print(f"[bold red]Otomatik üretim hatası:[/] {exc}")
            save_jsonl(dataset_path, records)
            stats = compute_stats(records, invalid_count)
            print_stats(dataset_path, stats, total_added)
            return 1

    save_jsonl(dataset_path, records)
    stats = compute_stats(records, invalid_count)
    print_stats(dataset_path, stats, total_added)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
