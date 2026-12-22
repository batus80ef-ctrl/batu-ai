"""Google Colab (T4 GPU) üzerinde Unsloth ile Batu-AI v1 LoRA Fine-Tuning & GGUF Dışa Aktarma.

Colab Kurulum Hücresi (ilk hücrede çalıştırın):
    !pip install -q unsloth
    !pip install -q --no-deps trl peft accelerate bitsandbytes
"""

from __future__ import annotations

import shutil
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Merkezi Eğitim Yapılandırması
# ---------------------------------------------------------------------------
BASE_MODEL = "unsloth/gemma-3-1b-it"  # Alternatif: "unsloth/Qwen2.5-3B-Instruct"
DATASET_PATH = "dataset.jsonl"  # Colab'a training/dataset.jsonl dosyasını yükleyin
OUTPUT_DIR = "batu_ai_outputs"
GGUF_DIR = "batu_ai_gguf"
FINAL_GGUF_NAME = "batu-ai-v1-Q4_K_M.gguf"

MAX_SEQ_LENGTH = 2048
LORA_RANK = 16
LORA_ALPHA = 16
NUM_TRAIN_EPOCHS = 3
LEARNING_RATE = 2e-4

SYSTEM_PROMPT = (
    "Sen Batu'nun kişisel yapay zeka çekirdeği Batu-AI'sın. "
    "Analitik düşünen, gereksiz laf kalabalığı yapmayan, Java/Python yazılım mühendisliği "
    "ve temel bilimler/tıp alanlarında teknik derinliği yüksek, doğrudan çözüme odaklanan yanıtlar verirsin."
)


def main() -> None:
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template

    if not Path(DATASET_PATH).exists():
        raise FileNotFoundError(
            f"'{DATASET_PATH}' bulunamadı. Lütfen training/dataset.jsonl dosyasını Colab çalışma alanına yükleyin."
        )

    # 2. Temel Model ve Tokenizer Yükleme (4-bit QLoRA - T4 16GB VRAM uyumlu)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    chat_template_name = (
        "qwen-2.5" if "qwen" in BASE_MODEL.lower() else "gemma-3"
    )
    tokenizer = get_chat_template(
        tokenizer,
        chat_template=chat_template_name,
    )

    # 3. LoRA Adaptör Katmanlarının Eklenmesi
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # 4. JSONL Veri Setini Chat Şablonuna Dönüştürme
    raw_dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    def format_prompts(examples: dict) -> dict:
        texts: list[str] = []
        for instruction, user_input, output in zip(
            examples["instruction"],
            examples["input"],
            examples["output"],
        ):
            user_content = (
                f"{instruction}\n\nBağlam:\n{user_input}"
                if user_input and user_input.strip()
                else instruction
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": output},
            ]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(rendered)
        return {"text": texts}

    formatted_dataset = raw_dataset.map(format_prompts, batched=True)

    # 5. SFTTrainer ile LoRA İnce Ayar (T4 GPU Optimize)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=NUM_TRAIN_EPOCHS,
            learning_rate=LEARNING_RATE,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=42,
            output_dir=OUTPUT_DIR,
            report_to="none",
        ),
    )

    print("Eğitim başlatılıyor...")
    trainer.train()

    # 6. Q4_K_M Kuantizasyonu ile GGUF Olarak Dışa Aktarma
    print("GGUF (Q4_K_M) dışa aktarımı başlatılıyor...")
    model.save_pretrained_gguf(
        GGUF_DIR,
        tokenizer,
        quantization_method="q4_k_m",
    )

    gguf_files = sorted(Path(GGUF_DIR).glob("*.gguf"))
    if not gguf_files:
        gguf_files = sorted(Path(".").glob("*.gguf"))

    if not gguf_files:
        raise RuntimeError("GGUF çıktı dosyası bulunamadı.")

    target_gguf = Path(FINAL_GGUF_NAME)
    shutil.copy2(gguf_files[0], target_gguf)
    size_mb = target_gguf.stat().st_size / (1024 * 1024)
    print(f"Hazır: '{target_gguf}' ({size_mb:.1f} MB) oluşturuldu.")

    # Colab'dan otomatik indirmek için isteğe bağlı:
    # from google.colab import files
    # files.download(FINAL_GGUF_NAME)


if __name__ == "__main__":
    main()
