import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

def load_dataset(path: str = "data/dataset_actuariel.json") -> Dataset:
    """Charge le dataset actuariel."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Format prompt Alpaca
    def format_prompt(example):
        return {
            "text": f"""### Instruction:
{example['instruction']}

### Response:
{example['output']}"""
        }

    dataset = Dataset.from_list(data)
    dataset = dataset.map(format_prompt)
    return dataset

def finetune(
    model_name: str = "mistralai/Mistral-7B-v0.1",
    output_dir: str = "data/mistral-actuariel-lora"
):
    """Fine-tune Mistral-7B avec QLoRA sur le dataset actuariel."""

    print(f"🚀 Chargement du modèle {model_name}...")

    # Quantification 4-bit pour tenir dans 8 Go VRAM
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    # Chargement modèle
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )

    # Indispensable pour que le gradient checkpointing fonctionne avec PEFT
    model.enable_input_require_grads()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("✅ Modèle chargé en 4-bit")

    # Config LoRA
    lora_config = LoraConfig(
        r=16,                    # Rang LoRA
        lora_alpha=32,           # Scaling
        target_modules=[         # Modules à fine-tuner
            "q_proj", "k_proj",
            "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Dataset
    dataset = load_dataset()
    print(f"✅ Dataset chargé : {len(dataset)} exemples")

    # Arguments d'entraînement (API SFTConfig récente : remplace TrainingArguments
    # + les anciens kwargs dataset_text_field / max_seq_length du SFTTrainer)
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,          # <-- clé pour tenir en 8 Go VRAM
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=2e-4,
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_steps=50,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",
        dataset_text_field="text",
        max_length=1024,
        packing=False,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        processing_class=tokenizer,  # remplace l'ancien kwarg "tokenizer"
    )

    print("🚀 Début du fine-tuning...")
    trainer.train()

    # Sauvegarde
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"✅ Modèle sauvegardé dans {output_dir}")

if __name__ == "__main__":
    # Vérification GPU
    print(f"GPU disponible : {torch.cuda.is_available()}")
    print(f"GPU : {torch.cuda.get_device_name(0)}")
    print(f"VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} Go")

    finetune()