# train.py
import torch, os, json
from datasets import load_from_disk
from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        BitsAndBytesConfig)
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig

base_model = "meta-llama/Meta-Llama-3-8B-Instruct"
dataset = load_from_disk("math_dpo_dataset")

tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    # attn_implementation="flash_attention_2"  # optional, needs flash_attn
)

lora_config = LoraConfig(
    r=128,
    lora_alpha=256,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

args = DPOConfig(
    output_dir="./llama3-math-dpo",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,      # effective batch 8
    num_train_epochs=3,
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    logging_steps=5,
    eval_steps=50,
    save_steps=100,
    save_total_limit=2,
    bf16=True,
    max_prompt_length=1024,
    max_length=2048,
    beta=0.1,                           # DPO temperature
    remove_unused_columns=False,
    dataloader_pin_memory=False,
    report_to="tensorboard"
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,            # PEFT + model merging handles this
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config
)

trainer.train()
trainer.save_model("./llama3-math-dpo/final-lora")
tokenizer.save_pretrained("./llama3-math-dpo/final-lora")
