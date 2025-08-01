# merge.py
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        torch_dtype="auto", device_map="auto")
tok = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

model = PeftModel.from_pretrained(base, "./llama3-math-dpo/final-lora")
merged = model.merge_and_unload()
merged.save_pretrained("./llama3-math-dpo-merged")
tok.save_pretrained("./llama3-math-dpo-merged")
