# prep.py
import json, datasets
from pathlib import Path

raw = [json.loads(l) for l in Path("dpo_math_data.jsonl").read_text().splitlines()]

def make_prompt(row):
    # Add the standard Llama-3 instruction wrapper
    return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{row['prompt']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

ds = datasets.Dataset.from_list([
    {"prompt": make_prompt(r),
     "chosen": r["chosen"],
     "rejected": r["rejected"]}
    for r in raw
])

# ds = ds.train_test_split(test_size=0.1, seed=42)
ds.save_to_disk("math_dpo_dataset")
print("Dataset ready:", ds)