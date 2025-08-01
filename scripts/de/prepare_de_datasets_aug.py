# scripts/de/prepare_de_datasets.py

import json
import argparse
from glob import glob
from datasets import Dataset
import os
import random

def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx == None:
        retval = None
    else:
        retval = string[idx:right_brace_idx + 1]

    return retval[7:-1]

def process_json_file(json_file, key_mapping = {"problem": "question", "type": "subject"}):
    with open(json_file) as f:
        problem = json.load(f)

    answer = last_boxed_only_string(problem["solution"])
    unique_id = "/".join(json_file.split("/")[-3:])
    problem["answer"] = answer
    problem["unique_id"] = unique_id
    problem["level"] = int(problem["level"][-1])

    for old_key in key_mapping:
        problem = {key_mapping[old_key] if key == old_key else key: value for key, value in problem.items()}

    return problem

def split_dataset(dataset, output_dir, dataname, num_problems, num_rationales):
    num_splits = (len(dataset) + num_problems - 1) // num_problems # Ceiling division
    for i in range(num_splits):
        start = i * num_problems
        end = min((i + 1) * num_problems, len(dataset))
        
        split_problems = dataset[start:end]
        dataset_split_list = []
        for problem in split_problems:
            dataset_split_list.extend([problem] * num_rationales)
            
        Dataset.from_list(dataset_split_list).save_to_disk(
            os.path.join(output_dir, f"{dataname}_r{num_rationales}s{i}")
        )
    print(f"Created {num_splits} training splits in {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare DE dataset for LbT pipeline.")
    parser.add_argument("--raw_data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_tps_to_use", type=int, default=400)
    parser.add_argument("--num_eps_per_tp", type=int, default=3)
    parser.add_argument("--train_split_ratio", type=float, default=0.8)
    parser.add_argument("--num_rationales", type=int, required=True)
    parser.add_argument("--num_problems_per_split", type=int, required=True)
    args = parser.parse_args()

    print(f"Loading and flattening all data from {args.raw_data_path}...")
    with open(args.raw_data_path, 'r') as f:
        raw_data = json.load(f)

    all_problems = []
    for super_group in raw_data:
        for problem_group in super_group:
            for q in problem_group:
                if q.get('tag') in ['original', 'generalized'] and all(k in q for k in ["question", "answer", "final_answer"]):
                    all_problems.append({
                        "unique_id": f"de_problem_{len(all_problems):04d}",
                        "question": q["question"],
                        "solution": q["answer"],
                        "answer": last_boxed_only_string(q["final_answer"])
                    })
    
    print(f"Successfully parsed a flat list of {len(all_problems)} problems.")
    
    # --- 2. Train/Test Split ---
    # We split the entire pool of problems first
    print("Creating train/test split from the entire problem pool...")
    random.seed(42)
    random.shuffle(all_problems)
    
    split_index = int(len(all_problems) * args.train_split_ratio)
    train_tps = all_problems[:split_index]
    test_tps = all_problems[split_index:]

    print(f"Training set size: {len(train_tps)} TPs.")
    print(f"Test set size: {len(test_tps)} TPs.")

    # --- 3. Save the Datasets ---
    print("Saving final datasets...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # a. The test set is just the list of test TPs
    test_set_path = os.path.join(args.output_dir, "de_test_augmented")
    Dataset.from_list(test_tps).save_to_disk(test_set_path)
    print(f"Saved augmented DE test set to {test_set_path}")
    
    # b. The "exam bank" is the full list of all problems
    exam_bank_path = os.path.join(args.output_dir, "de_exam_bank")
    Dataset.from_list(all_problems).save_to_disk(exam_bank_path)
    print(f"Saved full DE exam bank to {exam_bank_path}")
    
    # c. Create the training splits from the list of training TPs
    splits_output_dir = os.path.join(args.output_dir, "de_splits_augmented")
    os.makedirs(splits_output_dir, exist_ok=True)
    split_dataset(
        dataset=train_tps,
        output_dir=splits_output_dir,
        dataname="de_train_aug",
        num_problems=args.num_problems_per_split,
        num_rationales=args.num_rationales
    )

    print("\n--- Augmented data preparation for DE complete! ---")