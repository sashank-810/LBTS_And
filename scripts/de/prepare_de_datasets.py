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

    print(f"Loading raw data from {args.raw_data_path}...")
    with open(args.raw_data_path, 'r') as f:
        raw_data = json.load(f)

    print("Parsing and structuring raw data with CORRECTED nested loop logic...")
    all_tps = []
    all_eps_map = {}
    
    # --- THIS IS THE CORRECTED LOGIC ---
    # The outer loop iterates through the 18 "super-groups"
    for super_group_index, super_group in enumerate(raw_data):
        # The inner loop iterates through the list of "problem-groups" within the super-group
        for problem_group_index, problem_group in enumerate(super_group):
            # Check for malformed data
            if not isinstance(problem_group, list) or not problem_group:
                continue

            # Find the original question (TP)
            original_question_list = [q for q in problem_group if q.get('tag') == 'original']
            if not original_question_list:
                continue
            
            # Find the generalized questions (EPs)
            ep_list = [q for q in problem_group if q.get('tag') == 'generalized']
            if len(ep_list) < args.num_eps_per_tp:
                continue

            # If both are found and valid, we process this problem
            tp_data = original_question_list[0]
            # Create a more robust unique ID
            tp_unique_id = f"de_tp_{super_group_index}_{problem_group_index}"

            all_tps.append({
                "unique_id": tp_unique_id,
                "question": tp_data["question"],
                "solution": tp_data["answer"],
                "answer": last_boxed_only_string(tp_data["final_answer"])
            })
            
            processed_eps = []
            for ep in ep_list[:args.num_eps_per_tp]:
                processed_eps.append({
                    "question": ep["question"],
                    "solution": ep["answer"],
                    "answer": last_boxed_only_string(ep["final_answer"])
                })
            all_eps_map[tp_unique_id] = processed_eps
    # --- END OF CORRECTED LOGIC ---

    print(f"SUCCESS: Found {len(all_tps)} valid Teaching Problems with at least {args.num_eps_per_tp} Exam Problems.")
    # (The rest of the script for train/test split and saving is the same and should now work correctly)
    
    print(f"Creating train/test split ({args.train_split_ratio*100}% train)...")
    random.seed(42)
    random.shuffle(all_tps)
    
    tps_to_process = all_tps[:min(len(all_tps), args.num_tps_to_use)]
    split_index = int(len(tps_to_process) * args.train_split_ratio)
    train_tps = tps_to_process[:split_index]
    test_tps = tps_to_process[split_index:]
    
    print(f"Training set size: {len(train_tps)} problems.")
    print(f"Test set size: {len(test_tps)} problems.")

    print("Saving standardized datasets...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    test_set_path = os.path.join(args.output_dir, "de_test")
    Dataset.from_list(test_tps).save_to_disk(test_set_path)
    print(f"Saved DE test set to {test_set_path}")
    
    snapshots_path = os.path.join(args.output_dir, "de_snapshots.json")
    with open(snapshots_path, 'w') as f:
        json.dump(all_eps_map, f, indent=2)
    print(f"Saved DE snapshots map to {snapshots_path}")

    splits_output_dir = os.path.join(args.output_dir, "de_splits")
    os.makedirs(splits_output_dir, exist_ok=True)
    split_dataset(
        dataset=train_tps,
        output_dir=splits_output_dir,
        dataname="de_train",
        num_problems=args.num_problems_per_split,
        num_rationales=args.num_rationales
    )
    
    print("\n--- Data preparation for Differential Equations complete! ---")