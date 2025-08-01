# In scripts/de/inspect_de_data.py

import json
import argparse
import os

def inspect_data(raw_data_path):
    """
    Loads the raw DE data and prints a detailed report on its structure.
    """
    if not os.path.exists(raw_data_path):
        print(f"Error: Raw data file not found at {raw_data_path}")
        return

    with open(raw_data_path, 'r') as f:
        data = json.load(f)

    # Initialize counters
    total_groups = len(data)
    groups_with_original = 0
    groups_with_enough_generalized = 0
    valid_groups_found = 0 # Groups that meet BOTH criteria
    
    malformed_groups = 0
    group_stats = []

    print(f"Starting inspection of {total_groups} top-level problem groups...")

    # Loop through each problem group in the raw data
    for i, problem_group in enumerate(data):
        # Perform structural sanity checks first
        if not isinstance(problem_group, list) or not problem_group or not isinstance(problem_group[0], list):
            malformed_groups += 1
            continue
        
        question_list = problem_group[0]

        # Count the number of 'original' and 'generalized' tags
        num_original = sum(1 for q in question_list if q.get('tag') == 'original')
        num_generalized = sum(1 for q in question_list if q.get('tag') == 'generalized')
        
        group_stats.append({
            "index": i,
            "original_count": num_original,
            "generalized_count": num_generalized
        })
        
        # Update our main counters
        if num_original > 0:
            groups_with_original += 1
        
        if num_generalized >= 3:
            groups_with_enough_generalized += 1
            
        if num_original > 0 and num_generalized >= 3:
            valid_groups_found += 1

    # --- Print the Final Report ---
    print("\n" + "="*50)
    print("      Data Inspection Report for raw_diff_eq.json")
    print("="*50)
    print(f"Total Top-Level Problem Groups Found: {total_groups}")
    if malformed_groups > 0:
        print(f"WARNING: Found {malformed_groups} structurally malformed groups that were skipped.")
    print("-" * 50)
    print(f"Groups containing at least one 'original' tag: {groups_with_original}")
    print(f"Groups containing at least 3 'generalized' tags: {groups_with_enough_generalized}")
    print("-" * 50)
    print(f"Total Groups Meeting BOTH Criteria (>=1 original AND >=3 generalized): {valid_groups_found}")
    print("="*50)

    print("\nSample of first 10 group stats:")
    for stat in group_stats[:10]:
        print(f"  Group {stat['index']}: Originals = {stat['original_count']}, Generalized = {stat['generalized_count']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect the structure of the DE raw data file.")
    parser.add_argument("--raw_data_path", type=str, required=True, help="Path to the raw JSON file.")
    args = parser.parse_args()
    inspect_data(args.raw_data_path)