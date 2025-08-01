# Purpose: Read the output's from the student examination and create a single dataset dpo_math_data.jsonl for dpo 
import argparse
import json
import os
import sys
from glob import glob

from datasets import load_from_disk
from tqdm import tqdm

# Add the project root to the Python path
sys.path.append(os.getcwd())
# We will need the Math Scorer to check correctness accurately
from lbt.datasets_adapter.math_dataset import MathExamScorer # TODO: Implement a Scorer

def main():
    parser = argparse.ArgumentParser(description="Create a DPO preference dataset from LbT results.")
    
    # --- Input Paths ---
    parser.add_argument("--teacher_exp_dir", type=str, required=True, help="Path to the teacher's experiment output directory (e.g., ./outputs/M2_Llama3-8b_teacher)")
    parser.add_argument("--student_exp_dir", type=str, required=True, help="Path to the student's experiment output directory (e.g., ./outputs/M2_Llama3-8b_student)")
    parser.add_argument("--original_data_dir", type=str, default="./examples/datasets/math/math_splits", help="Path to the directory with the original split data")
    
    # --- Configuration ---
    parser.add_argument("--dataname_prefix", type=str, default="m2_train", help="The prefix for the split files (e.g., m2_train)")
    parser.add_argument("--num_rationales", type=int, default=32, help="Number of rationales generated per problem")
    parser.add_argument("--teacher_name", type=str, default="llama-3-8b", help="Name key for the teacher model")
    parser.add_argument("--student_name", type=str, default="llama-3-8b", help="Name key for the student model")
    parser.add_argument("--score_threshold", type=float, default=0.3, help="Minimum score difference to create a preference pair")
    parser.add_argument("--max_pairs_per_problem", type=int, default=8, help="Maximum number of preference pairs to keep per problem")

    # --- Output Path ---
    parser.add_argument("--output_file", type=str, default="./dpo_math_data.jsonl", help="Path to save the final JSONL preference dataset")

    args = parser.parse_args()
    
    # We will add the main logic here in the next step
    print("Arguments parsed successfully. Starting dataset creation...")
    create_preference_dataset(args)
    print(f"Dataset creation complete. File saved to {args.output_file}")


def create_preference_dataset(args):
    # Initialize the scorer to check TA correctness
    math_scorer = MathExamScorer(recall_mode=False)
    
    # Find all the split directories for the teacher's rationales
    teacher_split_dirs = sorted(glob(os.path.join(args.teacher_exp_dir, "rationales", f"{args.dataname_prefix}_r{args.num_rationales}s*")))
    
    # Open the output file for writing
    with open(args.output_file, 'w') as f_out:
        # Loop through each split file
        for split_dir in tqdm(teacher_split_dirs, desc="Processing Splits"):
            split_name = os.path.basename(split_dir)

            # Load the three required datasets for this split
            original_data = load_from_disk(os.path.join(args.original_data_dir, split_name))
            teacher_data = load_from_disk(split_dir)
            student_data = load_from_disk(os.path.join(args.student_exp_dir, f"{os.path.basename(args.teacher_exp_dir)}_exams", split_name))

            # Determine the number of unique problems in this split
            # In scripts/math/create_dpo_prefs.py
            num_problems_in_split = len(original_data) // args.num_rationales 

            # Process problem by problem
            for i in range(num_problems_in_split):
                problem_info = original_data[i]
                prompt_text = problem_info["question"]
                gt_answer = problem_info["answer"]
                
                scored_rationales = []
                # The rationales for this problem are spread across the dataset
                start_idx = i * args.num_rationales
                end_idx = start_idx + args.num_rationales

                for j in range(start_idx, end_idx):
                    # a. Load Data
                    # The teacher's TR and TA
                    # In scripts/math/create_dpo_prefs.py, inside the for j loop

                    # Calculate the local index for this rationale within its split file
                    local_idx = j - start_idx

                    # a. Load Data
                    # The teacher's TR and TA
                    tr = teacher_data[0]['exam_details'][args.teacher_name]['rationales'][local_idx][0] 
                    ta = teacher_data[0]['exam_details'][args.teacher_name]['answers'][local_idx][0] 

                    # The student's LbT score. The student data is structured differently and uses the global index `j` correctly.
                    lbt_score = student_data[j]["scores"][args.student_name]
                    
                    # b. Calculate Correctness Score
                    # We use the official scorer to handle tricky math answer formats
                    # In scripts/math/create_dpo_prefs.py, inside the for loop over j
                    gt_item = {"answer": gt_answer}
                    # The scorer expects the predicted rationale, from which it extracts the answer
                    result_item = {"rationale": ta} 

                    is_correct = math_scorer.score_exam_result(gt_item, result_item)
                    correctness_score = float(is_correct) # The method already returns a float (0.0 or 1.0)

                    # c. Calculate Final Score
                    final_score = (0.5 * correctness_score) + (0.5 * lbt_score)
                    
                    scored_rationales.append({
                        "tr": tr,
                        "ta": ta,
                        "score": final_score
                    })

                # d. Generate & Filter Preferences
                preference_pairs = []
                for idx1 in range(len(scored_rationales)):
                    for idx2 in range(len(scored_rationales)):
                        if idx1 == idx2:
                            continue
                        
                        score1 = scored_rationales[idx1]["score"]
                        score2 = scored_rationales[idx2]["score"]

                        if score1 - score2 > args.score_threshold:
                            preference_pairs.append({
                                "chosen": scored_rationales[idx1]["tr"],
                                "rejected": scored_rationales[idx2]["tr"],
                                "score_diff": score1 - score2
                            })
                
                # e. Select Top 8
                # Sort by the score difference to get the most confident pairs
                preference_pairs.sort(key=lambda x: x["score_diff"], reverse=True)
                top_pairs = preference_pairs[:args.max_pairs_per_problem]

                # f. Save to File
                for pair in top_pairs:
                    output_record = {
                        "prompt": prompt_text,
                        "chosen": pair["chosen"],
                        "rejected": pair["rejected"]
                    }
                    f_out.write(json.dumps(output_record) + '\n')

if __name__ == "__main__":
    main()