# In scripts/math/standalone_m2_eval.py
import argparse
import torch
import sys
import os
from datasets import load_from_disk
from transformers import pipeline
from tqdm import tqdm

# Add project root to path to allow `lbt` import
sys.path.append(os.getcwd())
from lbt.datasets_adapter.math_dataset import MathExamScorer

def evaluate_model(model_path, test_dataset, scorer):
    """
    Loads a model and evaluates it on the provided dataset.
    
    Args:
        model_path (str): Path to the Hugging Face model (local or on Hub).
        test_dataset (Dataset): The dataset to evaluate on.
        scorer (MathScorer): The scorer object to check correctness.
        
    Returns:
        float: The final accuracy score.
    """
    print(f"\n--- Loading model from: {model_path} ---")
    
    # Load the model using the transformers pipeline for simplicity
    pipe = pipeline(
        "text-generation",
        model=model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    
    # --- THIS IS THE CRUCIAL FIX ---
    # We provide the full, detailed instructions that tell the model
    # HOW to format its final answer so the scorer can find it.
    instruction_text = (
        "Your task is to answer the last question below. "
        "Give step by step reasoning before you answer. "
        "When you're ready to answer, please wrap your answer and conclude using the format\n"
        "'''\n[[Final Answer]]:\n$ANSWER$\n'''\n\n\n\n"
    )
    exam_template = (
        "[[Question]]:\n{question}\n\n"
        "[[Solution]]:\nLet's think step by step.\n\n"
    )
    prompt_template = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction_text}{exam_template}"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    # --- END OF FIX ---

    correct_count = 0
    total_count = len(test_dataset)

    # Loop through the dataset with a progress bar
    for item in tqdm(test_dataset, desc=f"Evaluating {os.path.basename(model_path)}"):
        question = item["question"]
        ground_truth_answer = item["answer"]
        
        # Format the full prompt for the model
        full_prompt = prompt_template.format(question=question)
        
        # Generate the model's response
        response = pipe(
            full_prompt,
            max_new_tokens=2048,
            do_sample=False,
            pad_token_id=pipe.tokenizer.eos_token_id,
            eos_token_id=pipe.tokenizer.eos_token_id
        )
        
        # Extract only the newly generated text
        generated_text = response[0]['generated_text']
        predicted_rationale = generated_text[len(full_prompt):]

        # Use the official scorer to check for correctness.
        # It expects two dictionaries passed as positional arguments.
        ground_truth_dict = {"answer": ground_truth_answer}
        prediction_dict = {"rationale": predicted_rationale}

        is_correct = scorer.score_exam_result(ground_truth_dict, prediction_dict)
        
        if is_correct == 1.0:
            correct_count += 1
            
    accuracy = (correct_count / total_count) * 100 if total_count > 0 else 0
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Standalone M2 Model Evaluation.")
    parser.add_argument("--base_model_path", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="Path to the original base model.")
    parser.add_argument("--finetuned_model_path", type=str, default="./llama3-math-dpo-merged", help="Path to the fine-tuned model.")
    parser.add_argument("--test_dataset_path", type=str, default="./examples/datasets/math/math200", help="Path to the 181-problem MATH test set.")
    
    args = parser.parse_args()
    
    print("--- M2 Final Evaluation ---")
    
    # Load the dataset and scorer once
    test_dataset = load_from_disk(args.test_dataset_path)
    math_scorer = MathExamScorer(recall_mode=False)
    
    # Evaluate the base model
    base_accuracy = evaluate_model(args.base_model_path, test_dataset, math_scorer)
    
    # Evaluate the fine-tuned model
    finetuned_accuracy = evaluate_model(args.finetuned_model_path, test_dataset, math_scorer)
    
    # --- Print the final report ---
    print("\n--- Final Accuracy Report ---")
    print(f"Original Base Model ({os.path.basename(args.base_model_path)}): {base_accuracy:.2f}%")
    print(f"DPO Fine-Tuned Model ({os.path.basename(args.finetuned_model_path)}): {finetuned_accuracy:.2f}%")
    
    improvement = finetuned_accuracy - base_accuracy
    print(f"\nImprovement: {improvement:+.2f} points")
    print("----------------------------")

if __name__ == "__main__":
    main()