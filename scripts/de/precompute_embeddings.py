# In scripts/de/precompute_embeddings.py

import argparse
import os
import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Pre-compute embeddings for the DE exam bank.")
    parser.add_argument("--exam_bank_path", type=str, required=True, help="Path to the 'de_exam_bank' dataset.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the embeddings file.")
    parser.add_argument("--model_name", type=str, default="all-MiniLM-L6-v2", help="Sentence transformer model to use.")
    args = parser.parse_args()

    print(f"Loading sentence transformer model: {args.model_name}")
    model = SentenceTransformer(args.model_name, device='cuda')

    print(f"Loading exam bank from: {args.exam_bank_path}")
    exam_bank = load_from_disk(args.exam_bank_path)

    print("Encoding all questions... (This may take a moment)")
    # Extract just the question texts
    questions = [item['question'] for item in exam_bank]
    
    # Encode in batches for efficiency
    embeddings = model.encode(questions, convert_to_tensor=True, show_progress_bar=True, batch_size=32)

    # Move to CPU for saving
    embeddings = embeddings.cpu()

    print(f"Saving {len(embeddings)} embeddings to {args.output_path}")
    torch.save(embeddings, args.output_path)
    print("Embeddings pre-computation complete!")

if __name__ == "__main__":
    main()