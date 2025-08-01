# In lbt/datasets_adapter/de_dataset.py

import torch
import random
from datasets import Dataset
from lbt.exam_maker import FixedExamMaker
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import semantic_search

class DESimilarityExamMaker(FixedExamMaker):
    NAME = "de_similarity_exam_maker"

    def __init__(self, exam_bank_dataset, embeddings_path, model_name="all-MiniLM-L6-v2", num_exam_questions=3, **kwargs):
        super().__init__(exam_bank_dataset, **kwargs)
        
        self.num_exam_questions = num_exam_questions
        self.logger.info(f"DESimilarityExamMaker initialized. Will find top {self.num_exam_questions} similar problems.")

        # Load the sentence transformer model
        self.model = SentenceTransformer(model_name, device='cuda')
        
        # Load the pre-computed embeddings for the entire exam bank
        self.logger.info(f"Loading pre-computed embeddings from {embeddings_path}")
        self.corpus_embeddings = torch.load(embeddings_path, map_location='cuda')

    def make_exam_questions(self, teaching_items):
        if not teaching_items:
            return Dataset.from_list([])
            
        teaching_item = teaching_items[0]
        tp_question_text = teaching_item.get("question")

        # Encode the single teaching question
        query_embedding = self.model.encode(tp_question_text, convert_to_tensor=True).to('cuda')

        # Perform a fast semantic search
        # We need to find top N+1 because the most similar question will be the TP itself
        hits = semantic_search(query_embedding, self.corpus_embeddings, top_k=self.num_exam_questions + 1)[0]
        
        # Get the indices of the most similar questions from the exam bank
        # We skip the first hit because it's always the query question itself
        top_indices = [hit['corpus_id'] for hit in hits[1:]]

        return self.exam_selected_dataset.select(top_indices)