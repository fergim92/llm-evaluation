"""
Factual consistency metric for hallucination detection.
"""

import numpy as np
import nltk
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from ..models import MetricResult

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class FactualConsistencyMetric:
    """
    Checks if the generated response is consistent with provided context.
    Useful for RAG systems to detect hallucinations.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.name = "factual_consistency"

    def evaluate(self, generated: str, context: str) -> MetricResult:
        """
        Evaluate factual consistency with context.
        Splits response into claims and checks each against context.
        """
        claims = nltk.sent_tokenize(generated)

        if not claims:
            return MetricResult(
                name=self.name,
                score=0.0,
                details={"error": "No claims to evaluate"}
            )

        context_sentences = nltk.sent_tokenize(context)

        if not context_sentences:
            return MetricResult(
                name=self.name,
                score=0.0,
                details={"error": "No context provided"}
            )

        claim_embeddings = self.model.encode(claims)
        context_embeddings = self.model.encode(context_sentences)

        claim_scores = []
        claim_details = []

        for i, claim_emb in enumerate(claim_embeddings):
            similarities = cosine_similarity([claim_emb], context_embeddings)[0]
            max_sim = float(np.max(similarities))
            best_match_idx = int(np.argmax(similarities))

            claim_scores.append(max_sim)
            claim_details.append({
                "claim": claims[i][:100],
                "similarity": max_sim,
                "grounded": max_sim > 0.5,
                "best_match": context_sentences[best_match_idx][:100]
            })

        avg_score = np.mean(claim_scores)
        grounded_ratio = sum(1 for s in claim_scores if s > 0.5) / len(claim_scores)

        return MetricResult(
            name=self.name,
            score=float(avg_score),
            details={
                "grounded_ratio": grounded_ratio,
                "num_claims": len(claims),
                "claim_details": claim_details[:5]
            }
        )
