"""
Semantic similarity metric using sentence embeddings.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from ..models import MetricResult


class SemanticSimilarityMetric:
    """
    Measures semantic similarity between generated and reference responses
    using sentence embeddings.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.name = "semantic_similarity"

    def evaluate(self, generated: str, reference: str) -> MetricResult:
        """Calculate semantic similarity score."""
        embeddings = self.model.encode([generated, reference])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

        return MetricResult(
            name=self.name,
            score=float(similarity),
            details={
                "method": "cosine_similarity",
                "embedding_model": "all-MiniLM-L6-v2"
            }
        )
