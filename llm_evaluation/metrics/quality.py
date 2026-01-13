"""
Response quality metric for general output assessment.
"""

import re
import nltk

from ..models import MetricResult

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class ResponseQualityMetric:
    """
    Evaluates general response quality: length, structure, coherence.
    """

    def __init__(self):
        self.name = "response_quality"

    def evaluate(self, generated: str, query: str) -> MetricResult:
        """Evaluate response quality metrics."""
        # Length analysis
        word_count = len(generated.split())
        sentence_count = len(nltk.sent_tokenize(generated))

        # Structure analysis
        has_paragraphs = "\n\n" in generated or generated.count("\n") > 2
        has_lists = bool(re.search(r'[-•*]\s|\d+\.\s', generated))

        # Length scoring
        if word_count < 20:
            length_score = 0.3
        elif word_count < 50:
            length_score = 0.6
        elif word_count < 300:
            length_score = 1.0
        elif word_count < 500:
            length_score = 0.8
        else:
            length_score = 0.6

        # Question answering check
        query_lower = query.lower()
        generated_lower = generated.lower()

        addresses_question = True
        if "what is" in query_lower or "what are" in query_lower:
            addresses_question = not generated_lower.startswith("i ")
        if "how" in query_lower:
            addresses_question = "to" in generated_lower or "by" in generated_lower

        # Calculate overall quality
        quality_score = (
            length_score * 0.4 +
            (0.2 if has_paragraphs or has_lists else 0.1) +
            (0.4 if addresses_question else 0.2)
        )

        return MetricResult(
            name=self.name,
            score=quality_score,
            details={
                "word_count": word_count,
                "sentence_count": sentence_count,
                "has_structure": has_paragraphs or has_lists,
                "addresses_question": addresses_question,
                "length_score": length_score
            }
        )
