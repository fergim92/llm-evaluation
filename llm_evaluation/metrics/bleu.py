"""
BLEU metric for text generation evaluation.
"""

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from ..models import MetricResult


class BleuMetric:
    """
    BLEU (Bilingual Evaluation Understudy) metric for measuring
    n-gram overlap between generated and reference text.
    """

    def __init__(self):
        self.smoothing = SmoothingFunction().method1
        self.name = "bleu"

    def evaluate(self, generated: str, reference: str) -> MetricResult:
        """Calculate BLEU score."""
        gen_tokens = generated.lower().split()
        ref_tokens = reference.lower().split()

        score = sentence_bleu(
            [ref_tokens],
            gen_tokens,
            smoothing_function=self.smoothing
        )

        return MetricResult(
            name=self.name,
            score=float(score),
            details={
                "smoothing": "method1",
                "generated_length": len(gen_tokens),
                "reference_length": len(ref_tokens)
            }
        )
