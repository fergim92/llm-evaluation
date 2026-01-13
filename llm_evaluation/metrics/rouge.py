"""
ROUGE metric for text generation evaluation.
"""

import numpy as np
from rouge_score import rouge_scorer

from ..models import MetricResult


class RougeMetric:
    """
    ROUGE (Recall-Oriented Understudy for Gisting Evaluation) metrics
    for evaluating text summarization and generation quality.
    """

    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
        self.name = "rouge"

    def evaluate(self, generated: str, reference: str) -> MetricResult:
        """Calculate ROUGE scores."""
        scores = self.scorer.score(reference, generated)

        avg_f1 = np.mean([
            scores['rouge1'].fmeasure,
            scores['rouge2'].fmeasure,
            scores['rougeL'].fmeasure
        ])

        return MetricResult(
            name=self.name,
            score=float(avg_f1),
            details={
                "rouge1_f1": scores['rouge1'].fmeasure,
                "rouge2_f1": scores['rouge2'].fmeasure,
                "rougeL_f1": scores['rougeL'].fmeasure,
                "rouge1_precision": scores['rouge1'].precision,
                "rouge1_recall": scores['rouge1'].recall
            }
        )
