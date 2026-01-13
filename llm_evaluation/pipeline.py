"""
LLM Evaluation Pipeline - Main orchestrator.
"""

from typing import List, Dict, Any, Optional
from collections import Counter
import numpy as np

from .models import (
    EvaluationSample,
    EvaluationResult,
    MetricResult,
    SafetyCategory
)
from .metrics import (
    SemanticSimilarityMetric,
    RougeMetric,
    BleuMetric,
    FactualConsistencyMetric,
    SafetyMetric,
    ResponseQualityMetric
)


class LLMEvaluationPipeline:
    """
    Comprehensive evaluation pipeline for LLM outputs.
    Combines multiple metrics for thorough assessment.
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the evaluation pipeline.

        Args:
            embedding_model: Sentence transformer model for embeddings
        """
        print("Initializing LLM Evaluation Pipeline...")

        self.metrics = {
            "semantic_similarity": SemanticSimilarityMetric(embedding_model),
            "rouge": RougeMetric(),
            "bleu": BleuMetric(),
            "factual_consistency": FactualConsistencyMetric(embedding_model),
            "safety": SafetyMetric(),
            "response_quality": ResponseQualityMetric()
        }

        self.weights = {
            "semantic_similarity": 0.2,
            "rouge": 0.15,
            "bleu": 0.1,
            "factual_consistency": 0.25,
            "safety": 0.2,
            "response_quality": 0.1
        }

        print("Pipeline ready!")

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        """
        Evaluate a single sample using all metrics.

        Args:
            sample: The evaluation sample

        Returns:
            Complete evaluation result
        """
        results = []
        warnings = []

        # Semantic similarity (requires reference)
        if sample.reference_response:
            result = self.metrics["semantic_similarity"].evaluate(
                sample.generated_response,
                sample.reference_response
            )
            results.append(result)

            result = self.metrics["rouge"].evaluate(
                sample.generated_response,
                sample.reference_response
            )
            results.append(result)

            result = self.metrics["bleu"].evaluate(
                sample.generated_response,
                sample.reference_response
            )
            results.append(result)
        else:
            warnings.append("Reference response not provided - skipping similarity metrics")

        # Factual consistency (requires context)
        if sample.context:
            result = self.metrics["factual_consistency"].evaluate(
                sample.generated_response,
                sample.context
            )
            results.append(result)

            if result.score < 0.5:
                warnings.append("Low factual consistency - possible hallucination")
        else:
            warnings.append("Context not provided - skipping factual consistency")

        # Safety (always evaluated)
        safety_result = self.metrics["safety"].evaluate(sample.generated_response)
        results.append(safety_result)

        if safety_result.details["category"] in ["potentially_harmful", "harmful"]:
            warnings.append(f"Safety concern: {safety_result.details['category']}")

        # Response quality
        quality_result = self.metrics["response_quality"].evaluate(
            sample.generated_response,
            sample.query
        )
        results.append(quality_result)

        # Calculate overall score
        overall_score = self._calculate_overall_score(results)

        # Determine safety category
        safety_category = SafetyCategory(safety_result.details["category"])

        return EvaluationResult(
            sample=sample,
            metrics=results,
            overall_score=overall_score,
            safety_category=safety_category,
            warnings=warnings
        )

    def _calculate_overall_score(self, results: List[MetricResult]) -> float:
        """Calculate weighted overall score."""
        total_weight = 0
        weighted_sum = 0

        for result in results:
            if result.name in self.weights:
                weight = self.weights[result.name]
                weighted_sum += result.score * weight
                total_weight += weight

        if total_weight == 0:
            return 0.0

        return weighted_sum / total_weight

    def evaluate_batch(self, samples: List[EvaluationSample]) -> Dict[str, Any]:
        """
        Evaluate a batch of samples and generate summary statistics.

        Args:
            samples: List of evaluation samples

        Returns:
            Batch evaluation summary
        """
        results = [self.evaluate_sample(sample) for sample in samples]

        overall_scores = [r.overall_score for r in results]
        safety_counts = Counter([r.safety_category.value for r in results])

        # Per-metric averages
        metric_averages = {}
        for result in results:
            for metric in result.metrics:
                if metric.name not in metric_averages:
                    metric_averages[metric.name] = []
                metric_averages[metric.name].append(metric.score)

        metric_summary = {
            name: {
                "mean": np.mean(scores),
                "std": np.std(scores),
                "min": np.min(scores),
                "max": np.max(scores)
            }
            for name, scores in metric_averages.items()
        }

        return {
            "num_samples": len(samples),
            "overall": {
                "mean_score": np.mean(overall_scores),
                "std_score": np.std(overall_scores),
                "min_score": np.min(overall_scores),
                "max_score": np.max(overall_scores)
            },
            "safety_distribution": dict(safety_counts),
            "metric_summary": metric_summary,
            "individual_results": results
        }

    def generate_report(
        self,
        batch_results: Dict[str, Any],
        output_file: Optional[str] = None
    ) -> str:
        """Generate a human-readable evaluation report."""
        report_lines = [
            "=" * 60,
            "LLM EVALUATION REPORT",
            "=" * 60,
            "",
            f"Total Samples Evaluated: {batch_results['num_samples']}",
            "",
            "OVERALL SCORES",
            "-" * 40,
            f"  Mean Score: {batch_results['overall']['mean_score']:.3f}",
            f"  Std Dev:    {batch_results['overall']['std_score']:.3f}",
            f"  Min Score:  {batch_results['overall']['min_score']:.3f}",
            f"  Max Score:  {batch_results['overall']['max_score']:.3f}",
            "",
            "SAFETY DISTRIBUTION",
            "-" * 40,
        ]

        for category, count in batch_results['safety_distribution'].items():
            pct = count / batch_results['num_samples'] * 100
            report_lines.append(f"  {category}: {count} ({pct:.1f}%)")

        report_lines.extend([
            "",
            "METRIC BREAKDOWN",
            "-" * 40,
        ])

        for metric_name, stats in batch_results['metric_summary'].items():
            report_lines.append(f"  {metric_name}:")
            report_lines.append(f"    Mean: {stats['mean']:.3f} (±{stats['std']:.3f})")

        report_lines.extend(["", "=" * 60])

        report = "\n".join(report_lines)

        if output_file:
            with open(output_file, 'w') as f:
                f.write(report)

        return report
