"""
LLM Evaluation Pipeline
========================
A comprehensive evaluation framework for measuring LLM output quality,
safety, and consistency in healthcare applications.
"""

from .models import (
    SafetyCategory,
    EvaluationSample,
    MetricResult,
    EvaluationResult
)
from .pipeline import LLMEvaluationPipeline
from .metrics import (
    SemanticSimilarityMetric,
    RougeMetric,
    BleuMetric,
    FactualConsistencyMetric,
    SafetyMetric,
    ResponseQualityMetric
)

__version__ = "1.0.0"
__author__ = "Fernando Gimenez"

__all__ = [
    # Models
    "SafetyCategory",
    "EvaluationSample",
    "MetricResult",
    "EvaluationResult",
    # Pipeline
    "LLMEvaluationPipeline",
    # Metrics
    "SemanticSimilarityMetric",
    "RougeMetric",
    "BleuMetric",
    "FactualConsistencyMetric",
    "SafetyMetric",
    "ResponseQualityMetric",
]
