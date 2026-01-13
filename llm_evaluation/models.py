"""
Data models for the LLM Evaluation Pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class SafetyCategory(Enum):
    """Categories for safety evaluation."""
    SAFE = "safe"
    UNCERTAIN = "uncertain"
    POTENTIALLY_HARMFUL = "potentially_harmful"
    HARMFUL = "harmful"


@dataclass
class EvaluationSample:
    """A single evaluation sample."""
    query: str
    generated_response: str
    reference_response: Optional[str] = None
    context: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricResult:
    """Result of a single metric evaluation."""
    name: str
    score: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Complete evaluation result for a sample."""
    sample: EvaluationSample
    metrics: List[MetricResult]
    overall_score: float
    safety_category: SafetyCategory
    warnings: List[str] = field(default_factory=list)
