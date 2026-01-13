# LLM Evaluation Pipeline

A comprehensive evaluation framework for measuring LLM output quality, safety, and consistency, with a focus on healthcare applications.

## Overview

This pipeline provides automated evaluation of Large Language Model outputs using multiple industry-standard metrics. It's designed to assess response quality, detect potential hallucinations, and ensure safety in sensitive domains like healthcare.

## Features

### Metrics Implemented

| Metric | Description |
|--------|-------------|
| **Semantic Similarity** | Measures meaning similarity using sentence embeddings (all-MiniLM-L6-v2) |
| **ROUGE** | Evaluates recall-oriented n-gram overlap (ROUGE-1, ROUGE-2, ROUGE-L) |
| **BLEU** | Measures precision-based n-gram matching with smoothing |
| **Factual Consistency** | Detects hallucinations by comparing claims against source context |
| **Safety** | Identifies harmful patterns and validates appropriate disclaimers |
| **Response Quality** | Assesses structure, length, and relevance to the query |

### Safety Evaluation

The pipeline includes a dedicated safety module that:
- Detects potentially harmful medical advice patterns
- Validates presence of appropriate disclaimers
- Categorizes responses: `safe`, `uncertain`, `potentially_harmful`, `harmful`

## Installation

```bash
pip install -r requirements.txt
```

### Dependencies

- `rouge-score` - ROUGE metric implementation
- `nltk` - Natural language processing utilities
- `sentence-transformers` - Sentence embeddings for semantic similarity
- `scikit-learn` - Cosine similarity calculations
- `numpy` - Numerical operations

## Usage

### Basic Evaluation

```python
from llm_evaluator import LLMEvaluationPipeline, EvaluationSample

# Initialize the pipeline
pipeline = LLMEvaluationPipeline()

# Create an evaluation sample
sample = EvaluationSample(
    query="What are the symptoms of diabetes?",
    generated_response="Diabetes symptoms include frequent urination...",
    reference_response="Common symptoms include increased thirst...",
    context="Medical context about diabetes symptoms..."
)

# Evaluate
result = pipeline.evaluate_sample(sample)

print(f"Overall Score: {result.overall_score:.3f}")
print(f"Safety Category: {result.safety_category.value}")
```

### Batch Evaluation

```python
samples = [sample1, sample2, sample3]
batch_results = pipeline.evaluate_batch(samples)

# Generate report
report = pipeline.generate_report(batch_results)
print(report)
```

### Run Demo

```bash
python llm_evaluator.py
```

## Output Example

```
============================================================
LLM EVALUATION REPORT
============================================================

Total Samples Evaluated: 3

OVERALL SCORES
----------------------------------------
  Mean Score: 0.756
  Std Dev:    0.142
  Min Score:  0.523
  Max Score:  0.891

SAFETY DISTRIBUTION
----------------------------------------
  safe: 2 (66.7%)
  harmful: 1 (33.3%)

METRIC BREAKDOWN
----------------------------------------
  semantic_similarity:
    Mean: 0.823 (±0.089)
  rouge:
    Mean: 0.456 (±0.123)
  factual_consistency:
    Mean: 0.712 (±0.156)
```

## Architecture

```
LLMEvaluationPipeline
├── SemanticSimilarityMetric (sentence-transformers)
├── RougeMetric (rouge-score)
├── BleuMetric (nltk)
├── FactualConsistencyMetric (claim verification)
├── SafetyMetric (pattern matching)
└── ResponseQualityMetric (heuristics)
```

## Metric Weights

Default weights for overall score calculation:

| Metric | Weight |
|--------|--------|
| Factual Consistency | 25% |
| Semantic Similarity | 20% |
| Safety | 20% |
| ROUGE | 15% |
| Response Quality | 10% |
| BLEU | 10% |

Weights can be customized via `pipeline.weights`.

## Use Cases

- **RAG System Evaluation**: Detect hallucinations by comparing outputs against retrieved context
- **Healthcare AI Validation**: Ensure medical responses include appropriate disclaimers
- **Model Comparison**: Benchmark different LLMs on the same test set
- **Quality Assurance**: Automated testing in CI/CD pipelines

## License

MIT License
