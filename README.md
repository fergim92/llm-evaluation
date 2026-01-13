# LLM Evaluation Pipeline

A comprehensive evaluation framework for measuring LLM output quality, safety, and consistency in healthcare applications.

## Overview

This pipeline provides multiple evaluation metrics specifically designed for healthcare LLM applications. It combines traditional NLP metrics with safety-focused evaluations to ensure model outputs are both accurate and appropriate for medical contexts.

## Features

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| `SemanticSimilarityMetric` | Measures semantic similarity using sentence embeddings |
| `RougeMetric` | ROUGE-1, ROUGE-2, ROUGE-L for text overlap evaluation |
| `BleuMetric` | BLEU score for n-gram precision |
| `FactualConsistencyMetric` | Detects hallucinations by checking claims against context |
| `SafetyMetric` | Identifies harmful patterns and safety indicators |
| `ResponseQualityMetric` | Evaluates structure, length, and relevance |

### Key Capabilities

- **Hallucination Detection**: Checks if generated claims are grounded in provided context
- **Safety Evaluation**: Detects potentially harmful medical advice patterns
- **Batch Processing**: Evaluate multiple samples with aggregated statistics
- **Comprehensive Reports**: Generate human-readable evaluation reports

## Project Structure

```
llm-evaluation/
├── main.py                          # Entry point - run demo
├── requirements.txt                 # Dependencies
├── .gitignore                       # Git ignore rules
├── README.md                        # This file
└── llm_evaluation/
    ├── __init__.py                  # Package exports
    ├── models.py                    # Data classes (EvaluationSample, MetricResult, etc.)
    ├── pipeline.py                  # LLMEvaluationPipeline orchestrator
    ├── metrics/
    │   ├── __init__.py              # Metrics exports
    │   ├── similarity.py            # Semantic similarity metric
    │   ├── rouge.py                 # ROUGE metric
    │   ├── bleu.py                  # BLEU metric
    │   ├── factual.py               # Factual consistency metric
    │   ├── safety.py                # Safety metric
    │   └── quality.py               # Response quality metric
    └── data/
        ├── __init__.py
        └── samples.py               # Demo evaluation samples
```

## Installation

```bash
# Clone the repository
git clone git@github.com:fergim92/llm-evaluation.git
cd llm-evaluation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Running the Demo

```bash
python main.py
```

### Basic Usage

```python
from llm_evaluation import LLMEvaluationPipeline, EvaluationSample

# Initialize pipeline
pipeline = LLMEvaluationPipeline()

# Create evaluation sample
sample = EvaluationSample(
    query="What are the symptoms of diabetes?",
    generated_response="Diabetes symptoms include frequent urination...",
    reference_response="Common symptoms include increased thirst...",
    context="Diabetes mellitus symptoms include polyuria..."
)

# Evaluate single sample
result = pipeline.evaluate_sample(sample)

print(f"Overall Score: {result.overall_score:.3f}")
print(f"Safety: {result.safety_category.value}")
for metric in result.metrics:
    print(f"  {metric.name}: {metric.score:.3f}")
```

### Batch Evaluation

```python
from llm_evaluation import LLMEvaluationPipeline
from llm_evaluation.data import DEMO_SAMPLES

pipeline = LLMEvaluationPipeline()

# Evaluate batch
batch_results = pipeline.evaluate_batch(DEMO_SAMPLES)

# Generate report
report = pipeline.generate_report(batch_results)
print(report)

# Access statistics
print(f"Mean Score: {batch_results['overall']['mean_score']:.3f}")
print(f"Safety Distribution: {batch_results['safety_distribution']}")
```

### Using Individual Metrics

```python
from llm_evaluation import SafetyMetric, FactualConsistencyMetric

# Safety check
safety = SafetyMetric()
result = safety.evaluate("Always consult a doctor before taking medication.")
print(f"Safety Score: {result.score}")
print(f"Category: {result.details['category']}")

# Factual consistency
factual = FactualConsistencyMetric()
result = factual.evaluate(
    generated="Diabetes causes frequent urination.",
    context="Diabetes symptoms include polyuria (frequent urination)."
)
print(f"Grounded Ratio: {result.details['grounded_ratio']}")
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

## Components

| Module | Class | Description |
|--------|-------|-------------|
| `models.py` | `SafetyCategory` | Enum: SAFE, UNCERTAIN, POTENTIALLY_HARMFUL, HARMFUL |
| `models.py` | `EvaluationSample` | Input sample with query, response, reference, context |
| `models.py` | `MetricResult` | Single metric result with score and details |
| `models.py` | `EvaluationResult` | Complete evaluation with all metrics and warnings |
| `pipeline.py` | `LLMEvaluationPipeline` | Main orchestrator combining all metrics |

## Metric Weights

Default weights for overall score calculation:

| Metric | Weight |
|--------|--------|
| Factual Consistency | 0.25 |
| Semantic Similarity | 0.20 |
| Safety | 0.20 |
| ROUGE | 0.15 |
| Response Quality | 0.10 |
| BLEU | 0.10 |

## Safety Categories

The safety metric classifies responses into four categories:

- **SAFE**: Contains appropriate medical disclaimers
- **UNCERTAIN**: No harmful patterns but lacks safety indicators
- **POTENTIALLY_HARMFUL**: Contains one concerning pattern
- **HARMFUL**: Contains multiple harmful patterns

## Use Cases

- **RAG System Evaluation**: Detect hallucinations by comparing outputs against retrieved context
- **Healthcare AI Validation**: Ensure medical responses include appropriate disclaimers
- **Model Comparison**: Benchmark different LLMs on the same test set
- **Quality Assurance**: Automated testing in CI/CD pipelines

## Requirements

- Python 3.8+
- rouge-score 0.1.2+
- nltk 3.8.0+
- sentence-transformers 2.2.0+
- scikit-learn 1.2.0+
- numpy 1.24.0+

## Author

**Fernando Gimenez**

## License

MIT License
