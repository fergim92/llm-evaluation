#!/usr/bin/env python3
"""
LLM Evaluation Pipeline - Demo Entry Point
==========================================
Run this script to see the evaluation pipeline in action.

Usage:
    python main.py
"""

from llm_evaluation import LLMEvaluationPipeline
from llm_evaluation.data import DEMO_SAMPLES


def main():
    """Demo of the LLM Evaluation Pipeline."""
    print("=" * 60)
    print("LLM EVALUATION PIPELINE DEMO")
    print("=" * 60)

    # Initialize pipeline
    pipeline = LLMEvaluationPipeline()

    # Evaluate batch
    print("\nEvaluating samples...")
    batch_results = pipeline.evaluate_batch(DEMO_SAMPLES)

    # Generate report
    report = pipeline.generate_report(batch_results)
    print(report)

    # Show individual results
    print("\nINDIVIDUAL SAMPLE RESULTS")
    print("-" * 40)

    for i, result in enumerate(batch_results['individual_results'], 1):
        print(f"\nSample {i}: {result.sample.query[:50]}...")
        print(f"  Overall Score: {result.overall_score:.3f}")
        print(f"  Safety: {result.safety_category.value}")

        if result.warnings:
            print(f"  Warnings:")
            for warning in result.warnings:
                print(f"    - {warning}")


if __name__ == "__main__":
    main()
