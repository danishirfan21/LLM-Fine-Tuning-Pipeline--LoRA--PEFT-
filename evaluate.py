"""
Evaluation script for fine-tuned models.
Computes metrics on test set and generates sample outputs.
"""

import argparse
import json
import logging
from pathlib import Path

import torch
from datasets import load_dataset

from src.evaluation.metrics import compute_generation_metrics, evaluate_model
from src.inference.generator import create_inference_pipeline
from src.utils.config import load_config
from src.utils.logging import setup_logging

# Setup logging
setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned LLM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to fine-tuned model or adapters",
    )

    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Base model name (required if using PEFT adapters)",
    )

    parser.add_argument(
        "--test_file",
        type=str,
        required=True,
        help="Test data file (JSONL format)",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for results",
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of sample generations to show",
    )

    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate (None = all)",
    )

    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("Evaluation Configuration:")
    logger.info(f"  Model path: {args.model_path}")
    logger.info(f"  Base model: {args.base_model}")
    logger.info(f"  Test file: {args.test_file}")
    logger.info(f"  Output directory: {output_dir}")
    logger.info("=" * 80)

    # Load test dataset
    logger.info("Loading test dataset...")
    test_dataset = load_dataset("json", data_files=args.test_file, split="train")

    if args.max_eval_samples:
        test_dataset = test_dataset.select(range(min(args.max_eval_samples, len(test_dataset))))

    logger.info(f"Test dataset size: {len(test_dataset)}")

    # Create inference pipeline
    logger.info("Loading model...")
    generator = create_inference_pipeline(
        model_path=args.model_path,
        base_model_name=args.base_model,
    )

    # Generate predictions on sample
    logger.info(f"Generating {args.num_samples} sample predictions...")
    samples = test_dataset.select(range(min(args.num_samples, len(test_dataset))))

    sample_results = []
    for i, example in enumerate(samples):
        # Extract instruction and expected output
        text = example["text"]

        # Simple parsing (assumes specific format)
        # Adjust based on your data format
        if "### Instruction:" in text:
            parts = text.split("### Response:")
            prompt = parts[0] + "### Response:\n"
            reference = parts[1].strip() if len(parts) > 1 else ""
        else:
            prompt = text[:100] + "..."
            reference = text

        # Generate
        logger.info(f"Generating sample {i+1}/{args.num_samples}...")
        generated = generator.generate(
            prompt=prompt,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.95,
        )

        sample_results.append({
            "prompt": prompt,
            "generated": generated,
            "reference": reference,
        })

    # Save sample results
    samples_file = output_dir / "sample_generations.json"
    with open(samples_file, "w", encoding="utf-8") as f:
        json.dump(sample_results, f, indent=2, ensure_ascii=False)

    logger.info(f"Sample generations saved to {samples_file}")

    # Print sample results
    logger.info("\n" + "=" * 80)
    logger.info("Sample Generations:")
    logger.info("=" * 80)

    for i, result in enumerate(sample_results):
        logger.info(f"\nSample {i+1}:")
        logger.info(f"Prompt: {result['prompt'][:200]}...")
        logger.info(f"\nGenerated: {result['generated']}")
        logger.info(f"\nReference: {result['reference'][:200]}...")
        logger.info("-" * 80)

    # Compute generation metrics if available
    logger.info("\nComputing generation metrics...")
    predictions = [r["generated"] for r in sample_results]
    references = [r["reference"] for r in sample_results]

    try:
        gen_metrics = compute_generation_metrics(predictions, references)
        logger.info("\nGeneration Metrics:")
        for metric, value in gen_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")

        # Save metrics
        metrics_file = output_dir / "metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(gen_metrics, f, indent=2)

        logger.info(f"\nMetrics saved to {metrics_file}")

    except Exception as e:
        logger.warning(f"Could not compute generation metrics: {e}")

    logger.info("\n" + "=" * 80)
    logger.info("Evaluation completed successfully!")
    logger.info(f"Results saved to {output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
