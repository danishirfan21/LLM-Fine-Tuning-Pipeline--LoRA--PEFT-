"""
Script to download and cache models for offline use.
"""

import argparse
import logging
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Download and cache HuggingFace models")

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Model name from HuggingFace Hub",
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./cache",
        help="Directory to cache the model",
    )

    return parser.parse_args()


def main():
    """Download model and tokenizer."""
    args = parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading model: {args.model_name}")
    logger.info(f"Cache directory: {cache_dir}")

    try:
        # Download tokenizer
        logger.info("Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            cache_dir=cache_dir,
            trust_remote_code=True,
        )
        logger.info(f"Tokenizer downloaded. Vocab size: {len(tokenizer)}")

        # Download model (without loading to GPU)
        logger.info("Downloading model weights...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            cache_dir=cache_dir,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

        # Get model size
        param_count = sum(p.numel() for p in model.parameters())
        logger.info(f"Model downloaded. Parameters: {param_count / 1e9:.2f}B")

        logger.info("Download completed successfully!")

    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        raise


if __name__ == "__main__":
    main()
