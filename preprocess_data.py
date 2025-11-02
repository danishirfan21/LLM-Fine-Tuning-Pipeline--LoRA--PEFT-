"""
Data preprocessing script.
Converts raw data into training-ready format.
"""

import argparse
import logging
from pathlib import Path

from src.data.preprocessing import DataPreprocessor
from src.utils.logging import setup_logging

# Setup logging
setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess data for LLM fine-tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input data file or directory",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data",
        help="Output directory for processed data",
    )

    parser.add_argument(
        "--format",
        type=str,
        default="jsonl",
        choices=["jsonl", "json", "csv", "parquet"],
        help="Input data format",
    )

    parser.add_argument(
        "--domain",
        type=str,
        default="custom",
        choices=["legal", "qa", "tech_qa", "custom"],
        help="Domain type for preprocessing",
    )

    parser.add_argument(
        "--min_length",
        type=int,
        default=10,
        help="Minimum text length",
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="Maximum text length",
    )

    parser.add_argument(
        "--val_size",
        type=float,
        default=0.1,
        help="Validation set size (fraction)",
    )

    parser.add_argument(
        "--test_size",
        type=float,
        default=0.1,
        help="Test set size (fraction)",
    )

    parser.add_argument(
        "--no_remove_duplicates",
        action="store_true",
        help="Don't remove duplicate examples",
    )

    return parser.parse_args()


def main():
    """Main preprocessing function."""
    args = parse_args()

    logger.info("=" * 80)
    logger.info("Data Preprocessing Configuration:")
    logger.info(f"  Input: {args.input}")
    logger.info(f"  Output directory: {args.output_dir}")
    logger.info(f"  Format: {args.format}")
    logger.info(f"  Domain: {args.domain}")
    logger.info(f"  Min length: {args.min_length}")
    logger.info(f"  Max length: {args.max_length}")
    logger.info(f"  Val size: {args.val_size}")
    logger.info(f"  Test size: {args.test_size}")
    logger.info("=" * 80)

    # Create preprocessor
    preprocessor = DataPreprocessor(
        min_length=args.min_length,
        max_length=args.max_length,
        remove_duplicates=not args.no_remove_duplicates,
    )

    # Load data
    logger.info("Loading data...")
    df = preprocessor.load_data(args.input, data_format=args.format)

    # Preprocess data
    logger.info("Preprocessing data...")
    df = preprocessor.preprocess(df, domain=args.domain)

    # Split data
    logger.info("Splitting data into train/val/test...")
    train_df, val_df, test_df = preprocessor.create_train_val_split(
        df,
        val_size=args.val_size,
        test_size=args.test_size,
    )

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save processed data
    logger.info("Saving processed data...")
    preprocessor.save_processed_data(train_df, output_dir / "train.jsonl", format="jsonl")
    preprocessor.save_processed_data(val_df, output_dir / "validation.jsonl", format="jsonl")
    preprocessor.save_processed_data(test_df, output_dir / "test.jsonl", format="jsonl")

    logger.info("=" * 80)
    logger.info("Preprocessing completed successfully!")
    logger.info(f"  Train: {len(train_df)} examples")
    logger.info(f"  Validation: {len(val_df)} examples")
    logger.info(f"  Test: {len(test_df)} examples")
    logger.info(f"  Output directory: {output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
