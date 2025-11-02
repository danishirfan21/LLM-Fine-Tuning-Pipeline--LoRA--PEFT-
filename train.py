"""
Main training script for LLM fine-tuning with LoRA/PEFT.
Orchestrates data loading, model preparation, and training.
"""

import argparse
import logging
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import TrainingArguments

from src.data.dataset import InstructionDataset
from src.models.model_loader import load_model_and_tokenizer, prepare_model_for_lora
from src.training.trainer import create_hf_trainer
from src.utils.config import load_config
from src.utils.logging import setup_logging

# Setup logging
setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune LLM with LoRA/PEFT",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Model name or path (overrides config)",
    )

    parser.add_argument(
        "--train_file",
        type=str,
        default=None,
        help="Training data file (overrides config)",
    )

    parser.add_argument(
        "--val_file",
        type=str,
        default=None,
        help="Validation data file (overrides config)",
    )

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Resume training from checkpoint",
    )

    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable Weights & Biases logging",
    )

    return parser.parse_args()


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()

    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Override config with command line arguments
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir
    if args.model_name:
        config["model"]["name"] = args.model_name
    if args.train_file:
        config["data"]["train_file"] = args.train_file
    if args.val_file:
        config["data"]["validation_file"] = args.val_file
    if args.no_wandb:
        config["training"]["report_to"] = "none"

    # Create output directory
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Log configuration
    logger.info("=" * 80)
    logger.info("Training Configuration:")
    logger.info(f"  Model: {config['model']['name']}")
    logger.info(f"  Output directory: {output_dir}")
    logger.info(f"  Training data: {config['data']['train_file']}")
    logger.info(f"  Validation data: {config['data']['validation_file']}")
    logger.info(f"  Epochs: {config['training']['num_train_epochs']}")
    logger.info(f"  Batch size: {config['training']['per_device_train_batch_size']}")
    logger.info(f"  Learning rate: {config['training']['learning_rate']}")
    logger.info(f"  LoRA rank: {config['lora']['r']}")
    logger.info("=" * 80)

    # Load model and tokenizer
    logger.info("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(
        model_name=config["model"]["name"],
        cache_dir=config["model"].get("cache_dir"),
        load_in_4bit=config["model"].get("load_in_4bit", True),
        load_in_8bit=config["model"].get("load_in_8bit", False),
        trust_remote_code=config["model"].get("trust_remote_code", True),
    )

    # Prepare model for LoRA
    logger.info("Preparing model for LoRA fine-tuning...")
    model = prepare_model_for_lora(
        model=model,
        lora_config=config["lora"],
        gradient_checkpointing=config["training"].get("gradient_checkpointing", True),
    )

    # Load datasets
    logger.info("Loading datasets...")
    train_dataset = load_dataset(
        "json",
        data_files=config["data"]["train_file"],
        split="train",
    )

    eval_dataset = load_dataset(
        "json",
        data_files=config["data"]["validation_file"],
        split="train",
    )

    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Eval dataset size: {len(eval_dataset)}")

    # Tokenize datasets
    logger.info("Tokenizing datasets...")
    max_length = config["data"]["max_length"]

    def tokenize_function(examples):
        """Tokenize examples."""
        # Tokenize the text
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

        # For causal LM, labels are the same as input_ids
        tokenized["labels"] = tokenized["input_ids"].copy()

        return tokenized

    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing training data",
    )

    eval_dataset = eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=eval_dataset.column_names,
        desc="Tokenizing evaluation data",
    )

    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=config["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        warmup_steps=config["training"]["warmup_steps"],
        max_steps=config["training"]["max_steps"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        eval_steps=config["training"]["eval_steps"],
        save_total_limit=config["training"]["save_total_limit"],
        fp16=config["training"].get("fp16", False),
        bf16=config["training"].get("bf16", True),
        optim=config["training"].get("optim", "paged_adamw_8bit"),
        gradient_checkpointing=config["training"].get("gradient_checkpointing", True),
        max_grad_norm=config["training"]["max_grad_norm"],
        weight_decay=config["training"]["weight_decay"],
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        report_to=config["training"]["report_to"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_strategy="steps",
        evaluation_strategy="steps",
        logging_dir=str(output_dir / "logs"),
        run_name=config["wandb"].get("run_name"),
    )

    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_hf_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        training_args=training_args,
    )

    # Start training
    logger.info("Starting training...")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Save final model
    logger.info("Saving final model...")
    trainer.save_model(str(output_dir / "final_model"))

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    # Final evaluation
    logger.info("Running final evaluation...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    logger.info("=" * 80)
    logger.info("Training completed successfully!")
    logger.info(f"Final model saved to: {output_dir / 'final_model'}")
    logger.info(f"Eval loss: {eval_metrics['eval_loss']:.4f}")
    logger.info(f"Eval perplexity: {torch.exp(torch.tensor(eval_metrics['eval_loss'])):.2f}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
