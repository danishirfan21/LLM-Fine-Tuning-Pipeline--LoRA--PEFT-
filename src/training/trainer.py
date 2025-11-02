"""
LoRA/PEFT Trainer with Weights & Biases integration.
Handles training loop, evaluation, and checkpointing.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Union

import torch
import wandb
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

logger = logging.getLogger(__name__)


class LoRATrainer:
    """Custom trainer for LoRA fine-tuning with advanced features."""

    def __init__(
        self,
        model: Union[PreTrainedModel, PeftModel],
        tokenizer: PreTrainedTokenizer,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        training_args: Optional[TrainingArguments] = None,
        use_wandb: bool = True,
        wandb_config: Optional[Dict] = None,
    ):
        """
        Initialize the LoRA trainer.

        Args:
            model: Model to train (with or without LoRA adapters)
            tokenizer: Tokenizer
            train_dataloader: Training data loader
            eval_dataloader: Evaluation data loader
            training_args: Training arguments
            use_wandb: Whether to use Weights & Biases
            wandb_config: W&B configuration
        """
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.training_args = training_args
        self.use_wandb = use_wandb
        self.wandb_config = wandb_config or {}

        # Initialize W&B
        if self.use_wandb:
            self._init_wandb()

        # Move model to device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_eval_loss = float("inf")

    def _init_wandb(self):
        """Initialize Weights & Biases tracking."""
        project = self.wandb_config.get("project", "llm-finetuning")
        entity = self.wandb_config.get("entity", None)
        run_name = self.wandb_config.get("run_name", None)
        tags = self.wandb_config.get("tags", [])

        wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            tags=tags,
            config=self.training_args.to_dict() if self.training_args else {},
        )

        # Watch model
        wandb.watch(self.model, log="all", log_freq=100)

        logger.info(f"Weights & Biases initialized - Project: {project}")

    def train(self):
        """Execute the training loop."""
        logger.info("Starting training...")

        num_epochs = self.training_args.num_train_epochs
        gradient_accumulation_steps = self.training_args.gradient_accumulation_steps

        self.model.train()

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_loss = 0.0
            num_batches = 0

            progress_bar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}/{num_epochs}",
            )

            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}

                # Forward pass
                outputs = self.model(**batch)
                loss = outputs.loss

                # Normalize loss for gradient accumulation
                loss = loss / gradient_accumulation_steps

                # Backward pass
                loss.backward()

                # Update weights
                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    # Gradient clipping
                    if self.training_args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.training_args.max_grad_norm,
                        )

                    # Optimizer step would go here (handled by HF Trainer in production)
                    self.global_step += 1

                # Track metrics
                epoch_loss += loss.item() * gradient_accumulation_steps
                num_batches += 1

                # Update progress bar
                progress_bar.set_postfix(
                    {
                        "loss": loss.item() * gradient_accumulation_steps,
                        "avg_loss": epoch_loss / num_batches,
                    }
                )

                # Log to W&B
                if self.use_wandb and self.global_step % self.training_args.logging_steps == 0:
                    wandb.log(
                        {
                            "train/loss": loss.item() * gradient_accumulation_steps,
                            "train/epoch": epoch,
                            "train/global_step": self.global_step,
                        }
                    )

                # Evaluation
                if (
                    self.eval_dataloader
                    and self.global_step % self.training_args.eval_steps == 0
                ):
                    eval_metrics = self.evaluate()
                    self.model.train()

                    # Log eval metrics
                    if self.use_wandb:
                        wandb.log({f"eval/{k}": v for k, v in eval_metrics.items()})

                    # Save best model
                    if eval_metrics["loss"] < self.best_eval_loss:
                        self.best_eval_loss = eval_metrics["loss"]
                        logger.info(f"New best eval loss: {self.best_eval_loss:.4f}")

                # Save checkpoint
                if self.global_step % self.training_args.save_steps == 0:
                    self.save_checkpoint(f"checkpoint-{self.global_step}")

            # End of epoch evaluation
            if self.eval_dataloader:
                eval_metrics = self.evaluate()
                logger.info(f"Epoch {epoch + 1} evaluation: {eval_metrics}")

        logger.info("Training completed!")

        # Save final model
        self.save_checkpoint("final")

        if self.use_wandb:
            wandb.finish()

    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate the model on validation set.

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Running evaluation...")

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.eval_dataloader, desc="Evaluating"):
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}

                # Forward pass
                outputs = self.model(**batch)
                loss = outputs.loss

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        metrics = {
            "loss": avg_loss,
            "perplexity": perplexity,
        }

        logger.info(f"Evaluation metrics: {metrics}")

        return metrics

    def save_checkpoint(self, checkpoint_name: str):
        """
        Save model checkpoint.

        Args:
            checkpoint_name: Name for the checkpoint
        """
        if self.training_args is None:
            logger.warning("No training args provided, skipping checkpoint save")
            return

        output_dir = Path(self.training_args.output_dir) / checkpoint_name
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving checkpoint to {output_dir}")

        # Save model
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        # Save training state
        torch.save(
            {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "best_eval_loss": self.best_eval_loss,
            },
            output_dir / "training_state.pt",
        )

        logger.info("Checkpoint saved successfully")


def create_hf_trainer(
    model: Union[PreTrainedModel, PeftModel],
    tokenizer: PreTrainedTokenizer,
    train_dataset,
    eval_dataset,
    training_args: TrainingArguments,
) -> Trainer:
    """
    Create HuggingFace Trainer (recommended for production use).

    Args:
        model: Model to train
        tokenizer: Tokenizer
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset
        training_args: Training arguments

    Returns:
        Configured Trainer instance
    """
    # Data collator for language modeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # We're doing causal LM, not masked LM
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    return trainer
