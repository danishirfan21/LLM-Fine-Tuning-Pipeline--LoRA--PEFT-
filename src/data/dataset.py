"""
Custom dataset classes for instruction-based fine-tuning.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Union

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InstructionDataset(Dataset):
    """Dataset for instruction-based fine-tuning."""

    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        split: str = "train",
    ):
        """
        Initialize the instruction dataset.

        Args:
            data_path: Path to the data file (JSONL format)
            tokenizer: Tokenizer to use for encoding
            max_length: Maximum sequence length
            split: Dataset split (train, validation, test)
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split

        # Load the dataset
        logger.info(f"Loading {split} dataset from {self.data_path}")
        self.dataset = load_dataset("json", data_files=str(self.data_path), split="train")
        logger.info(f"Loaded {len(self.dataset)} examples for {split}")

    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training example.

        Args:
            idx: Index of the example

        Returns:
            Dictionary containing input_ids, attention_mask, and labels
        """
        example = self.dataset[idx]
        text = example["text"]

        # Tokenize the text
        encodings = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        # Prepare inputs and labels
        input_ids = encodings["input_ids"].squeeze(0)
        attention_mask = encodings["attention_mask"].squeeze(0)

        # For causal LM, labels are the same as input_ids
        # We'll mask padding tokens in the loss calculation
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # Ignore padding tokens in loss

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class CompletionDataset(Dataset):
    """Dataset for completion-style fine-tuning (prompt -> completion)."""

    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        prompt_column: str = "prompt",
        completion_column: str = "completion",
    ):
        """
        Initialize the completion dataset.

        Args:
            data_path: Path to the data file
            tokenizer: Tokenizer to use for encoding
            max_length: Maximum sequence length
            prompt_column: Column name for prompts
            completion_column: Column name for completions
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_column = prompt_column
        self.completion_column = completion_column

        # Load the dataset
        logger.info(f"Loading completion dataset from {self.data_path}")
        self.dataset = load_dataset("json", data_files=str(self.data_path), split="train")
        logger.info(f"Loaded {len(self.dataset)} examples")

    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training example.

        Args:
            idx: Index of the example

        Returns:
            Dictionary containing input_ids, attention_mask, and labels
        """
        example = self.dataset[idx]
        prompt = example[self.prompt_column]
        completion = example[self.completion_column]

        # Combine prompt and completion
        full_text = f"{prompt}{completion}"

        # Tokenize the full text
        full_encodings = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        # Tokenize just the prompt to find where to start computing loss
        prompt_encodings = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
        )

        # Prepare inputs and labels
        input_ids = full_encodings["input_ids"].squeeze(0)
        attention_mask = full_encodings["attention_mask"].squeeze(0)

        # Create labels: only compute loss on completion tokens
        labels = input_ids.clone()
        prompt_length = len(prompt_encodings["input_ids"])

        # Mask prompt tokens and padding tokens
        labels[:prompt_length] = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def create_dataloaders(
    train_path: Union[str, Path],
    val_path: Union[str, Path],
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    batch_size: int = 4,
    num_workers: int = 4,
) -> tuple:
    """
    Create training and validation dataloaders.

    Args:
        train_path: Path to training data
        val_path: Path to validation data
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        batch_size: Batch size
        num_workers: Number of data loading workers

    Returns:
        Tuple of (train_loader, val_loader)
    """
    from torch.utils.data import DataLoader

    train_dataset = InstructionDataset(
        data_path=train_path,
        tokenizer=tokenizer,
        max_length=max_length,
        split="train",
    )

    val_dataset = InstructionDataset(
        data_path=val_path,
        tokenizer=tokenizer,
        max_length=max_length,
        split="validation",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    logger.info(
        f"Created dataloaders - Train batches: {len(train_loader)}, "
        f"Val batches: {len(val_loader)}"
    )

    return train_loader, val_loader
