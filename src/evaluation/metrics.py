"""
Evaluation metrics for LLM fine-tuning.
Includes perplexity, BLEU, ROUGE, and custom domain-specific metrics.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def compute_perplexity(loss: float) -> float:
    """
    Compute perplexity from loss.

    Args:
        loss: Cross-entropy loss

    Returns:
        Perplexity value
    """
    return np.exp(loss)


def evaluate_model(
    model: PreTrainedModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device to run evaluation on

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}

            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss

            # Accumulate loss
            batch_tokens = (batch["labels"] != -100).sum().item()
            total_loss += loss.item() * batch_tokens
            total_tokens += batch_tokens

    # Calculate average loss and perplexity
    avg_loss = total_loss / total_tokens
    perplexity = compute_perplexity(avg_loss)

    metrics = {
        "loss": avg_loss,
        "perplexity": perplexity,
    }

    return metrics


def compute_generation_metrics(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Compute generation metrics (BLEU, ROUGE).
    Note: Requires additional dependencies (nltk, rouge-score)

    Args:
        predictions: Generated texts
        references: Reference texts

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from rouge_score import rouge_scorer

        # BLEU score
        smoothing = SmoothingFunction().method1
        bleu_scores = []

        for pred, ref in zip(predictions, references):
            pred_tokens = pred.split()
            ref_tokens = [ref.split()]
            bleu = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothing)
            bleu_scores.append(bleu)

        metrics["bleu"] = np.mean(bleu_scores)

        # ROUGE scores
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}

        for pred, ref in zip(predictions, references):
            scores = scorer.score(ref, pred)
            rouge_scores["rouge1"].append(scores["rouge1"].fmeasure)
            rouge_scores["rouge2"].append(scores["rouge2"].fmeasure)
            rouge_scores["rougeL"].append(scores["rougeL"].fmeasure)

        metrics["rouge1"] = np.mean(rouge_scores["rouge1"])
        metrics["rouge2"] = np.mean(rouge_scores["rouge2"])
        metrics["rougeL"] = np.mean(rouge_scores["rougeL"])

    except ImportError:
        logger.warning("NLTK or rouge-score not installed. Skipping generation metrics.")

    return metrics


def compute_metrics(eval_pred):
    """
    Compute metrics for HuggingFace Trainer.

    Args:
        eval_pred: EvalPrediction object with predictions and labels

    Returns:
        Dictionary of metrics
    """
    predictions, labels = eval_pred

    # Calculate loss (if not already calculated)
    # This is typically handled by the Trainer

    return {}


class MetricsTracker:
    """Track and aggregate metrics during training."""

    def __init__(self):
        """Initialize metrics tracker."""
        self.metrics = {}
        self.history = []

    def update(self, metrics: Dict[str, float], step: int):
        """
        Update metrics for a given step.

        Args:
            metrics: Dictionary of metric values
            step: Current training step
        """
        self.metrics.update(metrics)
        self.history.append({"step": step, **metrics})

    def get_latest(self) -> Dict[str, float]:
        """Get latest metrics."""
        return self.metrics.copy()

    def get_history(self) -> List[Dict]:
        """Get full metrics history."""
        return self.history.copy()

    def get_best(self, metric_name: str, mode: str = "min") -> Dict:
        """
        Get best metrics based on a specific metric.

        Args:
            metric_name: Metric to use for comparison
            mode: "min" or "max"

        Returns:
            Dictionary of best metrics
        """
        if not self.history:
            return {}

        if mode == "min":
            best = min(self.history, key=lambda x: x.get(metric_name, float("inf")))
        else:
            best = max(self.history, key=lambda x: x.get(metric_name, float("-inf")))

        return best

    def summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get summary statistics for all metrics.

        Returns:
            Dictionary of summary statistics
        """
        if not self.history:
            return {}

        summary = {}
        metric_names = set()
        for entry in self.history:
            metric_names.update(entry.keys())
        metric_names.discard("step")

        for metric_name in metric_names:
            values = [
                entry[metric_name] for entry in self.history if metric_name in entry
            ]

            if values:
                summary[metric_name] = {
                    "min": np.min(values),
                    "max": np.max(values),
                    "mean": np.mean(values),
                    "std": np.std(values),
                    "last": values[-1],
                }

        return summary
