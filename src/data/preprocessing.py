"""
Data preprocessing pipeline for LLM fine-tuning.
Handles data cleaning, formatting, and preparation for training.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
from datasets import Dataset, load_dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocesses data for instruction-based fine-tuning."""

    def __init__(
        self,
        instruction_template: str = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}",
        min_length: int = 10,
        max_length: int = 2048,
        remove_duplicates: bool = True,
    ):
        """
        Initialize the data preprocessor.

        Args:
            instruction_template: Template for formatting instruction data
            min_length: Minimum character length for valid examples
            max_length: Maximum character length for valid examples
            remove_duplicates: Whether to remove duplicate examples
        """
        self.instruction_template = instruction_template
        self.min_length = min_length
        self.max_length = max_length
        self.remove_duplicates = remove_duplicates

    def load_data(
        self,
        data_path: Union[str, Path],
        data_format: str = "jsonl",
    ) -> pd.DataFrame:
        """
        Load data from various formats.

        Args:
            data_path: Path to the data file
            data_format: Format of the data (jsonl, json, csv, parquet, huggingface)

        Returns:
            DataFrame containing the loaded data
        """
        data_path = Path(data_path)
        logger.info(f"Loading data from {data_path}")

        if data_format == "jsonl":
            data = []
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data.append(json.loads(line))
            df = pd.DataFrame(data)

        elif data_format == "json":
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            df = pd.DataFrame(data)

        elif data_format == "csv":
            df = pd.read_csv(data_path)

        elif data_format == "parquet":
            df = pd.read_parquet(data_path)

        elif data_format == "huggingface":
            # Load from HuggingFace datasets
            dataset = load_dataset(str(data_path))
            df = dataset["train"].to_pandas()

        else:
            raise ValueError(f"Unsupported data format: {data_format}")

        logger.info(f"Loaded {len(df)} examples")
        return df

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""

        # Remove extra whitespace
        text = " ".join(text.split())

        # Remove special characters that might cause issues
        text = text.replace("\r", "\n")
        text = text.strip()

        return text

    def format_instruction(
        self,
        instruction: str,
        input_text: str = "",
        output: str = "",
    ) -> str:
        """
        Format data into instruction template.

        Args:
            instruction: The instruction/task description
            input_text: Optional input context
            output: The expected output/response

        Returns:
            Formatted instruction string
        """
        return self.instruction_template.format(
            instruction=self.clean_text(instruction),
            input=self.clean_text(input_text),
            output=self.clean_text(output),
        )

    def filter_by_length(self, df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
        """
        Filter examples by length.

        Args:
            df: Input DataFrame
            text_column: Column name containing the text

        Returns:
            Filtered DataFrame
        """
        initial_count = len(df)

        df["text_length"] = df[text_column].str.len()
        df = df[
            (df["text_length"] >= self.min_length) & (df["text_length"] <= self.max_length)
        ].copy()
        df = df.drop(columns=["text_length"])

        filtered_count = initial_count - len(df)
        logger.info(f"Filtered {filtered_count} examples by length (kept {len(df)})")

        return df

    def remove_duplicate_examples(self, df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
        """
        Remove duplicate examples.

        Args:
            df: Input DataFrame
            text_column: Column name containing the text

        Returns:
            DataFrame with duplicates removed
        """
        initial_count = len(df)
        df = df.drop_duplicates(subset=[text_column], keep="first")
        duplicate_count = initial_count - len(df)

        logger.info(f"Removed {duplicate_count} duplicate examples (kept {len(df)})")
        return df

    def preprocess_legal_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess legal domain data (example domain-specific preprocessing).

        Args:
            df: Input DataFrame with columns: case_name, case_text, summary

        Returns:
            Preprocessed DataFrame with instruction format
        """
        logger.info("Preprocessing legal domain data")

        processed_data = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing legal data"):
            formatted_text = self.format_instruction(
                instruction="Summarize the following legal case:",
                input_text=row.get("case_text", ""),
                output=row.get("summary", ""),
            )

            processed_data.append({"text": formatted_text})

        return pd.DataFrame(processed_data)

    def preprocess_qa_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess Q&A data (tech support, general QA, etc.).

        Args:
            df: Input DataFrame with columns: question, context, answer

        Returns:
            Preprocessed DataFrame with instruction format
        """
        logger.info("Preprocessing Q&A data")

        processed_data = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Q&A data"):
            formatted_text = self.format_instruction(
                instruction=row.get("question", ""),
                input_text=row.get("context", ""),
                output=row.get("answer", ""),
            )

            processed_data.append({"text": formatted_text})

        return pd.DataFrame(processed_data)

    def preprocess(
        self,
        df: pd.DataFrame,
        domain: str = "custom",
        text_column: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Complete preprocessing pipeline.

        Args:
            df: Input DataFrame
            domain: Domain type (legal, qa, custom)
            text_column: Column name for custom domain preprocessing

        Returns:
            Preprocessed DataFrame ready for training
        """
        logger.info(f"Starting preprocessing pipeline for {domain} domain")

        # Domain-specific preprocessing
        if domain == "legal":
            df = self.preprocess_legal_data(df)
        elif domain == "qa" or domain == "tech_qa":
            df = self.preprocess_qa_data(df)
        elif domain == "custom" and text_column:
            # For custom datasets with pre-formatted text
            df = df[[text_column]].copy()
            df.columns = ["text"]
        else:
            raise ValueError(f"Unsupported domain: {domain}")

        # Apply filters
        df = self.filter_by_length(df, text_column="text")

        if self.remove_duplicates:
            df = self.remove_duplicate_examples(df, text_column="text")

        logger.info(f"Preprocessing complete. Final dataset size: {len(df)}")
        return df

    def save_processed_data(
        self,
        df: pd.DataFrame,
        output_path: Union[str, Path],
        format: str = "jsonl",
    ):
        """
        Save preprocessed data to disk.

        Args:
            df: DataFrame to save
            output_path: Output file path
            format: Output format (jsonl, json, parquet)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving processed data to {output_path}")

        if format == "jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for _, row in df.iterrows():
                    f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")

        elif format == "json":
            df.to_json(output_path, orient="records", force_ascii=False, indent=2)

        elif format == "parquet":
            df.to_parquet(output_path, index=False)

        else:
            raise ValueError(f"Unsupported output format: {format}")

        logger.info(f"Saved {len(df)} examples to {output_path}")

    def create_train_val_split(
        self,
        df: pd.DataFrame,
        val_size: float = 0.1,
        test_size: float = 0.1,
        random_state: int = 42,
    ) -> tuple:
        """
        Split data into train, validation, and test sets.

        Args:
            df: Input DataFrame
            val_size: Validation set size (fraction)
            test_size: Test set size (fraction)
            random_state: Random seed for reproducibility

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        from sklearn.model_selection import train_test_split

        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
        )

        # Second split: separate validation set from remaining data
        val_ratio = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio,
            random_state=random_state,
        )

        logger.info(
            f"Dataset split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}"
        )

        return train_df, val_df, test_df
