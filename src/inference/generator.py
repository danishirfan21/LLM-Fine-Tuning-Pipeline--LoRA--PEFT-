"""
Text generation utilities for fine-tuned models.
Supports batch generation and various decoding strategies.
"""

import logging
from typing import Dict, List, Optional, Union

import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


class TextGenerator:
    """Text generator for fine-tuned models."""

    def __init__(
        self,
        model: Union[PreTrainedModel, PeftModel],
        tokenizer: PreTrainedTokenizer,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the text generator.

        Args:
            model: Fine-tuned model (with or without PEFT adapters)
            tokenizer: Tokenizer
            device: Device to run inference on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Move model to device
        self.model = self.model.to(self.device)
        self.model.eval()

        logger.info(f"Text generator initialized on device: {self.device}")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        num_return_sequences: int = 1,
    ) -> Union[str, List[str]]:
        """
        Generate text from a prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            repetition_penalty: Penalty for repeated tokens
            do_sample: Whether to use sampling or greedy decoding
            num_return_sequences: Number of sequences to generate

        Returns:
            Generated text (or list of texts if num_return_sequences > 1)
        """
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode outputs
        generated_texts = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        # Remove the input prompt from generated text
        generated_texts = [
            text[len(prompt):].strip() if text.startswith(prompt) else text
            for text in generated_texts
        ]

        # Return single string if num_return_sequences == 1, else list
        if num_return_sequences == 1:
            return generated_texts[0]
        return generated_texts

    def generate_batch(
        self,
        prompts: List[str],
        **generation_kwargs,
    ) -> List[str]:
        """
        Generate text for a batch of prompts.

        Args:
            prompts: List of input prompts
            **generation_kwargs: Generation parameters

        Returns:
            List of generated texts
        """
        # Tokenize inputs
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.tokenizer.model_max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=generation_kwargs.get("max_new_tokens", 256),
                temperature=generation_kwargs.get("temperature", 0.7),
                top_p=generation_kwargs.get("top_p", 0.95),
                top_k=generation_kwargs.get("top_k", 50),
                repetition_penalty=generation_kwargs.get("repetition_penalty", 1.1),
                do_sample=generation_kwargs.get("do_sample", True),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode outputs
        generated_texts = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        # Remove prompts from generated text
        cleaned_texts = []
        for prompt, generated in zip(prompts, generated_texts):
            if generated.startswith(prompt):
                cleaned_texts.append(generated[len(prompt):].strip())
            else:
                cleaned_texts.append(generated)

        return cleaned_texts

    def generate_instruction(
        self,
        instruction: str,
        input_text: str = "",
        **generation_kwargs,
    ) -> str:
        """
        Generate response for instruction-based prompts.

        Args:
            instruction: The instruction/task
            input_text: Optional input context
            **generation_kwargs: Generation parameters

        Returns:
            Generated response
        """
        # Format prompt using instruction template
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

        return self.generate(prompt, **generation_kwargs)

    def chat(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        **generation_kwargs,
    ) -> str:
        """
        Generate response in a chat format.

        Args:
            message: User message
            history: Chat history (list of {"role": "user/assistant", "content": "..."})
            **generation_kwargs: Generation parameters

        Returns:
            Generated response
        """
        # Build prompt from history
        prompt = ""
        if history:
            for turn in history:
                role = turn["role"]
                content = turn["content"]
                if role == "user":
                    prompt += f"User: {content}\n"
                elif role == "assistant":
                    prompt += f"Assistant: {content}\n"

        # Add current message
        prompt += f"User: {message}\nAssistant:"

        return self.generate(prompt, **generation_kwargs)


def create_inference_pipeline(
    model_path: str,
    base_model_name: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> TextGenerator:
    """
    Create an inference pipeline from a saved model.

    Args:
        model_path: Path to saved model (can be base model or PEFT adapters)
        base_model_name: Base model name (required if loading PEFT adapters)
        device: Device to run inference on

    Returns:
        TextGenerator instance
    """
    from src.models.model_loader import load_model_and_tokenizer, load_peft_model

    logger.info(f"Loading model from {model_path}")

    # Check if this is a PEFT model
    from pathlib import Path

    adapter_config_path = Path(model_path) / "adapter_config.json"

    if adapter_config_path.exists():
        # Load PEFT model
        if base_model_name is None:
            raise ValueError("base_model_name is required when loading PEFT adapters")

        model, tokenizer = load_peft_model(
            base_model_name=base_model_name,
            adapter_path=model_path,
            load_in_4bit=True,
        )
    else:
        # Load full model
        model, tokenizer = load_model_and_tokenizer(
            model_name=model_path,
            load_in_4bit=False,
        )

    generator = TextGenerator(
        model=model,
        tokenizer=tokenizer,
        device=device,
    )

    logger.info("Inference pipeline created successfully")

    return generator
