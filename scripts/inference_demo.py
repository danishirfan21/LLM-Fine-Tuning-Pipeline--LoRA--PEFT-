"""
Interactive inference demo script.
Loads a fine-tuned model and allows interactive text generation.
"""

import argparse
import logging

from src.inference.generator import create_inference_pipeline
from src.utils.logging import setup_logging

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Interactive inference demo")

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
        "--mode",
        type=str,
        default="instruction",
        choices=["instruction", "chat", "completion"],
        help="Inference mode",
    )

    return parser.parse_args()


def instruction_mode(generator):
    """Interactive instruction mode."""
    print("\n=== Instruction Mode ===")
    print("Type 'quit' to exit\n")

    while True:
        instruction = input("\nInstruction: ").strip()
        if instruction.lower() == "quit":
            break

        input_text = input("Input (optional, press Enter to skip): ").strip()

        print("\nGenerating response...")
        response = generator.generate_instruction(
            instruction=instruction,
            input_text=input_text,
            max_new_tokens=256,
            temperature=0.7,
        )

        print(f"\nResponse:\n{response}")
        print("-" * 80)


def chat_mode(generator):
    """Interactive chat mode."""
    print("\n=== Chat Mode ===")
    print("Type 'quit' to exit, 'clear' to clear history\n")

    history = []

    while True:
        message = input("\nYou: ").strip()

        if message.lower() == "quit":
            break

        if message.lower() == "clear":
            history = []
            print("History cleared!")
            continue

        print("\nAssistant: ", end="", flush=True)
        response = generator.chat(
            message=message,
            history=history,
            max_new_tokens=256,
            temperature=0.7,
        )

        print(response)

        # Update history
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": response})


def completion_mode(generator):
    """Interactive completion mode."""
    print("\n=== Completion Mode ===")
    print("Type 'quit' to exit\n")

    while True:
        prompt = input("\nPrompt: ").strip()

        if prompt.lower() == "quit":
            break

        print("\nGenerating...")
        response = generator.generate(
            prompt=prompt,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.95,
        )

        print(f"\nGenerated:\n{response}")
        print("-" * 80)


def main():
    """Main demo function."""
    args = parse_args()

    logger.info("=" * 80)
    logger.info("Loading model...")
    logger.info(f"  Model path: {args.model_path}")
    logger.info(f"  Base model: {args.base_model}")
    logger.info(f"  Mode: {args.mode}")
    logger.info("=" * 80)

    # Load model
    generator = create_inference_pipeline(
        model_path=args.model_path,
        base_model_name=args.base_model,
    )

    logger.info("Model loaded successfully!\n")

    # Run interactive mode
    if args.mode == "instruction":
        instruction_mode(generator)
    elif args.mode == "chat":
        chat_mode(generator)
    elif args.mode == "completion":
        completion_mode(generator)

    print("\nGoodbye!")


if __name__ == "__main__":
    main()
