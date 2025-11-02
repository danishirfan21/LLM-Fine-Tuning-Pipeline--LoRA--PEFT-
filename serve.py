"""
Server script to deploy fine-tuned model as REST API.
"""

import argparse
import logging

import uvicorn

from src.api.server import create_app
from src.inference.generator import create_inference_pipeline
from src.utils.config import load_config
from src.utils.logging import setup_logging

# Setup logging
setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Deploy fine-tuned model as REST API",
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
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind the server",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the server",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes",
    )

    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload (for development)",
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file (optional)",
    )

    return parser.parse_args()


def main():
    """Main server function."""
    args = parse_args()

    # Load config if provided
    if args.config:
        logger.info(f"Loading configuration from {args.config}")
        config = load_config(args.config)

        # Override with config values if not provided via CLI
        if not args.model_path and "model" in config:
            args.model_path = config["model"].get("name")
        if not args.base_model and "model" in config:
            args.base_model = config["model"].get("base_model")
        if "api" in config:
            args.host = config["api"].get("host", args.host)
            args.port = config["api"].get("port", args.port)
            args.workers = config["api"].get("workers", args.workers)

    logger.info("=" * 80)
    logger.info("Server Configuration:")
    logger.info(f"  Model path: {args.model_path}")
    logger.info(f"  Base model: {args.base_model}")
    logger.info(f"  Host: {args.host}")
    logger.info(f"  Port: {args.port}")
    logger.info(f"  Workers: {args.workers}")
    logger.info("=" * 80)

    # Load model and create inference pipeline
    logger.info("Loading model...")
    generator = create_inference_pipeline(
        model_path=args.model_path,
        base_model_name=args.base_model,
    )

    logger.info("Model loaded successfully")

    # Create FastAPI app
    logger.info("Creating API application...")
    app = create_app(generator)

    # Start server
    logger.info(f"Starting server at http://{args.host}:{args.port}")
    logger.info(f"API documentation available at http://{args.host}:{args.port}/docs")
    logger.info("=" * 80)

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
