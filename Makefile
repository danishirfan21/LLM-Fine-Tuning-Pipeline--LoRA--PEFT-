# Makefile for LLM Fine-Tuning Pipeline

.PHONY: help install train evaluate serve test clean docker-build docker-run

# Default target
help:
	@echo "Available commands:"
	@echo "  make install          - Install dependencies"
	@echo "  make train            - Start training"
	@echo "  make evaluate         - Evaluate model"
	@echo "  make serve            - Start API server"
	@echo "  make demo             - Run interactive demo"
	@echo "  make test             - Run tests"
	@echo "  make clean            - Clean generated files"
	@echo "  make docker-build     - Build Docker image"
	@echo "  make docker-run       - Run Docker container"
	@echo "  make format           - Format code with black"
	@echo "  make lint             - Run linting"

# Installation
install:
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e ".[dev]"

# Training
train:
	python train.py --config config/config.yaml

train-resume:
	python train.py --config config/config.yaml --resume_from_checkpoint outputs/checkpoint-1000

# Evaluation
evaluate:
	python evaluate.py \
		--model_path outputs/final_model \
		--test_file data/test.jsonl \
		--output_dir evaluation_results

# Inference
serve:
	python serve.py \
		--model_path outputs/final_model \
		--host 0.0.0.0 \
		--port 8000

demo:
	python scripts/inference_demo.py \
		--model_path outputs/final_model \
		--mode instruction

# Data preprocessing
preprocess:
	python preprocess_data.py \
		--input data/raw \
		--output_dir data \
		--domain custom

# Docker
docker-build:
	docker build -t llm-finetuning .

docker-run:
	docker run -d \
		--name llm-api \
		--gpus all \
		-p 8000:8000 \
		-v $$(pwd)/outputs:/app/outputs \
		llm-finetuning

docker-train:
	docker-compose up train

docker-api:
	docker-compose up -d api

docker-stop:
	docker-compose down

# Testing
test:
	pytest tests/ -v

test-coverage:
	pytest tests/ --cov=src --cov-report=html

# Code quality
format:
	black src/ tests/ *.py
	isort src/ tests/ *.py

lint:
	flake8 src/ tests/ *.py
	mypy src/

# Cleanup
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf build/ dist/ .coverage htmlcov/

clean-models:
	rm -rf cache/ outputs/

clean-all: clean clean-models
	rm -rf data/train.jsonl data/validation.jsonl data/test.jsonl

# Download models
download-llama2:
	python scripts/download_model.py --model_name meta-llama/Llama-2-7b-hf --cache_dir cache

download-mistral:
	python scripts/download_model.py --model_name mistralai/Mistral-7B-v0.1 --cache_dir cache

download-falcon:
	python scripts/download_model.py --model_name tiiuae/falcon-7b --cache_dir cache

# Weights & Biases
wandb-login:
	wandb login

wandb-sync:
	wandb sync wandb/

# Environment
setup-env:
	conda create -n llm-finetuning python=3.10 -y
	conda activate llm-finetuning
	make install
