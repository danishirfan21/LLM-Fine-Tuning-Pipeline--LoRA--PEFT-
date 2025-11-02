# Project Structure

This document provides a detailed overview of the project structure and file organization.

```
LLM Fine-Tuning Pipeline (LoRA, PEFT)/
│
├── config/                          # Configuration files
│   └── config.yaml                  # Main configuration file
│
├── data/                            # Data directory
│   └── example_data.jsonl           # Example training data
│
├── src/                             # Source code
│   ├── __init__.py
│   │
│   ├── data/                        # Data processing modules
│   │   ├── __init__.py
│   │   ├── preprocessing.py         # Data preprocessing pipeline
│   │   └── dataset.py               # PyTorch dataset classes
│   │
│   ├── models/                      # Model loading and configuration
│   │   ├── __init__.py
│   │   └── model_loader.py          # Model loading with LoRA/PEFT
│   │
│   ├── training/                    # Training modules
│   │   ├── __init__.py
│   │   └── trainer.py               # Training loop and trainer classes
│   │
│   ├── evaluation/                  # Evaluation modules
│   │   ├── __init__.py
│   │   └── metrics.py               # Evaluation metrics
│   │
│   ├── inference/                   # Inference modules
│   │   ├── __init__.py
│   │   └── generator.py             # Text generation utilities
│   │
│   ├── api/                         # API deployment
│   │   ├── __init__.py
│   │   └── server.py                # FastAPI server
│   │
│   └── utils/                       # Utility modules
│       ├── __init__.py
│       ├── config.py                # Configuration management
│       └── logging.py               # Logging utilities
│
├── scripts/                         # Utility scripts
│   ├── download_model.py            # Download and cache models
│   └── inference_demo.py            # Interactive inference demo
│
├── train.py                         # Main training script
├── evaluate.py                      # Evaluation script
├── serve.py                         # API server script
├── preprocess_data.py               # Data preprocessing script
│
├── requirements.txt                 # Python dependencies
├── setup.py                         # Package setup script
├── pyproject.toml                   # Project metadata and build config
│
├── Dockerfile                       # Docker image definition
├── docker-compose.yml               # Docker Compose configuration
├── Makefile                         # Common commands
├── quickstart.sh                    # Quick start script
│
├── .gitignore                       # Git ignore patterns
├── .env.example                     # Environment variables example
├── LICENSE                          # License file
│
├── README.md                        # Main documentation
├── USAGE.md                         # Detailed usage guide
└── PROJECT_STRUCTURE.md             # This file

Generated during runtime:
├── cache/                           # Downloaded model cache
├── outputs/                         # Training outputs and checkpoints
├── logs/                            # Log files
├── evaluation_results/              # Evaluation results
└── wandb/                           # Weights & Biases runs
```

## Module Descriptions

### Core Modules

#### `src/data/`
- **preprocessing.py**: Handles data cleaning, formatting, and preparation
  - `DataPreprocessor`: Main preprocessing class
  - Domain-specific preprocessing (legal, Q&A, custom)
  - Train/val/test splitting
  - Data filtering and deduplication

- **dataset.py**: PyTorch dataset implementations
  - `InstructionDataset`: For instruction-based fine-tuning
  - `CompletionDataset`: For completion-style training
  - Data loading and batching utilities

#### `src/models/`
- **model_loader.py**: Model loading and LoRA configuration
  - Load models with quantization (4-bit/8-bit)
  - Configure LoRA adapters
  - Merge adapters with base models
  - Save and load fine-tuned models

#### `src/training/`
- **trainer.py**: Training loop implementation
  - `LoRATrainer`: Custom training loop
  - `create_hf_trainer`: HuggingFace Trainer wrapper
  - Checkpoint management
  - W&B integration

#### `src/evaluation/`
- **metrics.py**: Evaluation metrics and tracking
  - Perplexity calculation
  - BLEU/ROUGE scores
  - `MetricsTracker`: Track metrics over time
  - Custom evaluation metrics

#### `src/inference/`
- **generator.py**: Text generation utilities
  - `TextGenerator`: Main generation class
  - Batch generation
  - Instruction-based generation
  - Chat mode support
  - `create_inference_pipeline`: Easy pipeline creation

#### `src/api/`
- **server.py**: FastAPI server implementation
  - REST API endpoints
  - Request/response models
  - CORS support
  - Error handling

#### `src/utils/`
- **config.py**: Configuration management
  - Load/save YAML configs
  - Update config values
  - Nested key access

- **logging.py**: Logging setup
  - Console and file logging
  - Log formatting
  - Logger creation

### Scripts

#### Main Scripts
- **train.py**: Main training entry point
- **evaluate.py**: Model evaluation script
- **serve.py**: API server launcher
- **preprocess_data.py**: Data preprocessing script

#### Utility Scripts (`scripts/`)
- **download_model.py**: Download models for offline use
- **inference_demo.py**: Interactive inference demo

### Configuration Files

#### `config/config.yaml`
Central configuration for:
- Model selection and loading
- LoRA hyperparameters
- Training settings
- Data paths
- W&B configuration
- Inference parameters
- API settings

#### `.env.example`
Environment variables template for:
- API keys (W&B, HuggingFace)
- CUDA configuration
- Paths and directories

### Docker Files

#### `Dockerfile`
Multi-stage build:
- Base stage: Common setup
- Training stage: For training
- Inference stage: For API deployment

#### `docker-compose.yml`
Services:
- Training service
- API service
- Preprocessing service

### Build and Package Files

#### `requirements.txt`
Python package dependencies

#### `setup.py`
Package installation script

#### `pyproject.toml`
Modern Python project configuration:
- Package metadata
- Dependencies
- Build system
- Tool configurations (black, isort, mypy)

#### `Makefile`
Common commands:
- Installation
- Training
- Evaluation
- Testing
- Docker operations
- Code formatting

## Workflow

### Training Workflow
```
Data Preparation → Model Loading → Training → Checkpoint Saving → Evaluation
     ↓                  ↓             ↓              ↓                ↓
preprocessing.py   model_loader.py  trainer.py   trainer.py      metrics.py
```

### Inference Workflow
```
Model Loading → Text Generation → API Deployment
     ↓               ↓                  ↓
model_loader.py  generator.py      server.py
```

### Data Processing Workflow
```
Raw Data → Preprocessing → Formatting → Splitting → Tokenization
   ↓           ↓              ↓           ↓             ↓
input     preprocessing.py  domain     train/val/   dataset.py
                            handlers      test
```

## Key Design Patterns

1. **Modular Architecture**: Each component is independent and reusable
2. **Configuration-Driven**: All settings in YAML for easy experimentation
3. **Pipeline Pattern**: Data flows through clear processing stages
4. **Factory Pattern**: Model and pipeline creation functions
5. **Strategy Pattern**: Different preprocessing for different domains

## Extension Points

1. **Custom Domains**: Add new preprocessing handlers in `preprocessing.py`
2. **Custom Metrics**: Extend `metrics.py` with new evaluation metrics
3. **Custom Models**: Add model-specific loading in `model_loader.py`
4. **Custom API Endpoints**: Extend `server.py` with new routes
5. **Custom Training Loops**: Implement custom trainers in `trainer.py`

## Best Practices

1. **Configuration**: Always use config files, avoid hardcoding
2. **Logging**: Use the logging module, not print statements
3. **Error Handling**: Implement proper exception handling
4. **Documentation**: Add docstrings to all functions
5. **Testing**: Write tests for new functionality
6. **Version Control**: Commit frequently with clear messages
