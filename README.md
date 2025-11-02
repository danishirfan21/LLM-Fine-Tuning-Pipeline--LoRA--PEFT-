# LLM Fine-Tuning Pipeline with LoRA/PEFT

A production-ready pipeline for fine-tuning Large Language Models using LoRA (Low-Rank Adaptation) and PEFT (Parameter-Efficient Fine-Tuning). This project demonstrates efficient model customization, reproducible MLOps workflows, and deployment strategies for specialized domain applications.

## Features

- **Efficient Fine-Tuning**: LoRA/PEFT for memory-efficient training
- **4-bit/8-bit Quantization**: QLoRA support for training on consumer GPUs
- **Modular Pipeline**: Data preprocessing, training, evaluation, and inference
- **Experiment Tracking**: Weights & Biases integration
- **REST API Deployment**: FastAPI server for production deployment
- **Docker Support**: Containerized training and inference
- **Multiple Domains**: Pre-configured for legal, Q&A, and custom domains

## Project Structure

```
LLM Fine-Tuning Pipeline (LoRA, PEFT)/
├── config/
│   └── config.yaml              # Configuration file
├── data/
│   └── example_data.jsonl       # Example training data
├── src/
│   ├── data/
│   │   ├── preprocessing.py     # Data preprocessing utilities
│   │   └── dataset.py           # PyTorch dataset classes
│   ├── models/
│   │   └── model_loader.py      # Model loading with LoRA
│   ├── training/
│   │   └── trainer.py           # Training loop and trainer
│   ├── evaluation/
│   │   └── metrics.py           # Evaluation metrics
│   ├── inference/
│   │   └── generator.py         # Text generation utilities
│   ├── api/
│   │   └── server.py            # FastAPI server
│   └── utils/
│       ├── config.py            # Config management
│       └── logging.py           # Logging utilities
├── train.py                     # Training script
├── evaluate.py                  # Evaluation script
├── serve.py                     # API server script
├── preprocess_data.py           # Data preprocessing script
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose configuration
└── README.md                    # This file
```

## Requirements

- Python 3.9+
- CUDA-capable GPU (recommended: 16GB+ VRAM)
- 32GB+ RAM recommended

## Installation

### Option 1: Local Installation

```bash
# Clone the repository
git clone <repository-url>
cd "LLM Fine-Tuning Pipeline (LoRA, PEFT)"

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

### Option 2: Docker Installation

```bash
# Build Docker image
docker build -t llm-finetuning .

# Or use Docker Compose
docker-compose build
```

## Quick Start

### 1. Prepare Your Data

Create your training data in JSONL format with instruction-response pairs:

```json
{"text": "### Instruction:\nYour instruction here\n\n### Input:\nOptional input\n\n### Response:\nExpected output"}
```

Or use the preprocessing script:

```bash
python preprocess_data.py \
    --input data/raw/your_data.csv \
    --output_dir data \
    --domain qa \
    --val_size 0.1 \
    --test_size 0.1
```

### 2. Configure Training

Edit `config/config.yaml` to customize:
- Model selection (LLaMA-2, Falcon, Mistral, etc.)
- LoRA parameters (rank, alpha, target modules)
- Training hyperparameters
- Data paths

### 3. Train the Model

```bash
# Using local installation
python train.py --config config/config.yaml

# Using Docker
docker-compose up train

# With custom parameters
python train.py \
    --config config/config.yaml \
    --model_name meta-llama/Llama-2-7b-hf \
    --train_file data/train.jsonl \
    --val_file data/validation.jsonl \
    --output_dir outputs/my_model
```

### 4. Evaluate the Model

```bash
python evaluate.py \
    --model_path outputs/final_model \
    --base_model meta-llama/Llama-2-7b-hf \
    --test_file data/test.jsonl \
    --output_dir evaluation_results
```

### 5. Deploy as API

```bash
# Start API server
python serve.py \
    --model_path outputs/final_model \
    --base_model meta-llama/Llama-2-7b-hf \
    --host 0.0.0.0 \
    --port 8000

# Using Docker
docker-compose up api
```

Access the API documentation at `http://localhost:8000/docs`

## API Usage

### Generate Text

```bash
curl -X POST "http://localhost:8000/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "Explain quantum computing in simple terms:",
       "max_new_tokens": 256,
       "temperature": 0.7
     }'
```

### Instruction-Based Generation

```bash
curl -X POST "http://localhost:8000/generate/instruction" \
     -H "Content-Type: application/json" \
     -d '{
       "instruction": "Summarize the following text",
       "input_text": "Your text here...",
       "max_new_tokens": 128
     }'
```

### Batch Generation

```bash
curl -X POST "http://localhost:8000/generate/batch" \
     -H "Content-Type: application/json" \
     -d '{
       "prompts": ["Prompt 1", "Prompt 2", "Prompt 3"],
       "max_new_tokens": 256
     }'
```

## Configuration

### Key Configuration Options

**Model Settings:**
- `model.name`: HuggingFace model ID or local path
- `model.load_in_4bit`: Enable 4-bit quantization (QLoRA)
- `model.load_in_8bit`: Enable 8-bit quantization

**LoRA Settings:**
- `lora.r`: LoRA rank (8-64, higher = more parameters)
- `lora.lora_alpha`: LoRA alpha (typically 2x rank)
- `lora.target_modules`: Which layers to apply LoRA to

**Training Settings:**
- `training.num_train_epochs`: Number of training epochs
- `training.learning_rate`: Learning rate (2e-4 recommended for LoRA)
- `training.per_device_train_batch_size`: Batch size per GPU
- `training.gradient_accumulation_steps`: Steps to accumulate gradients

**W&B Integration:**
- `wandb.project`: W&B project name
- `wandb.entity`: W&B username/team
- `training.report_to`: Set to "wandb" to enable tracking

## Training Tips

### Memory Optimization
- Use 4-bit quantization (`load_in_4bit: true`)
- Enable gradient checkpointing
- Reduce batch size and increase gradient accumulation
- Lower LoRA rank (r=8 or r=16)

### Performance Tuning
- Increase LoRA rank for better quality (r=32 or r=64)
- Use bf16 precision on Ampere+ GPUs
- Increase batch size for faster training
- Use cosine learning rate schedule

### Domain Adaptation
- Prepare high-quality, domain-specific data
- Use 2-5k examples minimum
- Include diverse instruction types
- Balance input/output lengths

## Supported Models

- **LLaMA-2** (7B, 13B, 70B)
- **Falcon** (7B, 40B)
- **Mistral** (7B)
- **Zephyr** (7B)
- Any HuggingFace causal LM model

## Example Use Cases

### Legal Document Summarization
```yaml
dataset:
  domain: legal
  preprocessing:
    min_length: 100
    max_length: 2048
```

### Technical Q&A
```yaml
dataset:
  domain: tech_qa
  preprocessing:
    min_length: 20
    max_length: 1024
```

### Custom Domain
```yaml
dataset:
  domain: custom
  preprocessing:
    min_length: 10
    max_length: 512
```

## Experiment Tracking

This pipeline integrates with Weights & Biases for experiment tracking:

1. Sign up at [wandb.ai](https://wandb.ai)
2. Login: `wandb login`
3. Configure in `config.yaml`:
   ```yaml
   wandb:
     project: "my-llm-project"
     entity: "my-username"
   ```

Track:
- Training loss and learning rate
- Validation metrics
- Model parameters
- GPU utilization
- Sample generations

## Best Practices

1. **Data Quality**: Clean, well-formatted data is crucial
2. **Start Small**: Begin with small model (7B) and dataset
3. **Monitor Overfitting**: Use validation set and early stopping
4. **Experiment Tracking**: Always log experiments with W&B
5. **Version Control**: Track data, code, and model versions
6. **Reproducibility**: Set random seeds and document configs

## Troubleshooting

### CUDA Out of Memory
- Reduce `per_device_train_batch_size`
- Increase `gradient_accumulation_steps`
- Enable 4-bit quantization
- Lower LoRA rank
- Enable gradient checkpointing

### Slow Training
- Increase batch size
- Use multiple GPUs with `CUDA_VISIBLE_DEVICES`
- Reduce `logging_steps` and `eval_steps`
- Use bf16 instead of fp16

### Poor Model Quality
- Increase training epochs
- Improve data quality and quantity
- Increase LoRA rank
- Adjust learning rate
- Use larger base model

## Performance Benchmarks

Training on single A100 (40GB):

| Model | Quantization | Batch Size | Memory | Speed |
|-------|--------------|------------|--------|-------|
| LLaMA-2 7B | 4-bit | 4 | ~12GB | ~1200 tokens/sec |
| LLaMA-2 7B | 8-bit | 2 | ~18GB | ~800 tokens/sec |
| LLaMA-2 13B | 4-bit | 2 | ~16GB | ~600 tokens/sec |
| Falcon 7B | 4-bit | 4 | ~11GB | ~1300 tokens/sec |

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - See LICENSE file for details

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{llm_finetuning_lora,
  title = {LLM Fine-Tuning Pipeline with LoRA/PEFT},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/llm-finetuning-lora}
}
```

## Acknowledgments

- [HuggingFace Transformers](https://github.com/huggingface/transformers)
- [PEFT Library](https://github.com/huggingface/peft)
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)

## Resources

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [HuggingFace PEFT Docs](https://huggingface.co/docs/peft)
- [Weights & Biases Docs](https://docs.wandb.ai)

## Contact

For questions or support, please open an issue on GitHub.

---

**Note**: This pipeline requires access to base models (LLaMA-2, Falcon, etc.) which may require registration with model providers. Check model licenses before use.
