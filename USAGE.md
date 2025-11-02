# Detailed Usage Guide

This guide provides step-by-step instructions for using the LLM Fine-Tuning Pipeline.

## Table of Contents
1. [Environment Setup](#environment-setup)
2. [Data Preparation](#data-preparation)
3. [Model Training](#model-training)
4. [Model Evaluation](#model-evaluation)
5. [Inference](#inference)
6. [API Deployment](#api-deployment)
7. [Advanced Features](#advanced-features)

## Environment Setup

### Prerequisites

1. **Hardware Requirements**
   - GPU: NVIDIA GPU with 16GB+ VRAM (RTX 3090, A100, etc.)
   - RAM: 32GB+ recommended
   - Storage: 50GB+ free space for models and data

2. **Software Requirements**
   - Python 3.9+
   - CUDA 11.8+ or 12.1+
   - Git

### Installation Steps

1. **Clone Repository**
   ```bash
   git clone <repository-url>
   cd "LLM Fine-Tuning Pipeline (LoRA, PEFT)"
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or
   venv\Scripts\activate  # Windows
   ```

3. **Install Dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install -e .
   ```

4. **Verify Installation**
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
   python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
   python -c "import peft; print(f'PEFT: {peft.__version__}')"
   ```

## Data Preparation

### Data Format

The pipeline expects data in instruction-response format:

```json
{
  "text": "### Instruction:\n<instruction>\n\n### Input:\n<optional_input>\n\n### Response:\n<response>"
}
```

### Example: Legal Summarization

**Input Data (raw):**
```csv
case_id,case_text,summary
1,"In Smith v. Jones...","Court ruled in favor of Smith..."
2,"In Doe v. Roe...","Settlement reached..."
```

**Step 1: Convert to Instruction Format**

Create a Python script:
```python
import pandas as pd
import json

df = pd.read_csv('legal_cases.csv')

with open('legal_data.jsonl', 'w') as f:
    for _, row in df.iterrows():
        formatted = {
            "text": f"### Instruction:\nSummarize the following legal case:\n\n### Input:\n{row['case_text']}\n\n### Response:\n{row['summary']}"
        }
        f.write(json.dumps(formatted) + '\n')
```

**Step 2: Preprocess Data**

```bash
python preprocess_data.py \
    --input legal_data.jsonl \
    --output_dir data \
    --domain legal \
    --min_length 50 \
    --max_length 2048 \
    --val_size 0.1 \
    --test_size 0.1
```

This creates:
- `data/train.jsonl` (80% of data)
- `data/validation.jsonl` (10% of data)
- `data/test.jsonl` (10% of data)

### Example: Tech Q&A

**Input Data:**
```json
[
  {
    "question": "What is Python?",
    "answer": "Python is a high-level programming language..."
  }
]
```

**Convert:**
```python
import json

with open('qa_raw.json', 'r') as f:
    data = json.load(f)

with open('qa_data.jsonl', 'w') as f:
    for item in data:
        formatted = {
            "text": f"### Instruction:\n{item['question']}\n\n### Input:\n\n### Response:\n{item['answer']}"
        }
        f.write(json.dumps(formatted) + '\n')
```

## Model Training

### Basic Training

**1. Configure Training**

Edit `config/config.yaml`:
```yaml
model:
  name: "meta-llama/Llama-2-7b-hf"
  load_in_4bit: true

lora:
  r: 16
  lora_alpha: 32

training:
  num_train_epochs: 3
  per_device_train_batch_size: 4
  learning_rate: 2.0e-4

data:
  train_file: "./data/train.jsonl"
  validation_file: "./data/validation.jsonl"
```

**2. Start Training**

```bash
python train.py --config config/config.yaml
```

### Advanced Training Options

**Multi-GPU Training:**
```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py --config config/config.yaml
```

**Resume from Checkpoint:**
```bash
python train.py \
    --config config/config.yaml \
    --resume_from_checkpoint outputs/checkpoint-1000
```

**Override Config Parameters:**
```bash
python train.py \
    --config config/config.yaml \
    --output_dir outputs/experiment_1 \
    --model_name mistralai/Mistral-7B-v0.1
```

### Monitoring Training

**1. Weights & Biases (Recommended)**

```bash
# Login to W&B
wandb login

# Training automatically logs to W&B
python train.py --config config/config.yaml
```

View metrics at: https://wandb.ai/your-username/your-project

**2. TensorBoard**

```yaml
# In config.yaml
training:
  report_to: "tensorboard"
```

```bash
# Start TensorBoard
tensorboard --logdir outputs/logs
```

## Model Evaluation

### Quantitative Evaluation

```bash
python evaluate.py \
    --model_path outputs/final_model \
    --base_model meta-llama/Llama-2-7b-hf \
    --test_file data/test.jsonl \
    --output_dir evaluation_results \
    --num_samples 10
```

**Output:**
- Loss and perplexity metrics
- Sample generations
- BLEU/ROUGE scores (if available)

### Qualitative Evaluation

**Interactive Testing:**

```python
from src.inference.generator import create_inference_pipeline

# Load model
generator = create_inference_pipeline(
    model_path="outputs/final_model",
    base_model_name="meta-llama/Llama-2-7b-hf"
)

# Generate
result = generator.generate_instruction(
    instruction="Summarize the key points of quantum computing",
    max_new_tokens=256
)

print(result)
```

## Inference

### Python API

```python
from src.inference.generator import create_inference_pipeline

# Initialize
generator = create_inference_pipeline(
    model_path="outputs/final_model",
    base_model_name="meta-llama/Llama-2-7b-hf"
)

# Single generation
text = generator.generate(
    prompt="Explain machine learning:",
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.95
)

# Instruction-based
response = generator.generate_instruction(
    instruction="Write a Python function to sort a list",
    input_text="",
    max_new_tokens=200
)

# Batch generation
results = generator.generate_batch(
    prompts=["Prompt 1", "Prompt 2", "Prompt 3"],
    max_new_tokens=128
)

# Chat mode
response = generator.chat(
    message="Hello! Can you help me with Python?",
    history=[
        {"role": "user", "content": "Previous message"},
        {"role": "assistant", "content": "Previous response"}
    ]
)
```

## API Deployment

### Local Deployment

**1. Start Server**

```bash
python serve.py \
    --model_path outputs/final_model \
    --base_model meta-llama/Llama-2-7b-hf \
    --host 0.0.0.0 \
    --port 8000
```

**2. Test API**

```bash
# Health check
curl http://localhost:8000/health

# Generate text
curl -X POST "http://localhost:8000/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "What is artificial intelligence?",
       "max_new_tokens": 256,
       "temperature": 0.7
     }'
```

### Docker Deployment

**1. Build Image**

```bash
docker build -t llm-api .
```

**2. Run Container**

```bash
docker run -d \
    --name llm-api \
    --gpus all \
    -p 8000:8000 \
    -v $(pwd)/outputs:/app/outputs \
    llm-api
```

**3. Using Docker Compose**

```bash
# Start API service
docker-compose up -d api

# View logs
docker-compose logs -f api

# Stop service
docker-compose down
```

### Production Deployment

**Kubernetes Example:**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-api
spec:
  replicas: 2
  selector:
    matchLabels:
      app: llm-api
  template:
    metadata:
      labels:
        app: llm-api
    spec:
      containers:
      - name: llm-api
        image: your-registry/llm-api:latest
        ports:
        - containerPort: 8000
        resources:
          limits:
            nvidia.com/gpu: 1
          requests:
            memory: "16Gi"
            cpu: "4"
---
apiVersion: v1
kind: Service
metadata:
  name: llm-api-service
spec:
  selector:
    app: llm-api
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

## Advanced Features

### Custom Domain Adaptation

**1. Create Domain-Specific Template**

```python
# In preprocessing.py, add custom domain handler
def preprocess_medical_data(self, df):
    processed_data = []
    for _, row in df.iterrows():
        formatted_text = self.format_instruction(
            instruction="Provide medical information:",
            input_text=row.get("symptoms", ""),
            output=row.get("diagnosis", ""),
        )
        processed_data.append({"text": formatted_text})
    return pd.DataFrame(processed_data)
```

### Hyperparameter Optimization

```python
import wandb
from itertools import product

# Define search space
learning_rates = [1e-4, 2e-4, 5e-4]
lora_ranks = [8, 16, 32]

for lr, rank in product(learning_rates, lora_ranks):
    # Update config
    config = load_config("config/config.yaml")
    config["training"]["learning_rate"] = lr
    config["lora"]["r"] = rank

    # Start training with W&B
    # Train model...
```

### Model Merging

```python
from src.models.model_loader import load_peft_model, merge_and_save_model

# Load model with adapters
model, tokenizer = load_peft_model(
    base_model_name="meta-llama/Llama-2-7b-hf",
    adapter_path="outputs/final_model"
)

# Merge and save
merge_and_save_model(
    model=model,
    tokenizer=tokenizer,
    output_dir="outputs/merged_model",
    push_to_hub=True,
    hub_model_id="your-username/your-model"
)
```

### Custom Evaluation Metrics

```python
from src.evaluation.metrics import MetricsTracker

tracker = MetricsTracker()

for step in range(1000):
    # Training step...
    metrics = {
        "loss": 0.5,
        "accuracy": 0.85,
        "custom_metric": 0.92
    }
    tracker.update(metrics, step)

# Get summary
summary = tracker.summary()
best = tracker.get_best("loss", mode="min")
```

## Tips and Tricks

1. **Start Small**: Test with 100-1000 examples first
2. **Monitor GPU**: Use `nvidia-smi` or `watch -n 1 nvidia-smi`
3. **Save Checkpoints**: Train incrementally and save often
4. **Version Everything**: Use git for code, DVC for data
5. **Experiment Tracking**: Always use W&B or MLflow

## Common Issues

See TROUBLESHOOTING.md for detailed solutions.
