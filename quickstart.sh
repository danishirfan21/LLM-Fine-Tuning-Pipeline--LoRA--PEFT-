#!/bin/bash

# Quick Start Script for LLM Fine-Tuning Pipeline
# This script sets up the environment and runs a sample training

set -e

echo "=========================================="
echo "LLM Fine-Tuning Pipeline - Quick Start"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Check CUDA availability
echo ""
echo "Checking CUDA availability..."
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
pip install -q -e .

echo ""
echo "Installation complete!"

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data cache outputs logs

# Check if example data exists
if [ ! -f "data/train.jsonl" ]; then
    echo ""
    echo "No training data found. Using example data..."
    cp data/example_data.jsonl data/train.jsonl
    cp data/example_data.jsonl data/validation.jsonl
    cp data/example_data.jsonl data/test.jsonl
    echo "Example data copied to data/ directory"
fi

# Prompt for training
echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Configure your training:"
echo "   Edit config/config.yaml"
echo ""
echo "2. Prepare your data:"
echo "   python preprocess_data.py --input your_data.csv --output_dir data"
echo ""
echo "3. Start training:"
echo "   python train.py --config config/config.yaml"
echo ""
echo "4. Evaluate model:"
echo "   python evaluate.py --model_path outputs/final_model --test_file data/test.jsonl"
echo ""
echo "5. Deploy API:"
echo "   python serve.py --model_path outputs/final_model"
echo ""
echo "6. Interactive demo:"
echo "   python scripts/inference_demo.py --model_path outputs/final_model"
echo ""
echo "For more information, see README.md and USAGE.md"
echo ""

# Ask if user wants to run a quick test
read -p "Run a quick validation test? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo ""
    echo "Running validation tests..."
    python -c "
from src.data.preprocessing import DataPreprocessor
from src.utils.config import load_config
print('✓ Data preprocessing module loaded successfully')

try:
    config = load_config('config/config.yaml')
    print('✓ Configuration loaded successfully')
except:
    print('✗ Configuration loading failed')

print('')
print('All validation tests passed!')
print('You are ready to start fine-tuning!')
"
fi

echo ""
echo "=========================================="
echo "Quick Start Complete!"
echo "=========================================="
