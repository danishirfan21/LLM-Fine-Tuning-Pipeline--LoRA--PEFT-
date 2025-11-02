"""Setup script for LLM Fine-Tuning Pipeline."""

from setuptools import setup, find_packages

setup(
    name="llm-finetuning-lora",
    version="1.0.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
)
