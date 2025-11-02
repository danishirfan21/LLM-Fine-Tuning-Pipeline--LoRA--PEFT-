"""
FastAPI server for serving fine-tuned models.
Provides REST API endpoints for text generation.
"""

import logging
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference.generator import TextGenerator

logger = logging.getLogger(__name__)


# Request models
class GenerationRequest(BaseModel):
    """Request model for text generation."""

    prompt: str = Field(..., description="Input prompt for generation", min_length=1)
    max_new_tokens: int = Field(
        256,
        description="Maximum number of tokens to generate",
        ge=1,
        le=2048,
    )
    temperature: float = Field(
        0.7,
        description="Sampling temperature",
        ge=0.0,
        le=2.0,
    )
    top_p: float = Field(
        0.95,
        description="Nucleus sampling probability",
        ge=0.0,
        le=1.0,
    )
    top_k: int = Field(
        50,
        description="Top-k sampling parameter",
        ge=0,
    )
    repetition_penalty: float = Field(
        1.1,
        description="Repetition penalty",
        ge=1.0,
        le=2.0,
    )
    do_sample: bool = Field(
        True,
        description="Whether to use sampling",
    )
    num_return_sequences: int = Field(
        1,
        description="Number of sequences to generate",
        ge=1,
        le=5,
    )


class InstructionRequest(BaseModel):
    """Request model for instruction-based generation."""

    instruction: str = Field(..., description="The instruction/task", min_length=1)
    input_text: str = Field("", description="Optional input context")
    max_new_tokens: int = Field(256, ge=1, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)


class BatchGenerationRequest(BaseModel):
    """Request model for batch generation."""

    prompts: List[str] = Field(..., description="List of prompts", min_length=1, max_length=10)
    max_new_tokens: int = Field(256, ge=1, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)


class ChatRequest(BaseModel):
    """Request model for chat-based generation."""

    message: str = Field(..., description="User message", min_length=1)
    history: Optional[List[Dict[str, str]]] = Field(
        None,
        description="Chat history",
    )
    max_new_tokens: int = Field(256, ge=1, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)


# Response models
class GenerationResponse(BaseModel):
    """Response model for text generation."""

    generated_text: str
    prompt: str


class BatchGenerationResponse(BaseModel):
    """Response model for batch generation."""

    generated_texts: List[str]
    prompts: List[str]


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    model_loaded: bool


def create_app(generator: TextGenerator) -> FastAPI:
    """
    Create FastAPI application with model serving endpoints.

    Args:
        generator: TextGenerator instance

    Returns:
        FastAPI application
    """
    app = FastAPI(
        title="LLM Fine-Tuning API",
        description="REST API for fine-tuned language model inference",
        version="1.0.0",
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", tags=["General"])
    async def root():
        """Root endpoint."""
        return {
            "message": "LLM Fine-Tuning API",
            "version": "1.0.0",
            "docs": "/docs",
        }

    @app.get("/health", response_model=HealthResponse, tags=["General"])
    async def health_check():
        """Health check endpoint."""
        return {
            "status": "healthy",
            "model_loaded": generator.model is not None,
        }

    @app.post("/generate", response_model=GenerationResponse, tags=["Generation"])
    async def generate_text(request: GenerationRequest):
        """
        Generate text from a prompt.

        Args:
            request: Generation request parameters

        Returns:
            Generated text response
        """
        try:
            generated_text = generator.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                repetition_penalty=request.repetition_penalty,
                do_sample=request.do_sample,
                num_return_sequences=1,  # API returns single response
            )

            return GenerationResponse(
                generated_text=generated_text,
                prompt=request.prompt,
            )

        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/generate/instruction", response_model=GenerationResponse, tags=["Generation"])
    async def generate_instruction(request: InstructionRequest):
        """
        Generate response for instruction-based prompt.

        Args:
            request: Instruction request parameters

        Returns:
            Generated response
        """
        try:
            generated_text = generator.generate_instruction(
                instruction=request.instruction,
                input_text=request.input_text,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
            )

            return GenerationResponse(
                generated_text=generated_text,
                prompt=f"Instruction: {request.instruction}",
            )

        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/generate/batch", response_model=BatchGenerationResponse, tags=["Generation"])
    async def generate_batch(request: BatchGenerationRequest):
        """
        Generate text for multiple prompts in batch.

        Args:
            request: Batch generation request

        Returns:
            Batch generation response
        """
        try:
            generated_texts = generator.generate_batch(
                prompts=request.prompts,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
            )

            return BatchGenerationResponse(
                generated_texts=generated_texts,
                prompts=request.prompts,
            )

        except Exception as e:
            logger.error(f"Batch generation error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/chat", response_model=GenerationResponse, tags=["Generation"])
    async def chat(request: ChatRequest):
        """
        Generate chat response.

        Args:
            request: Chat request parameters

        Returns:
            Generated chat response
        """
        try:
            generated_text = generator.chat(
                message=request.message,
                history=request.history,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
            )

            return GenerationResponse(
                generated_text=generated_text,
                prompt=request.message,
            )

        except Exception as e:
            logger.error(f"Chat generation error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    return app
