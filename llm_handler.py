"""
LLM Handler - Async interface to TinyLlama.

This module handles all communication with the LLM.
It knows nothing about states or business logic.
"""

import asyncio
import time
import logging
from typing import Optional, AsyncGenerator
from dataclasses import dataclass

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from types1 import (
    LLMRequest,
    LLMResponse,
    LLMError,
    Message,
    FinishReason,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for the LLM handler."""
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device: str = "auto"  # "cpu", "cuda", "auto"
    torch_dtype: str = "float16"  # "float16", "float32", "bfloat16"
    max_retries: int = 3
    retry_delay: float = 1.0


class LLMHandler:
    """
    Handles all LLM communication.
    
    Responsibilities:
    - Load and manage the model
    - Format prompts according to model's chat template
    - Send requests and parse responses
    - Handle transport-level errors and retries
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.model = None
        self.tokenizer = None
        self._loaded = False

    async def initialize(self) -> None:
        """Load the model and tokenizer asynchronously."""
        if self._loaded:
            return

        logger.info(f"Loading model: {self.config.model_name}")
        
        # Run model loading in executor to not block event loop
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_model)
        
        self._loaded = True
        logger.info("Model loaded successfully")

    def _load_model(self) -> None:
        """Synchronous model loading (runs in executor)."""
        # Determine device
        if self.config.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.config.device

        # Determine dtype
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        dtype = dtype_map.get(self.config.torch_dtype, torch.float16)
        
        # For CPU, use float32
        if device == "cpu":
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=dtype,
            device_map=device if device == "cuda" else None,
            trust_remote_code=True,
        )
        
        if device == "cpu":
            self.model = self.model.to("cpu")

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _format_messages(self, request: LLMRequest) -> str:
        """
        Format messages into the chat template expected by TinyLlama.
        
        TinyLlama uses the ChatML format:
        <|system|>
        {system_message}</s>
        <|user|>
        {user_message}</s>
        <|assistant|>
        {assistant_message}</s>
        """
        formatted_messages = []
        
        # Add system prompt if provided
        if request.system_prompt:
            formatted_messages.append({
                "role": "system",
                "content": request.system_prompt
            })
        
        # Add conversation messages
        for msg in request.messages:
            formatted_messages.append({
                "role": msg.role,
                "content": msg.content
            })
        
        # Use the tokenizer's chat template
        try:
            prompt = self.tokenizer.apply_chat_template(
                formatted_messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception:
            # Fallback to manual formatting
            prompt = self._manual_format(formatted_messages)
        
        return prompt

    def _manual_format(self, messages: list[dict]) -> str:
        """Manual ChatML formatting as fallback."""
        formatted = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            formatted += f"<|{role}|>\n{content}</s>\n"
        formatted += "<|assistant|>\n"
        return formatted

    async def generate(self, request: LLMRequest) -> LLMResponse | LLMError:
        """
        Generate a response from the LLM.
        
        Args:
            request: The LLM request containing messages and parameters.
            
        Returns:
            LLMResponse on success, LLMError on failure.
        """
        if not self._loaded:
            await self.initialize()

        try:
            # Format the prompt
            prompt = self._format_messages(request)
            logger.debug(f"Formatted prompt:\n{prompt}")

            # Run generation in executor
            loop = asyncio.get_event_loop()
            start_time = time.time()
            
            result = await loop.run_in_executor(
                None,
                lambda: self._generate_sync(prompt, request)
            )
            
            generation_time = time.time() - start_time
            result.generation_time = generation_time
            
            logger.info(
                f"Generated {result.completion_tokens} tokens "
                f"in {generation_time:.2f}s"
            )
            
            return result

        except Exception as e:
            logger.error(f"Generation error: {e}")
            return LLMError(
                error_type=type(e).__name__,
                message=str(e),
                retryable=self._is_retryable(e),
                original_error=e,
            )

    def _generate_sync(self, prompt: str, request: LLMRequest) -> LLMResponse:
        """Synchronous generation (runs in executor)."""
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        
        # Move to model's device
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        prompt_tokens = inputs["input_ids"].shape[1]
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=request.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode only the new tokens
        generated_tokens = outputs[0][prompt_tokens:]
        completion_tokens = len(generated_tokens)
        
        response_text = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()
        
        # Determine finish reason
        finish_reason = FinishReason.STOP
        if completion_tokens >= request.max_tokens:
            finish_reason = FinishReason.LENGTH
        
        return LLMResponse(
            content=response_text,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    async def generate_stream(
        self, 
        request: LLMRequest
    ) -> AsyncGenerator[str, None]:
        """
        Stream tokens as they're generated.
        
        Note: Basic streaming implementation. For production,
        consider using TextIteratorStreamer from transformers.
        """
        if not self._loaded:
            await self.initialize()

        # For simplicity, we generate all at once and yield in chunks
        # A full implementation would use TextIteratorStreamer
        response = await self.generate(request)
        
        if isinstance(response, LLMError):
            yield f"[ERROR: {response.message}]"
            return
        
        # Simulate streaming by yielding word by word
        words = response.content.split()
        for word in words:
            yield word + " "
            await asyncio.sleep(0.02)  # Small delay for effect

    def _is_retryable(self, error: Exception) -> bool:
        """Determine if an error is retryable."""
        # Memory errors, CUDA errors might be retryable after cleanup
        retryable_types = (
            RuntimeError,
            MemoryError,
        )
        return isinstance(error, retryable_types)

    async def cleanup(self) -> None:
        """Clean up model resources."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self._loaded = False
        
        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("LLM handler cleaned up")


# Convenience function for simple usage
async def quick_generate(prompt: str, **kwargs) -> str:
    """Quick generation without managing handler lifecycle."""
    handler = LLMHandler()
    try:
        request = LLMRequest(
            messages=[Message(role="user", content=prompt)],
            **kwargs
        )
        response = await handler.generate(request)
        if isinstance(response, LLMError):
            return f"Error: {response.message}"
        return response.content
    finally:
        await handler.cleanup()
