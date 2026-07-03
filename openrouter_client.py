"""
OpenRouter API client for running model inference and evaluation.
Supports configurable model selection and API key management.
"""

import os
import json
import requests
from typing import Optional

# Default model for running student prompts
DEFAULT_RUN_MODEL = "openai/gpt-4o-mini"

# Default model for grading/evaluation
DEFAULT_EVALUATE_MODEL = "openai/gpt-4o-mini"

# Available models (curated list for the app)
AVAILABLE_MODELS = [
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "openai/gpt-3.5-turbo",
    "anthropic/claude-3.5-sonnet",
    "anthropic/claude-3-haiku",
    "google/gemini-pro",
    "google/gemini-2.0-flash-001",
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-7b-instruct",
    "deepseek/deepseek-chat",
]


class OpenRouterClient:
    """Client for interacting with the OpenRouter API."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the client.
        
        Args:
            api_key: OpenRouter API key. If None, reads from OPENROUTER_API_KEY env var.
        """
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key is required. Set it via the app's settings "
                "or the OPENROUTER_API_KEY environment variable."
            )
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://promptdoctor.app",  # Required by OpenRouter
            "X-Title": "Prompt Doctor",
        })

    def chat_completion(
        self,
        messages: list,
        model: str = DEFAULT_RUN_MODEL,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> dict:
        """
        Send a chat completion request to OpenRouter.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model identifier string.
            temperature: Sampling temperature (0-2).
            max_tokens: Maximum tokens in the response.
            
        Returns:
            The full API response as a dict.
        """
        url = f"{self.BASE_URL}/chat/completions"
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            response = self._session.post(url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            error_msg = f"OpenRouter API request failed: {str(e)}"
            if hasattr(e, "response") and e.response is not None:
                try:
                    detail = e.response.json()
                    error_msg += f" | Details: {json.dumps(detail)}"
                except (ValueError, json.JSONDecodeError):
                    error_msg += f" | Status: {e.response.status_code}, Body: {e.response.text[:500]}"
            return {"error": error_msg}
        except Exception as e:
            return {"error": f"Unexpected error: {str(e)}"}

    def get_text_response(
        self,
        messages: list,
        model: str = DEFAULT_RUN_MODEL,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """
        Convenience method to get just the text content of a response.
        
        Returns:
            The model's response text, or an error message string.
        """
        result = self.chat_completion(messages, model, temperature, max_tokens)
        
        if "error" in result:
            return f"[Error: {result['error']}]"
        
        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            return f"[Error: Could not parse response: {str(e)}]"

    def get_json_response(
        self,
        messages: list,
        model: str = DEFAULT_EVALUATE_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> dict:
        """
        Send a request and try to parse the response as JSON.
        Used for examiner/evaluation calls.
        
        Returns:
            Parsed JSON dict, or {"error": ...} dict on failure.
        """
        result = self.chat_completion(messages, model, temperature, max_tokens)
        
        if "error" in result:
            return {"error": result["error"]}
        
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            return {"error": f"Could not parse response: {str(e)}"}
        
        # Try to extract JSON from the response (handles markdown code blocks)
        content = content.strip()
        
        # Handle ```json ... ``` blocks
        if "```json" in content:
            start = content.index("```json") + 7
            end = content.index("```", start)
            content = content[start:end].strip()
        elif "```" in content:
            start = content.index("```") + 3
            end = content.index("```", start)
            content = content[start:end].strip()
        
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            # If JSON parsing fails, return the raw content wrapped in a dict
            return {
                "error": f"JSON parse error: {str(e)}",
                "raw_content": content
            }

    def list_models(self) -> list:
        """List available models from OpenRouter (for reference)."""
        url = f"{self.BASE_URL}/models"
        try:
            response = self._session.get(url, timeout=30)
            response.raise_for_status()
            return response.json().get("data", [])
        except Exception as e:
            return [{"error": str(e)}]