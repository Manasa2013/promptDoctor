"""
Runner module: executes a student's prompt against a sample input using OpenRouter.
Combines the student's prompt with the sample input to produce a model response.
"""

from openrouter_client import OpenRouterClient


def run_prompt(
    client: OpenRouterClient,
    student_prompt: str,
    sample_input: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> dict:
    """
    Execute a student's prompt against a sample input.
    
    The student's prompt becomes the system message, and the sample input
    is sent as the user message. This simulates the student's prompt being
    used in a real interaction.
    
    Args:
        client: OpenRouterClient instance.
        student_prompt: The student's crafted prompt (used as system message).
        sample_input: The input/question to respond to (used as user message).
        model: Model to use for running the prompt.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in the response.
        
    Returns:
        Dict with:
            - "success": bool
            - "model_output": str (the model's response)
            - "usage": dict or None (token usage info)
            - "error": str or None
    """
    messages = [
        {
            "role": "system",
            "content": student_prompt
        },
        {
            "role": "user",
            "content": sample_input
        }
    ]
    
    result = client.chat_completion(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    
    if "error" in result:
        return {
            "success": False,
            "model_output": "",
            "usage": None,
            "error": result["error"],
        }
    
    try:
        model_output = result["choices"][0]["message"]["content"]
        usage = result.get("usage", None)
        return {
            "success": True,
            "model_output": model_output,
            "usage": usage,
            "error": None,
        }
    except (KeyError, IndexError, TypeError) as e:
        return {
            "success": False,
            "model_output": "",
            "usage": None,
            "error": f"Failed to parse model output: {str(e)}",
        }


def run_with_messages(
    client: OpenRouterClient,
    messages: list,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> dict:
    """
    Execute a custom message list directly.
    
    Args:
        client: OpenRouterClient instance.
        messages: List of message dicts (typically system + user).
        model: Model to use.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens.
        
    Returns:
        Dict with same structure as run_prompt().
    """
    result = client.chat_completion(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    
    if "error" in result:
        return {
            "success": False,
            "model_output": "",
            "usage": None,
            "error": result["error"],
        }
    
    try:
        model_output = result["choices"][0]["message"]["content"]
        usage = result.get("usage", None)
        return {
            "success": True,
            "model_output": model_output,
            "usage": usage,
            "error": None,
        }
    except (KeyError, IndexError, TypeError) as e:
        return {
            "success": False,
            "model_output": "",
            "usage": None,
            "error": f"Failed to parse model output: {str(e)}",
        }