"""GAIA Utility functions for AgentSquare framework.

Provides LLM response function and other utilities.
"""

import os
from pathlib import Path
from typing import List, Optional, Union
from dotenv import load_dotenv

# Load the GAIA-local environment file independent of the caller's cwd.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


def llm_response(
    prompt: Union[str, List[dict]],
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    max_tokens: int = 500,
    n: int = 1,
    stop_strs: Optional[List[str]] = None,
    max_retries: int = 3,
) -> Union[str, List[str]]:
    """Get response from LLM with retry logic.

    Args:
        prompt: Either a string prompt or a list of message dicts
        model: Model name (default: deepseek-chat)
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        n: Number of completions to generate
        stop_strs: Stop sequences
        max_retries: Maximum number of retries on failure or empty response

    Returns:
        Response string or list of strings if n > 1
    """
    import time

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Please install openai: pip install openai")

    # Get API configuration from environment
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL")

    if not api_key:
        raise ValueError("No API key found. Set DEEPSEEK_API_KEY or OPENAI_API_KEY environment variable.")

    # Default base URL for DeepSeek
    if not base_url and "deepseek" in model.lower():
        base_url = "https://api.deepseek.com"

    # Build messages
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = prompt

    # Check if using DeepSeek (doesn't support n > 1)
    is_deepseek = "deepseek" in model.lower() or (base_url and "deepseek" in base_url.lower())

    client = OpenAI(api_key=api_key, base_url=base_url)

    def _do_single_call(client_obj, msgs, temp, max_tok, stop):
        """Execute a single LLM API call."""
        return client_obj.chat.completions.create(
            model=model,
            messages=msgs,
            temperature=temp,
            max_tokens=max_tok,
            n=1,
            stop=stop,
        )

    for attempt in range(max_retries):
        try:
            if n == 1 or not is_deepseek:
                # Normal call
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n if not is_deepseek else 1,
                    stop=stop_strs,
                )

                if n == 1:
                    content = response.choices[0].message.content or ""
                    if not content:
                        if attempt < max_retries - 1:
                            wait = 2 ** attempt
                            print(f"[LLM Warning] Empty response (attempt {attempt+1}/{max_retries}). "
                                  f"Prompt length: {len(str(messages))} chars. Retrying in {wait}s...")
                            time.sleep(wait)
                            temperature = min(temperature + 0.1, 0.8)
                            continue
                        else:
                            print(f"[LLM Warning] Empty response after {max_retries} attempts. "
                                  f"Prompt length: {len(str(messages))} chars.")
                    return content
                else:
                    return [choice.message.content or "" for choice in response.choices]
            else:
                # DeepSeek with n > 1: simulate by calling multiple times
                results = []
                for i in range(n):
                    response = _do_single_call(client, messages, temperature, max_tokens, stop_strs)
                    content = response.choices[0].message.content or ""
                    results.append(content)

                # Retry if all results are empty
                if all(not r for r in results):
                    if attempt < max_retries - 1:
                        wait = 2 ** attempt
                        print(f"[LLM Warning] All {n} responses empty (attempt {attempt+1}/{max_retries}). "
                              f"Retrying in {wait}s...")
                        time.sleep(wait)
                        temperature = min(temperature + 0.1, 0.8)
                        continue

                return results

        except Exception as e:
            import traceback
            print(f"[LLM Error] Attempt {attempt+1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                wait = min(2 ** (attempt + 1), 16)  # Cap at 16s
                print(f"[LLM] Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"[LLM Traceback] {traceback.format_exc()}")
                raise RuntimeError(f"LLM request failed after {max_retries} attempts") from e

    raise RuntimeError(f"LLM request did not produce a response after {max_retries} attempts")


def get_price():
    """Get token usage statistics (placeholder for compatibility)."""
    return 0, 0, 0
