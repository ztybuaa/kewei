"""
Utility functions for GAIA AgentSquare search framework.
"""
import os
import json
import requests
from pathlib import Path
from typing import Optional, List, Dict, Any
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential
from dotenv import load_dotenv

# 搜索代码位于 search/gaia，评测配置与密钥模板位于 tasks/gaia。
SEARCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = SEARCH_DIR.parents[1]
GAIA_TASK_DIR = REPO_ROOT / "tasks" / "gaia"
_gaia_env = GAIA_TASK_DIR / ".env"
if _gaia_env.exists():
    load_dotenv(dotenv_path=_gaia_env)


def get_llm_client():
    """Get LLM client based on available API keys."""
    # Try DeepSeek first (explicit DEEPSEEK_API_KEY)
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    if deepseek_key:
        return OpenAI(
            api_key=deepseek_key,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        ), "deepseek-chat"

    # Check for OpenAI key
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        # Check if using DeepSeek via OPENAI_BASE_URL
        base_url = os.environ.get("OPENAI_BASE_URL")
        if base_url and "deepseek" in base_url.lower():
            # Using DeepSeek through OpenAI-compatible API
            return OpenAI(
                api_key=openai_key,
                base_url=base_url
            ), "deepseek-chat"
        else:
            # Standard OpenAI
            return OpenAI(api_key=openai_key), "gpt-4o-mini"

    raise ValueError("No API key found. Set DEEPSEEK_API_KEY or OPENAI_API_KEY")


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def llm_response(
    prompt: str,
    model: str = None,
    temperature: float = 0.1,
    max_tokens: int = 2000,
    stop_strs: Optional[List[str]] = None,
    n: int = 1,
    json_mode: bool = False
) -> str:
    """
    Get response from LLM.

    Args:
        prompt: The prompt string or list of messages
        model: Model name (optional, will use default)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        stop_strs: Stop strings
        n: Number of completions
        json_mode: Whether to use JSON response format

    Returns:
        Response string or list of strings if n > 1
    """
    client, default_model = get_llm_client()
    model = model or default_model

    # Build messages
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = prompt

    # Check if using DeepSeek (doesn't support response_format or n > 1)
    is_deepseek = "deepseek" in model.lower() if model else bool(os.environ.get("DEEPSEEK_API_KEY"))

    # Build request kwargs
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": 1 if is_deepseek else n,  # DeepSeek only supports n=1
    }

    if stop_strs:
        kwargs["stop"] = stop_strs

    if json_mode:
        if is_deepseek:
            # DeepSeek doesn't support response_format, add instruction to prompt instead
            if kwargs["messages"] and kwargs["messages"][-1]["role"] == "user":
                kwargs["messages"] = kwargs["messages"].copy()
                kwargs["messages"][-1] = {
                    "role": "user",
                    "content": kwargs["messages"][-1]["content"] + "\n\nRespond with valid JSON only."
                }
        else:
            # OpenAI supports response_format
            kwargs["response_format"] = {"type": "json_object"}

    def clean_json_response(text):
        """Clean JSON response from markdown code blocks."""
        import re
        text = text.strip()
        if text.startswith("```"):
            # Extract content between code blocks
            match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            if match:
                text = match.group(1).strip()
        return text

    # Handle n > 1 for DeepSeek by calling multiple times
    if n > 1 and is_deepseek:
        results = []
        for _ in range(n):
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content.strip()
            if json_mode:
                content = clean_json_response(content)
            results.append(content)
        return results

    # Normal call
    response = client.chat.completions.create(**kwargs)

    if n > 1:
        results = [choice.message.content.strip() for choice in response.choices]
        if json_mode:
            results = [clean_json_response(r) for r in results]
        return results

    result = response.choices[0].message.content.strip()
    if json_mode and is_deepseek:
        result = clean_json_response(result)
    return result


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def llm_json_response(
    messages: List[Dict[str, str]],
    model: str = None,
    temperature: float = 0.8
) -> Dict:
    """
    Get JSON response from LLM.

    Args:
        messages: List of message dicts
        model: Model name
        temperature: Sampling temperature

    Returns:
        Parsed JSON dict
    """
    client, default_model = get_llm_client()
    model = model or default_model

    # Check if using DeepSeek (doesn't support response_format)
    is_deepseek = "deepseek" in model.lower() if model else bool(os.environ.get("DEEPSEEK_API_KEY"))

    # Add JSON instruction to the last user message for DeepSeek
    if is_deepseek:
        # Modify the last message to request JSON output
        messages = messages.copy()
        if messages and messages[-1]["role"] == "user":
            messages[-1] = {
                "role": "user",
                "content": messages[-1]["content"] + "\n\nIMPORTANT: Your response MUST be valid JSON only. No other text."
            }

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=4000
        )
    else:
        # OpenAI supports response_format
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"}
        )

    content = response.choices[0].message.content.strip()

    # Try to extract JSON from response (handle markdown code blocks)
    if content.startswith("```"):
        # Extract content between code blocks
        import re
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
        if match:
            content = match.group(1).strip()

    return json.loads(content)


def save_json(data: Any, filepath: str) -> None:
    """Save data to JSON file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(filepath: str) -> Any:
    """Load data from JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(data: Dict, filepath: str) -> None:
    """Append data to JSONL file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
