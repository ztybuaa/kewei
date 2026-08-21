"""GAIA Reasoning Modules for AgentSquare framework.

These modules implement different reasoning strategies for GAIA benchmark tasks.
"""

import re
from collections import Counter
from typing import List, Optional

try:
    from .gaia_utils import llm_response
except ImportError:
    from gaia_utils import llm_response


class ReasoningBase:
    """Base class for GAIA reasoning modules."""

    def __init__(self, profile_type_prompt: str, memory, llms_type: List[str]):
        self.profile_type_prompt = profile_type_prompt
        self.memory = memory
        self.llm_type = llms_type[0] if llms_type else "deepseek-chat"

    def _build_gaia_prompt(self, task_description: str, strategy: str = 'cot') -> str:
        """Build GAIA-specific prompt with tool information.

        Used by evolved reasoning modules.
        NOTE: task_description already contains tool info from gaia_env, so we keep this minimal.
        """
        base_prompt = """You are an expert AI agent solving GAIA benchmark questions.

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name>
  INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

CRITICAL RULES:
1. Start your response directly with TOOL: or FINAL ANSWER:
2. DO NOT give FINAL ANSWER until you have VERIFIED the information
3. If search returns empty/unhelpful, TRY DIFFERENT KEYWORDS

"""
        if strategy == 'cot':
            base_prompt += "Think step by step, then output your action (starting with TOOL: or FINAL ANSWER:):\n\n"
        else:
            base_prompt += "Output your action (starting with TOOL: or FINAL ANSWER:):\n\n"

        return base_prompt + task_description

    def process_task_description(self, task_description: str):
        """Process task description and retrieve memory if available."""
        if self.memory is not None:
            try:
                self.memory_cache = self.memory(task_description)
            except Exception as e:
                print(f"[Memory Warning] Failed to retrieve memory: {e}")
                self.memory_cache = ""
        else:
            self.memory_cache = ""

        return task_description

    def _safe_llm_call(self, prompt: str, temperature: float = 0.1,
                        max_tokens: int = 4000, n: int = 1) -> str:
        """Make a safe LLM call with fallback for empty responses.

        If the response is empty, tries once more with a simpler prompt.
        """
        response = llm_response(
            prompt=prompt,
            model=self.llm_type,
            temperature=temperature,
            max_tokens=max_tokens,
            n=n,
        )

        # Handle list response (from n>1 calls)
        if isinstance(response, list):
            # Filter non-empty responses
            non_empty = [r for r in response if r and r.strip()]
            if non_empty:
                return non_empty  # Return as list for TOT/COTSC
            # All empty - try single call as fallback
            response = llm_response(
                prompt=prompt,
                model=self.llm_type,
                temperature=min(temperature + 0.2, 0.8),
                max_tokens=max_tokens,
                n=1,
            )
            return [response] if response else []

        # Handle single string response
        if response and response.strip():
            return response.strip()

        # Fallback: simplify the prompt and retry
        print(f"[Reasoning Warning] Empty LLM response, trying simplified prompt...")
        # Extract just the core question from task_description
        simplified = self._simplify_prompt(prompt)
        if simplified != prompt:
            response = llm_response(
                prompt=simplified,
                model=self.llm_type,
                temperature=min(temperature + 0.2, 0.8),
                max_tokens=max_tokens,
                n=1,
            )
            if response and response.strip():
                return response.strip()

        return ""

    def _simplify_prompt(self, prompt: str) -> str:
        """Simplify a prompt by reducing its size if it's too long."""
        # If prompt is very long (>15k chars), truncate the middle
        if len(prompt) > 15000:
            # Keep first 5000 and last 5000 chars
            return prompt[:5000] + "\n\n...[truncated for brevity]...\n\n" + prompt[-5000:]
        return prompt

    def __call__(self, task_description: str, feedback: str = "") -> str:
        raise NotImplementedError("Subclasses must implement __call__")


class ReasoningIO(ReasoningBase):
    """Direct input-output reasoning without chain-of-thought."""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        task_description = self.process_task_description(task_description)

        # Simplified prompt - task_description already contains tool info
        prompt = f"""You are an expert AI agent solving GAIA benchmark questions.

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name>
  INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

RULES:
1. Start your response directly with TOOL: or FINAL ANSWER:
2. DO NOT give FINAL ANSWER until you have VERIFIED the information
3. If search fails, TRY DIFFERENT KEYWORDS
4. Never use non-existent tools like 'search', 'browse'

{self.memory_cache}
{task_description}

Your action (starting with TOOL: or FINAL ANSWER:):"""

        return self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000)


class ReasoningCOT(ReasoningBase):
    """Chain-of-Thought reasoning."""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        task_description = self.process_task_description(task_description)

        # Build a simplified prompt - avoid duplicating tool info from task_description
        prompt = f"""You are an expert AI agent solving GAIA benchmark questions.

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name>
  INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

RULES:
1. Start your response directly with TOOL: or FINAL ANSWER:
2. For .docx use docx_text; for .pptx use pptx_text; for .mp3/.wav use audio_transcribe
3. DO NOT give FINAL ANSWER until you have VERIFIED the information
4. If search returns empty/unhelpful results, TRY DIFFERENT KEYWORDS

{self.memory_cache}
{task_description}

Think step by step, then output your action (starting with TOOL: or FINAL ANSWER:):"""

        return self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000)


class ReasoningCOTSC(ReasoningBase):
    """Chain-of-Thought with Self-Consistency (majority voting)."""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        task_description = self.process_task_description(task_description)

        # Simplified prompt - task_description already contains tool info
        prompt = f"""You are an expert AI agent solving GAIA benchmark questions.

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name>
  INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

RULES:
1. Start your response directly with TOOL: or FINAL ANSWER:
2. DO NOT give FINAL ANSWER until you have VERIFIED the information
3. If search fails, TRY DIFFERENT KEYWORDS

{self.memory_cache}
{task_description}

Think step by step and output your action (starting with TOOL: or FINAL ANSWER:):"""

        # Generate multiple responses for consistency voting
        responses = self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000, n=3)

        if isinstance(responses, list):
            # Filter out empty responses
            responses = [r for r in responses if r and r.strip()]
            if responses:
                counter = Counter(responses)
                return counter.most_common(1)[0][0].strip()
            return ""

        return responses.strip() if responses else ""


class ReasoningTOT(ReasoningBase):
    """Tree-of-Thought reasoning with voting."""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        task_description = self.process_task_description(task_description)

        # Simplified prompt - task_description already contains tool info
        prompt = f"""You are an expert AI agent solving GAIA benchmark questions.

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name>
  INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

RULES:
1. Start your response directly with TOOL: or FINAL ANSWER:
2. DO NOT give FINAL ANSWER until you have VERIFIED the information
3. Think of multiple approaches and choose the best one

{self.memory_cache}
{task_description}

Consider multiple approaches and choose the best action (starting with TOOL: or FINAL ANSWER:):"""

        # Generate candidate responses using safe call
        responses = self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000, n=3)

        if not isinstance(responses, list):
            return responses.strip() if responses else ""

        # Filter out empty responses
        responses = [r for r in responses if r and r.strip()]
        if not responses:
            # Fallback: try single call
            return self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000, n=1)

        if len(responses) == 1:
            return responses[0].strip()

        # Vote for the best response
        return self._get_votes(task_description, responses)

    def _get_votes(self, task_description: str, candidates: List[str]) -> str:
        """Vote for the best candidate response."""
        if len(candidates) == 1:
            return candidates[0].strip()

        vote_prompt = f"""Given the task and several candidate actions, choose the best one.

Task:
{task_description[:2000]}

Candidates:
"""
        for i, c in enumerate(candidates, 1):
            vote_prompt += f"\nCandidate {i}:\n{c[:500]}\n"

        vote_prompt += "\nWhich candidate is best? Output: The best candidate is <number>"

        vote_outputs = llm_response(
            prompt=vote_prompt,
            model=self.llm_type,
            temperature=0.0,
            max_tokens=50,
            n=3,
        )

        if not isinstance(vote_outputs, list):
            vote_outputs = [vote_outputs]

        # Count votes
        votes = [0] * len(candidates)
        for vote in vote_outputs:
            match = re.search(r"(\d+)", vote or "")
            if match:
                idx = int(match.group(1)) - 1
                if 0 <= idx < len(candidates):
                    votes[idx] += 1

        # Return the candidate with most votes
        best_idx = votes.index(max(votes))
        return candidates[best_idx].strip()


class ReasoningReAct(ReasoningBase):
    """ReAct-style reasoning with explicit thought/action format."""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        task_description = self.process_task_description(task_description)

        # Simplified prompt - task_description already contains tool info
        prompt = f"""You are an expert AI agent solving GAIA benchmark questions.

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name>
  INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

EXAMPLES:
TOOL: web_search
INPUT: {{"query": "July 2 1959 USDA standards"}}

TOOL: python
INPUT: {{"code": "import json\\nwith open('file.json') as f:\\n    print(len(json.load(f)))"}}

FINAL ANSWER: 42

CRITICAL RULES:
1. Start response with TOOL: or FINAL ANSWER: directly
2. Do NOT add explanations before the action
3. Only give FINAL ANSWER when you have solid evidence
4. If search fails, TRY DIFFERENT KEYWORDS

WHEN TOOLS FAIL:
- fetch_url fails? Use wayback_machine or search elsewhere
- web_search fails? Try different keywords

{self.memory_cache}
{task_description}

Your action (starting with TOOL: or FINAL ANSWER:):"""

        return self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000)


class ReasoningSelfRefine(ReasoningBase):
    """Self-refine reasoning with error correction."""

    TOOL_PROMPT = """You are an expert AI agent solving GAIA benchmark questions.

AVAILABLE TOOLS (use ONLY these - others don't exist):
1. web_search - Search the web. INPUT: {"query": "search terms"}
2. wikipedia_api - Get Wikipedia article. INPUT: {"title": "Article Name"}
3. youtube_transcript - Get video transcript. INPUT: {"video_id": "VIDEO_ID"}
4. fetch_url - Fetch webpage content. INPUT: <url>
5. pdf_text - Extract PDF text. INPUT: {"path": "/path/to/file.pdf"}
6. docx_text - Extract Word document (.docx). INPUT: {"path": "/path/to/file.docx"}
7. pptx_text - Extract PowerPoint (.pptx). INPUT: {"path": "/path/to/file.pptx"}
8. read_file - Read plain text files (txt/md/py/json). INPUT: {"path": "/path/to/file"}
9. image_ocr - Extract text from images (png/jpg/gif). INPUT: /path/to/image.png
10. table_preview - Read CSV/Excel files. INPUT: {"path": "/path/to/file.csv"}
11. audio_transcribe - Transcribe audio (mp3/wav/m4a). INPUT: {"path": "/path/to/file.mp3"}
12. calculator - Math calculation. INPUT: <expression>
13. python - Run Python code. INPUT: {"code": "your_code"}
14. wayback_machine - Get historical webpage. INPUT: {"url": "page_url"}

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name>
  INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

CRITICAL RULES:
1. Start your response directly with TOOL: or FINAL ANSWER:
2. DO NOT give FINAL ANSWER until you have VERIFIED the information
3. If search returns empty/unhelpful, TRY DIFFERENT KEYWORDS
4. NEVER guess - keep searching if unsure"""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        task_description = self.process_task_description(task_description)

        prompt = f"""{self.TOOL_PROMPT}

{self.memory_cache}
{task_description}

Think step by step, then output your action (starting with TOOL: or FINAL ANSWER:):"""

        response = self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000)

        if not response:
            return ""

        # Refine the response if needed
        return self._refine(response.strip())

    def _refine(self, action: str) -> str:
        """Refine the action to ensure correct format."""
        # Check if already in correct format
        if action.startswith("TOOL:") or action.startswith("FINAL ANSWER:"):
            return action

        # Try to extract TOOL: or FINAL ANSWER: from the response
        tool_match = re.search(r'(TOOL:\s*\S+.*?)(?=TOOL:|FINAL ANSWER:|$)', action, re.DOTALL | re.IGNORECASE)
        final_match = re.search(r'(FINAL ANSWER:\s*.+?)(?=TOOL:|$)', action, re.DOTALL | re.IGNORECASE)

        if tool_match:
            return tool_match.group(1).strip()
        if final_match:
            return final_match.group(1).strip()

        # If no match, ask LLM to reformat
        refine_prompt = f"""Convert this response into the correct format.

Response: {action[:1500]}

OUTPUT FORMAT:
- For tool use: TOOL: <name> followed by INPUT: <input>
- For final answer: FINAL ANSWER: <answer>

Output the corrected action (start with TOOL: or FINAL ANSWER:):"""

        refined = llm_response(
            prompt=refine_prompt,
            model=self.llm_type,
            temperature=0.0,
            max_tokens=500,
        )

        return refined.strip() if refined else action


class ReasoningDILU(ReasoningBase):
    """DILU-style reasoning with expert system prompt."""

    SYSTEM_PROMPT = """You are an expert AI agent specialized in solving GAIA benchmark questions.

AVAILABLE TOOLS (use ONLY these - others don't exist):
1. web_search - Search the web. INPUT: {"query": "search terms"}
2. wikipedia_api - Get Wikipedia article. INPUT: {"title": "Article Name"}
3. youtube_transcript - Get video transcript. INPUT: {"video_id": "VIDEO_ID"}
4. fetch_url - Fetch webpage content. INPUT: <url>
5. pdf_text - Extract PDF text. INPUT: {"path": "/path/to/file.pdf"}
6. docx_text - Extract Word document (.docx). INPUT: {"path": "/path/to/file.docx"}
7. pptx_text - Extract PowerPoint (.pptx). INPUT: {"path": "/path/to/file.pptx"}
8. read_file - Read plain text files. INPUT: {"path": "/path/to/file"}
9. image_ocr - Extract text from images. INPUT: /path/to/image.png
10. table_preview - Read CSV/Excel files. INPUT: {"path": "/path/to/file.csv"}
11. audio_transcribe - Transcribe audio. INPUT: {"path": "/path/to/file.mp3"}
12. calculator - Math calculation. INPUT: <expression>
13. python - Run Python code. INPUT: {"code": "your_code"}
14. wayback_machine - Get historical webpage. INPUT: {"url": "page_url"}

OUTPUT FORMAT (follow EXACTLY):
- To use a tool: TOOL: <tool_name> followed by INPUT: <json_or_value>
- To give final answer: FINAL ANSWER: <concise_answer>

CRITICAL: Start your response directly with TOOL: or FINAL ANSWER:"""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        task_description = self.process_task_description(task_description)

        # Use string prompt instead of chat format for better compatibility
        prompt = f"""{self.SYSTEM_PROMPT}

{self.memory_cache}
{task_description}

Your action (start with TOOL: or FINAL ANSWER:):"""

        return self._safe_llm_call(prompt, temperature=0.0, max_tokens=4000)






























