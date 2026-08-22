"""GAIA ToolUse Modules for AgentSquare framework.

Based on modules/tooluse_modules.py patterns.
"""

import re
import json
from typing import Any, Dict, List, Optional

try:
    from .gaia_tools import GAIAToolKit
    from .gaia_utils import llm_response
except ImportError:
    from gaia_tools import GAIAToolKit
    from gaia_utils import llm_response


# GAIA 工具池描述
GAIA_TOOL_POOL = """Available tools for GAIA benchmark tasks:

[1] web_search: Search the web for current information. Input: {"query": "search terms"}
[2] wikipedia_api: Get Wikipedia article content. Input: {"title": "Article Name"}
[3] youtube_transcript: Get YouTube video transcript. Input: {"video_id": "VIDEO_ID"}
[4] fetch_url: Fetch and parse webpage content. Input: <url_string>
[5] pdf_text: Extract text from PDF file. Input: {"path": "/path/to/file.pdf"}
[6] docx_text: Extract Word document (.docx) text. Input: {"path": "/path/to/file.docx"}
[7] pptx_text: Extract PowerPoint (.pptx) text. Input: {"path": "/path/to/file.pptx"}
[8] read_file: Read plain text file (txt/md/py/json). Input: {"path": "/path/to/file"}
[9] image_ocr: Extract text from images (png/jpg/gif). Input: /path/to/image.png
[10] table_preview: Read CSV/Excel file data. Input: {"path": "/path/to/file.csv"}
[11] audio_transcribe: Transcribe audio files (mp3/wav/m4a). Input: {"path": "/path/to/file.mp3"}
[12] calculator: Perform mathematical calculations. Input: <math_expression>
[13] python: Execute Python code for complex operations. Input: {"code": "python_code"}
[14] semantic_scholar: Search academic papers. Input: {"query": "paper topic"}
[15] pubchem_search: Search chemical compounds. Input: {"query": "compound name"}
[16] wayback_machine: Get historical webpage snapshot. Input: {"url": "url", "timestamp": "YYYYMMDD"}
"""


class TooluseBase:
    """Base class for GAIA tool use modules."""

    def __init__(self, llms_type: List[str]):
        self.llm_type = llms_type[0] if llms_type else "deepseek-chat"
        self.current_task = ""  # 保存当前任务描述

    def set_task_context(self, task_description: str):
        """Set the current task context for tool selection."""
        self.current_task = task_description

    def format_prompt(self, tool_pool: str, tool_instruction: str, feedback: str) -> str:
        """Format prompt for tool selection."""
        # 如果没有当前任务上下文，返回 None 让 Reasoning 模块处理
        if not self.current_task:
            return ""

        return f"""You are a tool selection assistant for GAIA benchmark tasks.

CURRENT TASK:
{self.current_task[:4000]}

AVAILABLE TOOLS:
{tool_pool}

PREVIOUS TOOL OUTPUT:
{feedback[:1000] if feedback else 'None yet'}

Based on the current task and previous outputs, select the most appropriate tool to use next.
If the task is already complete or needs a final answer, output: "NO_TOOL_NEEDED"

Output format:
TOOL: <tool_name>
INPUT: <tool_input>

Your selection:"""

    def __call__(
        self,
        task_type: str,
        tool_instruction: str,
        feedback_previous_tools: str = "",
    ) -> Optional[str]:
        """Execute tool based on instruction."""
        raise NotImplementedError("Subclasses must implement __call__")


class TooluseIO(TooluseBase):
    """Simple input-output tool selection - directly select from full pool."""

    def __call__(
        self,
        task_type: str,
        tool_instruction: str,
        feedback_previous_tools: str = "",
    ) -> Optional[str]:
        # 如果没有任务上下文，返回 None 让 Reasoning 直接处理
        if not self.current_task:
            return None

        prompt = self.format_prompt(GAIA_TOOL_POOL, tool_instruction, feedback_previous_tools)
        if not prompt:
            return None

        response = llm_response(prompt=prompt, model=self.llm_type, temperature=0.0, max_tokens=300)

        # 如果响应表示不需要工具，返回 None
        if response and "NO_TOOL_NEEDED" in response.upper():
            return None

        return response


class TooluseFormer(TooluseBase):
    """Tool selection with voting - generate multiple candidates and vote for best."""

    def __call__(
        self,
        task_type: str,
        tool_instruction: str,
        feedback_previous_tools: str = "",
    ) -> Optional[str]:
        # 如果没有任务上下文，返回 None
        if not self.current_task:
            return None

        prompt = self.format_prompt(GAIA_TOOL_POOL, tool_instruction, feedback_previous_tools)
        if not prompt:
            return None

        # Generate 3 candidate tool selections
        candidates = []
        for _ in range(3):
            response = llm_response(prompt=prompt, model=self.llm_type, temperature=0.0, max_tokens=300)
            if response and "NO_TOOL_NEEDED" not in response.upper():
                candidates.append(response)

        if not candidates:
            return None

        if len(candidates) == 1:
            return candidates[0]

        # Vote for best candidate
        return self._get_votes(self.current_task, candidates)

    def _get_votes(self, tool_instruction: str, candidates: List[str]) -> str:
        """Vote for the best tool selection."""
        vote_prompt = f"""Given the task: {tool_instruction[:500]}

And several tool selection answers:
"""
        for i, c in enumerate(candidates, 1):
            vote_prompt += f"\nAnswer {i}:\n{c[:300]}\n"

        vote_prompt += """
Which answer is most appropriate for the task?
Output: "The best answer is X" where X is the answer number (1, 2, or 3)."""

        vote_response = llm_response(prompt=vote_prompt, model=self.llm_type, temperature=0.0, max_tokens=50)

        # Parse vote
        if vote_response:
            match = re.search(r"best answer is (\d)", vote_response, re.IGNORECASE)
            if match:
                idx = int(match.group(1)) - 1
                if 0 <= idx < len(candidates):
                    return candidates[idx]

        # Fallback to first candidate
        return candidates[0]


class TooluseAnyTool(TooluseBase):
    """Category-based tool selection - first select category, then tool."""

    TOOL_CATEGORIES = {
        "web_info": {
            "name": "Web Information",
            "description": "Search and fetch web content",
            "tools": ["web_search", "fetch_url", "wayback_machine"]
        },
        "knowledge": {
            "name": "Knowledge Base",
            "description": "Access structured knowledge",
            "tools": ["wikipedia_api", "semantic_scholar", "pubchem_search"]
        },
        "file_process": {
            "name": "File Processing",
            "description": "Read and process files",
            "tools": ["pdf_text", "read_file"]
        },
        "computation": {
            "name": "Computation",
            "description": "Mathematical and code execution",
            "tools": ["calculator", "python"]
        },
        "media": {
            "name": "Media Content",
            "description": "Process media content",
            "tools": ["youtube_transcript"]
        }
    }

    def __call__(
        self,
        task_type: str,
        tool_instruction: str,
        feedback_previous_tools: str = "",
    ) -> Optional[str]:
        # 如果没有任务上下文，返回 None
        if not self.current_task:
            return None

        # Step 1: Select category based on current task
        category_prompt = f"""Available tool categories:
{json.dumps(self.TOOL_CATEGORIES, indent=2)}

Current task:
{self.current_task[:800]}

Which category of tools is most appropriate for this task?
Output the category key (web_info, knowledge, file_process, computation, or media):"""

        category_response = llm_response(prompt=category_prompt, model=self.llm_type, temperature=0.0, max_tokens=50)

        # Parse category
        selected_category = "web_info"  # default
        if category_response:
            for cat_key in self.TOOL_CATEGORIES.keys():
                if cat_key in category_response.lower():
                    selected_category = cat_key
                    break

        # Step 2: Select tool from category
        category_tools = self.TOOL_CATEGORIES[selected_category]["tools"]
        tool_descriptions = "\n".join([
            line for line in GAIA_TOOL_POOL.split("\n")
            if any(tool in line.lower() for tool in category_tools)
        ])

        prompt = self.format_prompt(tool_descriptions, tool_instruction, feedback_previous_tools)
        if not prompt:
            return None

        response = llm_response(prompt=prompt, model=self.llm_type, temperature=0.0, max_tokens=300)

        if response and "NO_TOOL_NEEDED" in response.upper():
            return None

        return response
