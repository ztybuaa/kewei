"""GAIA Environment for AgentSquare framework.

This class wraps a GAIA benchmark question into an environment that follows
the AgentSquare workflow interface.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


class GAIAEnv:
    """Environment wrapper for GAIA benchmark questions."""

    def __init__(
        self,
        question: str,
        attachments_context: str = "",
        ground_truth: str = "",
        toolkit: Any = None,
        max_steps: int = 20,
        few_shot_examples: str = "",
    ):
        """Initialize GAIA environment.

        Args:
            question: The GAIA question text
            attachments_context: Context about attached files
            ground_truth: The correct answer (for evaluation)
            toolkit: GAIAToolKit instance for tool execution
            max_steps: Maximum number of steps allowed
            few_shot_examples: Few-shot examples for prompting
        """
        self.question = question
        self.attachments_context = attachments_context
        self.ground_truth = ground_truth
        self.toolkit = toolkit

        # Workflow interface attributes
        self.max_step_number = max_steps
        self.max_step_number_plan = max_steps
        self.task_type = "gaia"

        # Build initial task description
        self.init_prompt = self._build_init_prompt(few_shot_examples)
        self.prompt = ""
        self.task_description = self.init_prompt

        # Tool use interface
        self.tool_instruction = self._build_tool_instruction()
        self.feedback_previous_tools = ""

        # Memory
        self.memory_pool: List[str] = []
        self.trajectory: List[Dict] = []

        # State
        self.current_answer = ""
        self.done = False

    def _build_init_prompt(self, few_shot_examples: str) -> str:
        """Build the initial prompt for the task."""
        prompt = """You are solving a GAIA benchmark question. Use tools when needed.

AVAILABLE TOOLS (use ONLY these - other tools do NOT exist):
1. web_search - Search the web. INPUT: {"query": "search terms"}
2. wikipedia_api - Get Wikipedia article. INPUT: {"title": "Article Name"}
3. youtube_transcript - Get video transcript. INPUT: {"video_id": "VIDEO_ID"}
4. fetch_url - Fetch webpage content. INPUT: <url>
5. pdf_text - Extract PDF text. INPUT: {"path": "/path/to/file.pdf"}
6. docx_text - Extract Word document (.docx) text. INPUT: {"path": "/path/to/file.docx"}
7. pptx_text - Extract PowerPoint (.pptx) text. INPUT: {"path": "/path/to/file.pptx"}
8. read_file - Read plain text file (txt/md/py/json). INPUT: {"path": "/path/to/file"}
9. image_ocr - Extract text from images (png/jpg/gif). INPUT: /path/to/image.png
10. table_preview - Read CSV/Excel files. INPUT: {"path": "/path/to/file.csv"}
11. audio_transcribe - Transcribe audio (mp3/wav/m4a). INPUT: {"path": "/path/to/file.mp3"}
12. calculator - Math calculation. INPUT: <expression>
13. python - Run Python code. INPUT: {"code": "your_code"}
14. semantic_scholar - Search academic papers. INPUT: {"query": "paper topic"}
15. pubchem_search - Search chemicals. INPUT: {"query": "compound name"}
16. wayback_machine - Get historical webpage. INPUT: {"url": "webpage_url"}

IMPORTANT RULES:
1. To use a tool: TOOL: <tool_name> followed by INPUT: <input>
2. To give final answer: FINAL ANSWER: <answer>
3. ONLY use tools from the list above. Tools like "SEARCH", "arXivSearch", "browse", "open_page" DO NOT EXIST.
4. Think step by step, use tools to gather information
5. Do NOT fabricate facts - only use information from tool outputs

WHEN TOOLS FAIL - DON'T GIVE UP, TRY ALTERNATIVES:
- fetch_url fails (403/404)? Use wayback_machine OR search for same content on other sites
- web_search returns nothing? Try DIFFERENT KEYWORDS (synonyms, more/less specific)
- Think like a human researcher - there's ALWAYS another way to find information

ANSWER FORMAT - Read the question carefully:
- If question asks "which WORD" → answer must be a WORD (not URL/ID)
- If question asks "which NUMBER" → answer must be a NUMBER
- If question asks "which PERSON" → answer must be a NAME
- For multi-step questions: complete ALL steps before giving final answer

"""
        if few_shot_examples:
            prompt += f"Examples:\n{few_shot_examples}\n\n"

        prompt += f"Question:\n{self.question}\n"

        if self.attachments_context:
            prompt += f"\nAttached data:\n{self.attachments_context}\n"

        prompt += "\nYour action (TOOL: ... INPUT: ... OR FINAL ANSWER: ...):\n"

        return prompt

    def _build_tool_instruction(self) -> str:
        """Build tool usage instructions."""
        return """Available tools:
- web_search: {query: string, num?: int} -> search results with snippets
- wikipedia_api: {title: string} -> Wikipedia article content
- youtube_transcript: {video_id: string} -> video transcript
- wayback_machine: {url: string, timestamp?: string} -> historical webpage
- semantic_scholar: {query?: string, paper_id?: string} -> academic papers
- pubchem_search: {query?: string, cid?: int} -> chemical compounds
- fetch_url: string url -> webpage content
- pdf_text: {path: string} -> PDF text content
- read_file: {path: string} -> file content
- calculator: string expression -> calculation result
- python: string code -> execute Python code (use requests for HTTP)

To use a tool: TOOL: <name> followed by INPUT: <json or string>
"""

    def step(self, action: List) -> Tuple[str, float, bool]:
        """Execute one step in the environment.

        Args:
            action: [action_text, tool_response] - the action to execute

        Returns:
            (observation, reward, done)
        """
        action_text = action[0] if action else ""
        tool_response = action[1] if len(action) > 1 else None

        # Parse the action
        parsed = self._parse_action(action_text)

        observation = ""
        reward = 0.0

        if parsed["type"] == "final":
            # Final answer
            self.current_answer = parsed["content"]
            self.done = True
            reward = self._evaluate_answer(self.current_answer)
            observation = f"Final answer submitted: {self.current_answer}"

        elif parsed["type"] == "tool":
            # Tool use
            tool_name = parsed["tool_name"]
            tool_input = parsed["tool_input"]

            if self.toolkit:
                result = self.toolkit.run(tool_name, tool_input)
                if result.ok:
                    observation = f"Tool output:\n{self._format_result(result.result)}"
                else:
                    observation = f"Tool error: {result.error}"
            else:
                observation = "Error: No toolkit available"

            # Update feedback for tool use module
            self.feedback_previous_tools = observation

        elif parsed["type"] == "think":
            # Thinking step
            observation = "OK."

        else:
            # Unknown action
            observation = f"Unknown action format. Use 'TOOL: <name>' or 'FINAL ANSWER: <answer>'"

        # Update prompt history
        self.prompt += f" {action_text}\nObservation: {observation}\n\nAction:"
        self.task_description = self.init_prompt + self.prompt

        # Record trajectory with FULL information (no truncation)
        self.trajectory.append({
            "step": len(self.trajectory),
            "raw_action": action_text,  # 完整的 reasoning 输出
            "parsed_action": parsed,     # 解析后的 action 结构
            "observation": observation,  # 工具执行结果
            "tool_response": tool_response,  # tooluse 模块的响应
            "done": self.done,
            "current_answer": self.current_answer if self.done else None,
        })

        return observation, reward, self.done

    def _parse_action(self, text: str) -> Dict:
        """Parse action text to extract tool calls or final answers.

        Supports multiple formats that DeepSeek model may produce:
        - TOOL: xxx / INPUT: {...}
        - TOOL: xxx / Query: ...
        - TOOL: xxx followed by code block
        - TOOL: xxx followed by direct text
        """
        text = (text or "").strip()

        # Debug: uncomment to see raw input
        # print(f"[DEBUG _parse_action] Raw text:\n{text[:500]}\n---")

        # Check for final answer
        # NOTE: The prompt itself contains phrases like
        # "Your action (starting with TOOL: or FINAL ANSWER:)".
        # If we simply take the *first* regex match, we may wrongly
        # capture that instructional text instead of the model's
        # actual "FINAL ANSWER: <value>" line.
        #
        # To make this robust, we scan for *all* occurrences of
        # FINAL ANSWER and pick the last one, which is almost always
        # the real answer the model wants to submit.
        m_finals = list(re.finditer(r"FINAL ANSWER\s*[:：]\s*(.+)", text,
                                    re.IGNORECASE | re.DOTALL))
        if m_finals:
            m_final = m_finals[-1]
            answer = m_final.group(1).strip()
            # Clean up markdown formatting
            answer = re.sub(r"```[^\n]*\n?", "", answer)
            answer = re.sub(r"```", "", answer)  # Also remove closing fences
            answer = answer.strip()
            # Remove trailing explanation
            lines = answer.split("\n")
            if lines:
                answer = lines[0].strip()
            return {"type": "final", "content": answer}

        # Check for tool use
        m_tool = re.search(r"TOOL\s*[:：]\s*(\w+)", text, re.IGNORECASE)
        if m_tool:
            tool_name = m_tool.group(1).strip().lower()
            tool_input = None  # Use None to track if we found anything

            # Get position after TOOL line for searching
            tool_match_end = m_tool.end()
            text_after_tool = text[tool_match_end:]

            # ==== FORMAT 1: INPUT: {...} - use balanced bracket matching ====
            m_input_start = re.search(r"INPUT\s*[:：]\s*", text_after_tool, re.IGNORECASE)
            if m_input_start:
                after_input = text_after_tool[m_input_start.end():]
                # Try to extract balanced JSON
                if after_input.startswith("{") or after_input.startswith("["):
                    import json
                    # Use balanced bracket extraction
                    raw_json = self._extract_balanced_json(after_input)
                    if raw_json:
                        try:
                            tool_input = json.loads(raw_json)
                        except:
                            # Try to extract specific fields
                            code_m = re.search(r'"code"\s*:\s*"((?:[^"\\]|\\.)*)"\s*[,}]', raw_json, re.DOTALL)
                            if code_m and tool_name == "python":
                                # Decode escape sequences
                                code_str = code_m.group(1).replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"').replace('\\\\', '\\')
                                tool_input = {"code": code_str}
                            else:
                                qm = re.search(r'"query"\s*:\s*"([^"]+)"', raw_json)
                                if qm:
                                    tool_input = {"query": qm.group(1)}
                                else:
                                    tool_input = raw_json
                else:
                    # Non-JSON input after INPUT:
                    line = after_input.split('\n')[0].strip()
                    if line:
                        tool_input = line

            # ==== FORMAT 2: Query: ... (DeepSeek style) ====
            if tool_input is None:
                # Match Query: followed by content until newline or end
                m_query = re.search(r"Query\s*[:：]\s*(.+?)(?:\n|$)", text_after_tool, re.IGNORECASE)
                if m_query:
                    query_text = m_query.group(1).strip().strip('"\'')
                    if query_text:
                        tool_input = {"query": query_text}

            # ==== FORMAT 3: Code block with content ====
            if tool_input is None:
                # Match ```...``` or ```lang\n...\n```
                m_code = re.search(r"```(?:\w*\n)?(.+?)```", text_after_tool, re.DOTALL)
                if m_code:
                    content = m_code.group(1).strip()
                    if content:
                        # Remove quotes if it's a simple string query
                        content_clean = content.strip('"\'')
                        if tool_name == "web_search":
                            tool_input = {"query": content_clean}
                        elif tool_name == "python":
                            tool_input = {"code": content}
                        else:
                            tool_input = content_clean

            # ==== FORMAT 4: Direct text after TOOL line ====
            if tool_input is None:
                # Get lines after TOOL
                lines = text_after_tool.strip().split("\n")
                for line in lines:
                    line = line.strip()
                    # Skip empty lines, markers, and common prefixes
                    if not line or line.startswith("```") or line.upper().startswith("INPUT"):
                        continue
                    if line.upper().startswith("QUERY"):
                        # Already handled in FORMAT 2
                        continue
                    # Found usable content
                    line_clean = line.strip('"\'')
                    if line_clean:
                        if tool_name == "web_search":
                            tool_input = {"query": line_clean}
                        else:
                            tool_input = line_clean
                        break

            # ==== Final cleanup and validation ====
            if isinstance(tool_input, str):
                # Remove any remaining markdown
                tool_input = re.sub(r"```[^\n]*\n?", "", tool_input)
                tool_input = re.sub(r"```", "", tool_input)
                tool_input = tool_input.strip()

                # Try JSON parse one more time
                if tool_input.startswith("{") or tool_input.startswith("["):
                    try:
                        import json
                        tool_input = json.loads(tool_input)
                    except:
                        pass

                # Wrap string as query for web_search
                if isinstance(tool_input, str) and tool_name == "web_search" and tool_input:
                    tool_input = {"query": tool_input.strip('"\'').strip()}

            # Handle None or empty cases
            if tool_input is None:
                tool_input = ""
            if isinstance(tool_input, dict) and tool_input.get("query") == "":
                tool_input = ""

            return {"type": "tool", "tool_name": tool_name, "tool_input": tool_input}

        # Check for think action
        if text.lower().startswith("think"):
            return {"type": "think", "content": text}

        return {"type": "unknown", "content": text}

    def _format_result(self, result: Any) -> str:
        """Format tool result for display."""
        if isinstance(result, str):
            return result[:8000] if len(result) > 8000 else result
        import json
        try:
            s = json.dumps(result, ensure_ascii=False, indent=2)
            return s[:8000] if len(s) > 8000 else s
        except:
            return str(result)[:8000]

    def _evaluate_answer(self, answer: str) -> float:
        """Evaluate with the same normalized exact match used by the runner."""
        if not self.ground_truth:
            return 0.0
        return float(self._normalize(answer) == self._normalize(self.ground_truth))

    def _extract_balanced_json(self, text: str) -> str:
        """Extract balanced JSON object or array from beginning of text."""
        if not text:
            return ""
        text = text.strip()
        if not text.startswith("{") and not text.startswith("["):
            return ""

        open_char = text[0]
        close_char = "}" if open_char == "{" else "]"

        depth = 0
        in_string = False
        escape_next = False

        for i, ch in enumerate(text):
            if escape_next:
                escape_next = False
                continue
            if ch == '\\' and in_string:
                escape_next = True
                continue
            if ch == '"' and not escape_next:
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == open_char or ch == ("{" if close_char == "}" else "["):
                depth += 1
            elif ch == close_char or ch == ("}" if close_char == "}" else "]"):
                depth -= 1
                if depth == 0:
                    return text[:i+1]

        # If unbalanced, return what we have
        return text

    def _normalize(self, text: str) -> str:
        """Normalize case and whitespace without changing answer semantics."""
        if text is None:
            return ""
        text = str(text).strip().lower()
        return " ".join(text.split())

    # ============== Workflow Interface Methods ==============

    def prompt_reset(self):
        """Reset prompt for new sub-task."""
        self.prompt = ""

    def prompt_exp_update(self, sub_task_id: int) -> str:
        """Update prompt with sub-task example."""
        return ""  # GAIA doesn't use sub-task examples like ALFWorld

    def init_prompt_update(self, sub_tasks: List[Dict], sub_task_id: int) -> str:
        """Update initial prompt with sub-task info."""
        if sub_tasks and sub_task_id < len(sub_tasks):
            sub_task = sub_tasks[sub_task_id]
            instruction = sub_task.get("reasoning instruction", "")
            total = len(sub_tasks)
            # Make it clear this is a sub-task and there are more to do
            prefix = f"\n[SUB-TASK {sub_task_id + 1} of {total}]"
            if sub_task_id < total - 1:
                prefix += " (More sub-tasks follow - do NOT give FINAL ANSWER yet!)"
            else:
                prefix += " (Last sub-task - verify answer before giving FINAL ANSWER)"
            return f"{prefix}\nCurrent sub-task: {instruction}\n"
        return ""

    def memory_update(self) -> str:
        """Get memory cache for successful completion."""
        return f"Question: {self.question[:200]}...\nAnswer: {self.current_answer}\nSuccess."

    def memory_cache(self, sub_tasks: List[Dict], sub_task_id: int):
        """Cache memory for sub-task completion."""
        if sub_tasks and sub_task_id < len(sub_tasks):
            sub_task = sub_tasks[sub_task_id]
            cache = f"Sub-task: {sub_task.get('reasoning instruction', '')}\n"
            cache += f"Trajectory: {self.prompt[-2000:]}\nSuccess."
            self.memory_pool.append(cache)

    def flag(self, action: str, sub_tasks: List[Dict], sub_task_id: int) -> bool:
        """Check if current sub-task is complete.

        Returns True only when we should move to next sub-task or finish.
        - For intermediate sub-tasks: move on when we get useful tool output
        - For last sub-task: only finish when FINAL ANSWER is given
        """
        # Always finish if FINAL ANSWER is given
        if "FINAL ANSWER" in action.upper():
            return True

        is_last_task = sub_task_id >= len(sub_tasks) - 1

        # For non-last tasks: check if we have meaningful progress
        # Heuristic: if we successfully used a tool and got observation,
        # we can move to next sub-task
        if not is_last_task:
            # Check if this step made progress (got tool output)
            # The actual observation check happens in step(), so here we just
            # check if action looks like it's trying to proceed
            has_tool_action = any(t in action.upper() for t in ['TOOL:', 'WEB_SEARCH', 'FETCH_URL', 'WIKIPEDIA'])
            # If we got a tool action and already have some trajectory, consider moving on
            if has_tool_action and len(self.prompt) > 500:
                return True

        # For last task: don't break early, let it run until FINAL ANSWER or max steps
        return False

    def get_result(self) -> Dict:
        """Get the final result."""
        return {
            "question": self.question,
            "prediction": self.current_answer,
            "ground_truth": self.ground_truth,
            "correct": self._evaluate_answer(self.current_answer) == 1.0,
            "trajectory": self.trajectory,
        }
