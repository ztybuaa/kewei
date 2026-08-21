"""GAIA Memory Modules for AgentSquare framework.

These modules handle experience storage and retrieval for GAIA tasks.
"""

import os
import json
from typing import List, Optional
from pathlib import Path

try:
    from .gaia_utils import llm_response
except ImportError:
    from gaia_utils import llm_response


class MemoryBase:
    """Base class for GAIA memory modules."""

    def __init__(self, llms_type: List[str], agent_id: str = ""):
        self.llm_type = llms_type[0] if llms_type else "deepseek-chat"
        self.agent_id = agent_id
        self.memory_store: List[str] = []
        self.memory_file = self._get_memory_file()
        self._load_memory()

    def _get_memory_file(self) -> Path:
        """Get path to memory storage file."""
        base_dir = Path(__file__).resolve().parent
        memory_dir = base_dir / "memory"
        memory_dir.mkdir(exist_ok=True)
        return memory_dir / f"gaia_memory_{self.agent_id}.json"

    def _load_memory(self):
        """Load memory from file."""
        if self.memory_file.exists():
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    self.memory_store = json.load(f)
            except:
                self.memory_store = []

    def _save_memory(self):
        """Save memory to file."""
        try:
            with open(self.memory_file, "w", encoding="utf-8") as f:
                json.dump(self.memory_store[-100:], f, ensure_ascii=False, indent=2)  # Keep last 100
        except:
            pass

    def store(self, experience: str):
        """Store an experience."""
        if experience and experience not in self.memory_store:
            self.memory_store.append(experience)
            self._save_memory()

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """Retrieve relevant experiences."""
        raise NotImplementedError("Subclasses must implement retrieve")

    def __call__(self, task_description: str) -> str:
        """Main interface - retrieve relevant memory."""
        return self.retrieve(task_description)


class MemoryDILU(MemoryBase):
    """DILU-style memory with task-based retrieval."""

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """Retrieve experiences based on task similarity."""
        if not self.memory_store:
            return ""

        # Use LLM to find relevant experiences
        if len(self.memory_store) <= top_k:
            relevant = self.memory_store
        else:
            # Ask LLM to select relevant experiences
            prompt = f"""Given a task and a list of past experiences, select the {top_k} most relevant ones.

Current task:
{query[:1000]}

Past experiences:
"""
            for i, exp in enumerate(self.memory_store[-20:], 1):  # Consider last 20
                prompt += f"\n{i}. {exp[:300]}..."

            prompt += f"\n\nOutput the numbers of the {top_k} most relevant experiences (comma-separated):"

            response = llm_response(
                prompt=prompt,
                model=self.llm_type,
                temperature=0.0,
                max_tokens=50,
            )

            # Parse selected indices
            import re
            indices = re.findall(r"\d+", response or "")
            relevant = []
            for idx_str in indices[:top_k]:
                try:
                    idx = int(idx_str) - 1
                    if 0 <= idx < len(self.memory_store[-20:]):
                        relevant.append(self.memory_store[-20:][idx])
                except:
                    continue

        if not relevant:
            return ""

        result = "Relevant past experiences:\n"
        for exp in relevant:
            result += f"- {exp[:500]}\n"

        return result


class MemoryVoyager(MemoryBase):
    """Voyager-style memory with summarization."""

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """Retrieve and summarize relevant experiences."""
        if not self.memory_store:
            return ""

        # Get relevant experiences
        relevant = self.memory_store[-top_k:]

        if not relevant:
            return ""

        # Summarize experiences
        prompt = f"""Summarize these past problem-solving experiences that might help with the current task:

Current task:
{query[:500]}

Past experiences:
"""
        for i, exp in enumerate(relevant, 1):
            prompt += f"\n{i}. {exp[:400]}"

        prompt += "\n\nProvide a brief summary of useful patterns or strategies:"

        summary = llm_response(
            prompt=prompt,
            model=self.llm_type,
            temperature=0.0,
            max_tokens=200,
        )

        return f"Past experience summary:\n{summary}\n" if summary else ""


class MemoryTP(MemoryBase):
    """Think-and-Plan memory with heuristic guidance."""

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """Retrieve experiences and generate guidance."""
        if not self.memory_store:
            return ""

        relevant = self.memory_store[-top_k:]

        if not relevant:
            return ""

        # Generate guidance based on past experiences
        prompt = f"""Based on past problem-solving experiences, provide guidance for the current task.

Current task:
{query[:500]}

Past successful approaches:
"""
        for exp in relevant:
            prompt += f"\n- {exp[:300]}"

        prompt += "\n\nProvide specific guidance for approaching this task:"

        guidance = llm_response(
            prompt=prompt,
            model=self.llm_type,
            temperature=0.0,
            max_tokens=200,
        )

        return f"Guidance from past experience:\n{guidance}\n" if guidance else ""


class MemoryGenerative(MemoryBase):
    """Generative memory with LLM-based importance ranking."""

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """Retrieve most important experiences."""
        if not self.memory_store:
            return ""

        if len(self.memory_store) <= top_k:
            relevant = self.memory_store
        else:
            # Rank by importance
            prompt = f"""Rank these past experiences by importance for solving the current task.

Current task:
{query[:500]}

Experiences:
"""
            for i, exp in enumerate(self.memory_store[-15:], 1):
                prompt += f"\n{i}. {exp[:250]}"

            prompt += f"\n\nRank the top {top_k} most important (output numbers only, comma-separated):"

            response = llm_response(
                prompt=prompt,
                model=self.llm_type,
                temperature=0.0,
                max_tokens=50,
            )

            import re
            indices = re.findall(r"\d+", response or "")
            relevant = []
            for idx_str in indices[:top_k]:
                try:
                    idx = int(idx_str) - 1
                    if 0 <= idx < len(self.memory_store[-15:]):
                        relevant.append(self.memory_store[-15:][idx])
                except:
                    continue

        if not relevant:
            return ""

        result = "Most relevant past experiences:\n"
        for exp in relevant:
            result += f"- {exp[:400]}\n"

        return result


class MemorySession(MemoryBase):
    """Session-only memory - only persists within current run, cleared on next run.

    Perfect for: testing where you want 0→1→2→3→4 to accumulate experience,
    but next test run starts fresh.
    """

    # Class-level storage shared across instances in same run
    _session_store: List[str] = []

    def __init__(self, llms_type: List[str], agent_id: str = ""):
        self.llm_type = llms_type[0] if llms_type else "deepseek-chat"
        self.agent_id = agent_id
        # Use class-level store instead of instance store
        # This persists across questions in same run but clears on restart

    def _get_memory_file(self) -> Path:
        """Not used - session memory is in-memory only."""
        return Path("/dev/null")

    def _load_memory(self):
        """No loading from file."""
        pass

    def _save_memory(self):
        """No saving to file."""
        pass

    def store(self, experience: str):
        """Store experience in session memory."""
        if experience and experience not in MemorySession._session_store:
            MemorySession._session_store.append(experience)
            # Keep only last 50 experiences per session
            if len(MemorySession._session_store) > 50:
                MemorySession._session_store = MemorySession._session_store[-50:]

    @property
    def memory_store(self) -> List[str]:
        return MemorySession._session_store

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """Retrieve recent experiences from session."""
        if not self.memory_store:
            return ""

        # Simple: return last top_k experiences
        relevant = self.memory_store[-top_k:]

        if not relevant:
            return ""

        result = "Recent experiences from this session:\n"
        for exp in relevant:
            result += f"- {exp[:400]}\n"

        return result

    @classmethod
    def clear_session(cls):
        """Clear all session memory. Call at start of new test run."""
        cls._session_store = []





























