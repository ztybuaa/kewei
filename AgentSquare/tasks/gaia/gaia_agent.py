"""GAIA Agent for AgentSquare framework.

Combines Planning, Reasoning, ToolUse, and Memory modules.
"""

import uuid
from typing import List, Optional


class GAIAAgent:
    """Agent for solving GAIA benchmark tasks."""

    def __init__(
        self,
        name: str,
        profile: str,
        MEMORY,
        REASONING,
        TOOLUSE,
        PLANNING,
        llms_type: List[str],
        agent_id: Optional[str] = None,
    ):
        """Initialize GAIA agent.

        Args:
            name: Agent name
            profile: Agent profile/description
            MEMORY: Memory module class (or None)
            REASONING: Reasoning module class
            TOOLUSE: Tool use module class (or None)
            PLANNING: Planning module class (or None)
            llms_type: List of LLM model names to use
        """
        self.name = name
        self.profile = profile
        self.agent_id = agent_id or str(uuid.uuid4())[:8]

        self.memory = MEMORY(llms_type, self.agent_id) if MEMORY is not None else None
        self.tooluse = TOOLUSE(llms_type) if TOOLUSE is not None else None
        self.planning = PLANNING(llms_type) if PLANNING is not None else None

        if REASONING is None:
            raise ValueError("A reasoning module is required")
        self.reasoning = REASONING(self.profile, self.memory, llms_type)

    def store_memory(self, experience: str):
        """Store an experience in memory."""
        if self.memory is not None:
            self.memory.store(experience)
