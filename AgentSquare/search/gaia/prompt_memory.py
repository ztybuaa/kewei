"""
GAIA Memory Module Evolution Prompts
"""
import json

Memory_example = {
    "thought": "**Insights:**\nYour insights on memory module.\n**Overall Idea:**\nYour memory module description.\n**Implementation:**\nDescribe the implementation.",
    "module type": "memory",
    "name": "Name of your proposed memory module",
    "code": """
class MemoryNEW(MemoryBase):
    def retriveMemory(self, query_scenario: str) -> str:
        # Retrieve relevant past experiences
        question = self._extract_question(query_scenario)
        if self.scenario_memory._collection.count() == 0:
            return ''
        results = self.scenario_memory.similarity_search_with_score(question, k=1)
        return results[0][0].metadata.get('trajectory', '') if results else ''

    def addMemory(self, current_situation: str) -> None:
        # Store successful trajectory
        question = self._extract_question(current_situation)
        doc = Document(page_content=question, metadata={'trajectory': current_situation})
        self.scenario_memory.add_documents([doc])
"""
}

memory_DILU = {
    "thought": "Store QA trajectories and retrieve by question similarity",
    "name": "DILU",
    "module type": "memory",
    "code": """
class MemoryDILU(MemoryBase):
    def retriveMemory(self, query_scenario: str) -> str:
        question = self._extract_question(query_scenario)
        if self.scenario_memory._collection.count() == 0:
            return ''
        results = self.scenario_memory.similarity_search_with_score(question, k=1)
        return results[0][0].metadata.get('trajectory', '') if results else ''

    def addMemory(self, current_situation: str) -> None:
        question = self._extract_question(current_situation)
        doc = Document(page_content=question, metadata={'question': question, 'trajectory': current_situation})
        self.scenario_memory.add_documents([doc])
""",
    "performance": 0.55
}

memory_Generative = {
    "thought": "Store trajectories and use LLM to rank relevance",
    "name": "Generative",
    "module type": "memory",
    "code": """
class MemoryGenerative(MemoryBase):
    def retriveMemory(self, query_scenario: str) -> str:
        question = self._extract_question(query_scenario)
        if self.scenario_memory._collection.count() == 0:
            return ''
        results = self.scenario_memory.similarity_search_with_score(question, k=3)
        if not results:
            return ''
        # Score relevance using LLM
        best_score, best_traj = 0, ''
        for r in results:
            traj = r[0].metadata.get('trajectory', '')
            score_prompt = f'Rate relevance (1-10) of this experience for current question:\\nExperience: {traj[:500]}\\nQuestion: {question}\\nScore:'
            try:
                score = int(re.search(r'\\d+', llm_response(prompt=score_prompt, model=self.llm_type)).group())
                if score > best_score:
                    best_score, best_traj = score, traj
            except:
                pass
        return best_traj
""",
    "performance": 0.52
}

memory_Voyager = {
    "thought": "Store and summarize trajectories for efficient retrieval",
    "name": "Voyager",
    "module type": "memory",
    "code": """
class MemoryVoyager(MemoryBase):
    def retriveMemory(self, query_scenario: str) -> str:
        question = self._extract_question(query_scenario)
        if self.scenario_memory._collection.count() == 0:
            return ''
        results = self.scenario_memory.similarity_search_with_score(question, k=1)
        return results[0][0].metadata.get('trajectory', '') if results else ''

    def addMemory(self, current_situation: str) -> None:
        # Summarize before storing
        summary_prompt = f'Summarize this QA trajectory in 2-3 sentences:\\n{current_situation[:1000]}'
        summary = llm_response(prompt=summary_prompt, model=self.llm_type, temperature=0.1)
        doc = Document(page_content=summary, metadata={'summary': summary, 'trajectory': current_situation})
        self.scenario_memory.add_documents([doc])
""",
    "performance": 0.58
}

system_prompt = """You are a helpful assistant. Make sure to return in a WELL-FORMED JSON object."""

base = """# Overview
You are designing memory modules for LLM agents on GAIA benchmark.

# Memory Module Template:
```python
class MemoryBase:
    def __init__(self, llms_type, memory_type, agent_id):
        self.llm_type = llms_type[0] if isinstance(llms_type, list) else llms_type
        # Vector store for similarity search
        self.scenario_memory = Chroma(...)

    def _extract_question(self, text: str) -> str:
        # Extract question from task description
        if 'Question:' in text:
            return re.search(r'Question:\\s*(.+?)(?:\\n|$)', text).group(1)
        return text[:200]
```

# Discovered archive:
[ARCHIVE]

# Output format:
[Memory_example]

Design a new memory module to improve GAIA performance through experience reuse.
"""

def get_prompt_memory(current_archive, last_feedback=None):
    archive_str = ",\n".join([json.dumps(sol) for sol in current_archive])
    archive_str = f"[{archive_str}]"
    prompt = base.replace("[ARCHIVE]", archive_str)
    prompt = prompt.replace("[Memory_example]", json.dumps(Memory_example))
    if last_feedback:
        prompt += f"\n\nFeedback: {last_feedback}"
    return system_prompt, prompt

def get_init_archive_memory():
    return [memory_DILU, memory_Generative, memory_Voyager]
