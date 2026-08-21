#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
from copy import deepcopy
from collections import defaultdict
from dotenv import load_dotenv
from typing import List, Any, Optional

from swarm.llm.format import Message
from swarm.graph import Node
from swarm.environment import GoogleSearchEngine, SearchAPIEngine, BingSearchEngine, fetch_page_content
from swarm.utils.log import logger, swarmlog
from swarm.utils.globals import Cost
from swarm.environment.prompt.prompt_set_registry import PromptSetRegistry
from swarm.llm import LLMRegistry

class WebSearch(Node):
    def __init__(self, 
                 domain: str,
                 model_name: Optional[str] = None,
                 operation_description: str = "Given a question, search the web for infomation.",
                 id=None):
        super().__init__(operation_description, id, True)
        self.domain = domain
        self.llm = LLMRegistry.get(model_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role()
        self.constraint = self.prompt_set.get_constraint()
        self.searcher =self._get_searcher()

    @property
    def node_name(self):
        return self.__class__.__name__
    
    def _get_searcher(self):
        load_dotenv()
        if os.getenv("BING_API_KEY"):
            return BingSearchEngine()
        if os.getenv("SEARCHAPI_API_KEY"):
            return SearchAPIEngine()
        if os.getenv("GOOGLE_API_KEY"):
            return GoogleSearchEngine()

    def _parse_queries(self, raw_queries: str, max_keywords: int) -> list[str]:
        chunks = re.split(r"[\n,]+", raw_queries)
        cleaned = []
        for chunk in chunks:
            query = chunk.strip().strip('"').strip("'").strip("`")
            query = re.sub(r"^\d+[\).\-\s]+", "", query)
            query = re.sub(r"^(query|search)\s*\d*\s*:\s*", "", query, flags=re.IGNORECASE)
            query = query.strip()
            if query and query not in cleaned:
                cleaned.append(query)
        return cleaned[:max_keywords]

    def _is_page_heavy_task(self, task: str) -> bool:
        task_lower = task.lower()
        markers = [
            "wikipedia",
            "arxiv",
            "github",
            "openreview",
            "nih",
            "wayback",
            "webpage",
            "website",
            "blog post",
            "article",
            "paper",
            "pdf",
            "youtube",
            "page on",
            "according to",
            "as of",
        ]
        return any(marker in task_lower for marker in markers) or "http://" in task_lower or "https://" in task_lower

    def _response_needs_fetch(self, response: str) -> bool:
        response_lower = response.lower()
        markers = [
            "insufficient",
            "not found",
            "cannot be determined",
            "no answer found",
            "not available",
            "not provided",
            "no page numbers found",
            "title not available",
            "information not",
        ]
        return any(marker in response_lower for marker in markers)

    def _response_still_uncertain(self, response: str) -> bool:
        response_lower = response.lower()
        markers = [
            "insufficient",
            "not found",
            "cannot be determined",
            "no answer found",
            "not available",
            "not provided",
            "information not",
            "unclear",
            "unknown",
            "no page numbers found",
            "title not available",
        ]
        return any(marker in response_lower for marker in markers)

    def _search_results_are_weak(self, search_results: List[str]) -> bool:
        non_empty_results = [result for result in search_results if result and "cannot get search results" not in result.lower()]
        if not non_empty_results:
            return True

        has_direct_signal = any("[Answer Box]" in result or "[Knowledge Graph]" in result for result in non_empty_results)
        if has_direct_signal:
            return False

        total_len = sum(len(result) for result in non_empty_results)
        return total_len < 1200

    def _extract_urls_from_results(self, search_results: List[str], max_urls: int) -> list[str]:
        urls = []
        for result in search_results:
            matches = re.findall(r"\((https?://[^)\s]+)\)", result)
            for url in matches:
                if url not in urls:
                    urls.append(url)
                if len(urls) >= max_urls:
                    return urls
        return urls

    async def _execute(self, inputs: List[Any] = [], max_keywords: int = 5, max_pages: int = 3, max_page_chars: int = 6000, **kwargs):

        node_inputs = self.process_input(inputs)
        outputs = []
        for input in node_inputs:

            task = input["task"]
            query = input['output']
            prompt = self.prompt_set.get_websearch_prompt(question=task, query=query)

            message = [Message(role="system", content=f"You are a {self.role}."),
                       Message(role="user", content=prompt)]
            generated_quires = await self.llm.agen(message)
            generated_quires = self._parse_queries(generated_quires, max_keywords)
            logger.info(f"The search keywords include: {generated_quires}")
            search_results = [self.web_search(search_query) for search_query in generated_quires]

            logger.info(f"The search results: {search_results}")

            snippet_results = '.\n'.join(search_results)
            distill_prompt = self.prompt_set.get_distill_websearch_prompt(
               question=input["task"], query=query, results=snippet_results)

            distill_message = [
                Message(role="system", content=f"You are a {self.role}. {self.constraint}"),
                Message(role="user", content=distill_prompt),
            ]
            response = await self.llm.agen(distill_message)

            should_fetch_pages = (
                self._response_needs_fetch(response)
                or (self._is_page_heavy_task(task) and self._search_results_are_weak(search_results))
            )

            if should_fetch_pages:
                candidate_urls = self._extract_urls_from_results(search_results, max_pages)
                page_reads = []
                for url in candidate_urls:
                    page_content = fetch_page_content(url, max_chars=max_page_chars)
                    if not page_content:
                        continue

                    page_reads.append(f"[Fetched Page] {url}\n{page_content}")
                    combined_results = snippet_results + "\n\n" + "\n\n".join(page_reads)
                    distill_prompt = self.prompt_set.get_distill_websearch_prompt(
                        question=input["task"], query=query, results=combined_results)
                    distill_message = [
                        Message(role="system", content=f"You are a {self.role}. {self.constraint}"),
                        Message(role="user", content=distill_prompt),
                    ]
                    response = await self.llm.agen(distill_message)

                    # Stop early once the answer is no longer an obvious
                    # "not enough evidence" style response to reduce noise.
                    if not self._response_still_uncertain(response):
                        break

            executions =  {"operation": self.node_name,
                            "task": task, 
                            "files": input.get("files", []),
                            "input": query, 
                            "subtask": distill_prompt,
                            "output": response,
                            "format": "natural language"}

            self.memory.add(self.id, executions)
            outputs.append(executions)

        self.log()
        return outputs

    def web_search(self, query):
        if self.searcher is None:
            return ''
        return self.searcher.search(query, 5)
    

