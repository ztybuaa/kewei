#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from googleapiclient.discovery import build
import requests
from typing import Optional


def fetch_page_content(url: str, max_chars: int = 6000, timeout: int = 20) -> str:
    if not url or not url.startswith(("http://", "https://")):
        return ""

    jina_url = f"https://r.jina.ai/http://{url}"
    headers = {}
    jina_api_key = os.getenv("JINA_API_KEY")
    if jina_api_key:
        headers["Authorization"] = f"Bearer {jina_api_key}"

    try:
        response = requests.get(jina_url, headers=headers, timeout=timeout)
        response.raise_for_status()
        text = response.text.strip()
        if not text:
            return ""
        return text[:max_chars]
    except Exception:
        return ""

class BingSearchEngine():
    def __init__(self) -> None:
        self.api_key = os.getenv("BING_API_KEY")
        self.endpoint = "https://api.bing.microsoft.com/v7.0/search"
        self.headers = {"Ocp-Apim-Subscription-Key": self.api_key}
    
    def search(self, query: str, num: int = 3):
        try:
            params = {"q": query, "count": num}
            res = requests.get(self.endpoint, headers=self.headers, params=params)
            res = res.json()
            pages = res.get("webPages", {}).get("value", [])
            parts = []
            for item in pages[:num]:
                title = item.get("name", "")
                snippet = item.get("snippet", "")
                url = item.get("url", "")
                if title or snippet:
                    parts.append(f"[{title}] {snippet} ({url})".strip())
            return '\n'.join(parts) if parts else 'Cannot get search results from Bing API'
        except Exception:
            return 'Cannot get search results from Bing API'

class GoogleSearchEngine():
    def __init__(self) -> None:
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.cse_id = os.getenv("GOOGLE_CSE_ID")
        self.service = build("customsearch", "v1", developerKey=self.api_key)
        
    def search(self, query: str, num: int = 3):
        try:
            res = self.service.cse().list(q=query, cx=self.cse_id, num=num).execute()
            parts = []
            for item in res.get('items', [])[:num]:
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                url = item.get("link", "")
                if title or snippet:
                    parts.append(f"[{title}] {snippet} ({url})".strip())
            return '\n'.join(parts) if parts else 'Cannot get search results from Google API'
        except Exception:
            return 'Cannot get search results from Google API'

class SearchAPIEngine():

    def search(self, query: str, item_num: int = 5):
            api_key = os.getenv("SEARCHAPI_API_KEY")
            if not api_key:
                return ''

            try:
                url = "https://google.serper.dev/search"
                headers = {
                    "X-API-KEY": api_key,
                    "Content-Type": "application/json",
                }
                payload = {"q": query}
                response = requests.post(url, headers=headers, json=payload, timeout=10)
                response.raise_for_status()
                data = response.json()
            except Exception:
                return ''

            if not isinstance(data, dict):
                return 'Cannot get search results from Serper'

            parts = []

            answer_box = data.get("answerBox")
            if isinstance(answer_box, dict):
                ab_answer = answer_box.get("answer") or answer_box.get("snippet") or answer_box.get("title")
                if ab_answer:
                    parts.append(f"[Answer Box] {ab_answer}")

            kg = data.get("knowledgeGraph")
            if isinstance(kg, dict) and kg.get("description"):
                parts.append(f"[Knowledge Graph] {kg['description']}")

            organic = data.get("organic")
            if isinstance(organic, list):
                for item in organic[:item_num]:
                    snippet = item.get("snippet", "")
                    title = item.get("title", "")
                    link = item.get("link", "")
                    if snippet or title:
                        parts.append(f"[{title}] {snippet} ({link})".strip())

            return '\n'.join(parts) if parts else 'Cannot get search results from Serper'



if __name__ == "__main__":
    # search_engine = GoogleSearchEngine()
    # print(search_engine.search("cell phone tower"))

    print(SearchAPIEngine().search("Juergen Schmidhuber"))