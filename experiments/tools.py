# tools.py

from langchain.tools import tool

@tool
def add_numbers(a: int, b: int) -> int:
    """Add two numbers and return the result."""
    return a + b

@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers and return the result."""
    return a * b

#-----------------------------------------------------------------------------------------------
# Internet Search Tools (Keeping existing functionality)
#-----------------------------------------------------------------------------------------------
from langchain.tools import tool
from ddgs import DDGS
import re
import numpy as np
from rank_bm25 import BM25Okapi

from ddgs import DDGS
from langchain.tools import tool

@tool
def ddgs_search(query: str, mode: str = "text", max_results: int = 5, page: int = 1) -> str:
    """
    Perform a DuckDuckGo search and return formatted top results.

    Args:
        query (str): Search query
        mode (str, optional): 'text', 'images', 'videos'. Defaults to 'text'.
        max_results (int, optional): Max number of results. Defaults to 5.
        page (int, optional): Page number. Defaults to 1.

    Returns:
        str: Formatted search results
    """
    ddgs = DDGS()

    if mode == "text":
        results = ddgs.text(query)  # sync call
        urls_seen = set()
        filtered = []
        for r in results:
            if r.get("href") and r["href"] not in urls_seen:
                urls_seen.add(r["href"])
                filtered.append({
                    "url": r["href"],
                    "title": r.get("title", ""),
                    "snippet": r.get("body", "")
                })

        tokenized = [re.findall(r"\w+", r["snippet"].lower()) for r in filtered]
        bm25 = BM25Okapi(tokenized) if tokenized else None
        query_tokens = re.findall(r"\w+", query.lower())
        scores = bm25.get_scores(query_tokens) if bm25 else [0] * len(filtered)
        scores = np.array(scores)
        max_score = scores.max() if scores.size > 0 else 0.0
        norm_scores = [float(s)/max_score if max_score != 0 else 0.0 for s in scores]

        md = ["## DuckDuckGo Text Search Results\n"]
        for r, score in zip(filtered[:max_results], norm_scores[:max_results]):
            md.append(f"### {r['title']}\n**URL:** {r['url']}\n**Snippet:** {r['snippet']}\n**Score:** {round(score, 4)}\n")
        return "\n".join(md)

    return f"No results found for query: {query}"



from langchain.agents import tool
from langchain_core.prompts import PromptTemplate

@tool
def poem_writter(topic: str) -> str:
    """Generates a custom prompt based on a given topic."""
    template = PromptTemplate.from_template(
        """Write a 4-line poem about {topic} in JSON format like this:\n"
        '{{"poem": "<poem text>"}}'"""
    )
    return template.invoke({"topic": topic})

# You can then use this 'generate_custom_prompt' tool within a LangChain agent.



# Optional: You can create a list of all tools for easy importing
ALL_TOOLS = [add_numbers, multiply_numbers, ddgs_search, poem_writter]
