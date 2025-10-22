# 1.py
import re
import json
import sys
from dotenv import load_dotenv

# Your Groq/LangChain imports (keep as you used before)
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Optional search tool dependencies (keep if you have ddgs installed)
from ddgs import DDGS
from rank_bm25 import BM25Okapi
import numpy as np

load_dotenv()

# ----------------------------
# LLM + JSON parser chain
# ----------------------------
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.7)

parser = JsonOutputParser(pydantic_object={
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "price": {"type": "number"},
        "features": {"type": "array", "items": {"type": "string"}}
    }
})

prompt = ChatPromptTemplate.from_messages([
    ("system", """Extract product details into JSON with this structure:
        {{"name": "product name here", "price": number_here_without_currency_symbol, "features": ["feature1", "feature2", "feature3"]}}"""),
    ("user", "{input}")
])

chain = prompt | llm | parser

def parse_product(description: str) -> dict:
    """Return parsed product details as a dict (uses your Groq chain)."""
    return chain.invoke({"input": description})

# ----------------------------
# Tools (plain functions)
# ----------------------------
def add_numbers(a: int, b: int) -> int:
    return a + b

def multiply_numbers(a: int, b: int) -> int:
    return a * b

def ddgs_search(query: str, mode: str = "text", max_results: int = 5, page: int = 1) -> str:
    """
    DuckDuckGo search using ddgs package. If you don't have ddgs installed,
    replace this with another search helper or remove usage.
    """
    ddgs = DDGS()
    if mode == "text":
        results = ddgs.text(query)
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
            md.append(f"### {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}\nScore: {round(score,4)}\n")
        return "\n".join(md)
    return f"No results found for query: {query}"

def poem_writter(topic: str) -> str:
    # simple poem generator using string formatting; you may swap for LangChain prompt if you want
    poem = f"{topic} — a whisper in the wind,\nA brief bright spark that won't rescind,\nSoft echoes, bright and unconfined,\n{topic} — a thought that stays behind."
    return json.dumps({"poem": poem})

def extract_product_details(description: str) -> dict:
    return parse_product(description)

# ----------------------------
# Simple dispatcher "agent"
# ----------------------------
def simple_agent_dispatch(user_input: str):
    # Heuristics to pick a tool:
    text = user_input.strip().lower()

    # 1) Exact tool call style: "tool:arg" or "tool arg..."
    m = re.match(r"^(add_numbers|multiply_numbers|ddgs_search|poem_writter|extract_product_details)[:\s]+(.+)$", user_input, re.I)
    if m:
        tool_name = m.group(1).lower()
        arg = m.group(2).strip()
        if tool_name == "add_numbers":
            nums = re.findall(r"-?\d+", arg)
            if len(nums) >= 2:
                return add_numbers(int(nums[0]), int(nums[1]))
            return "add_numbers needs two integers"
        if tool_name == "multiply_numbers":
            nums = re.findall(r"-?\d+", arg)
            if len(nums) >= 2:
                return multiply_numbers(int(nums[0]), int(nums[1]))
            return "multiply_numbers needs two integers"
        if tool_name == "ddgs_search":
            return ddgs_search(arg)
        if tool_name == "poem_writter":
            return poem_writter(arg)
        if tool_name == "extract_product_details":
            return extract_product_details(arg)

    # 2) If contains words typical of product descriptions or a dollar sign => parse product
    if re.search(r"\$|\b(price|pricing|cost|priced|retailer|model|features|handcrafted|manufactured)\b", text):
        return extract_product_details(user_input)

    # 3) If user asks to "search" -> ddgs_search
    if text.startswith("search ") or text.startswith("look up ") or text.startswith("find "):
        # take the full original input after the keyword
        parts = user_input.split(" ", 1)
        query = parts[1] if len(parts) > 1 else user_input
        return ddgs_search(query)

    # 4) If message looks like "add 3 and 5" or "3 + 5"
    plus_match = re.search(r"(-?\d+)\s*\+\s*(-?\d+)", user_input)
    if plus_match:
        return add_numbers(int(plus_match.group(1)), int(plus_match.group(2)))
    add_phrase = re.search(r"add\s+(-?\d+)\s+(and|,)\s+(-?\d+)", user_input, re.I)
    if add_phrase:
        return add_numbers(int(add_phrase.group(1)), int(add_phrase.group(3)))

    # 5) Multiply pattern "multiply 3 and 5" or "3 * 5"
    mult_match = re.search(r"(-?\d+)\s*\*\s*(-?\d+)", user_input)
    if mult_match:
        return multiply_numbers(int(mult_match.group(1)), int(mult_match.group(2)))
    mult_phrase = re.search(r"multiply\s+(-?\d+)\s+(and|,)\s+(-?\d+)", user_input, re.I)
    if mult_phrase:
        return multiply_numbers(int(mult_phrase.group(1)), int(mult_phrase.group(3)))

    # 6) Default: treat as product description (safe fallback)
    return extract_product_details(user_input)

# ----------------------------
# CLI / Example usage
# ----------------------------
if __name__ == "__main__":
    # If user passed CLI args, join them; else run an example
    if len(sys.argv) > 1:
        user_input = " ".join(sys.argv[1:])
    else:
        # Example description (you can replace with any input)
        user_input = """What is 45 plus 32 and also 7 times 6 and then combine both the results and add 5.11 * 9? 
Then search on internet for it and write a 4 lines poem on it."""
        print("No args passed — running example product parse.\n")

    out = simple_agent_dispatch(user_input)

    # Pretty-print result
    try:
        print(json.dumps(out, indent=2))
    except Exception:
        print(out)
