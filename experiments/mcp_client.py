# mcp_groq_client.py
import asyncio
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()


async def main():
    # 1) configure the MCP servers you want to connect to
    mcp_config = {
        "local": {
            "transport": "streamable_http",
            "url": "http://localhost:8080/mcp/"
        }
    }

    # 2) create the MultiServer client and fetch the tools
    client = MultiServerMCPClient(mcp_config)
    tools = await client.get_tools()

    # 3) create the Groq LLM (LangChain wrapper)
    model = ChatGroq(
        model_name="openai/gpt-oss-20b",
        temperature=0.3
    )

    # 4) create a LangGraph agent with the Groq model and the MCP tools
    agent = create_react_agent(model, tools)

    # 5) invoke the agent
    response = await agent.ainvoke({
        "messages": [("user", """What tools and prompts and resoureces are available? List all of them from the MCP server. 
                      Also can you give me example of each tools like a dyummy example to undersatdn how its working 
                      also give em debug setps?""")],
    })

    # ✅ print only the final assistant message
    messages = response.get("messages", [])
    final_message = None
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content:
            final_message = msg.content
            break
        elif isinstance(msg, dict) and msg.get("content"):
            final_message = msg["content"]
            break

    print("\n=== Final Response ===")
    print(final_message or "No content found.")
    print("=======================")


if __name__ == "__main__":
    asyncio.run(main())
