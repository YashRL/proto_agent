# agent.py

import os
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain.callbacks.base import BaseCallbackHandler
from langchain.callbacks.stdout import StdOutCallbackHandler
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

# ✅ Import tools from the external file
from tools import ALL_TOOLS  # or import add_numbers, multiply_numbers

# ---- Custom callback to trace tools ----
class DebugToolLogger(BaseCallbackHandler):
    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"\n🧰 TOOL START: {serialized['name']}({input_str})")

    def on_tool_end(self, output, **kwargs):
        print(f"✅ TOOL RESULT: {output}")

    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"\n🧠 LLM START:")
        for p in prompts:
            print(p)

    def on_llm_end(self, response, **kwargs):
        print(f"💬 LLM RESPONSE: {response.generations[0][0].text}\n")

# ---- Create the model ---

# Load environment variables
load_dotenv()
os.environ["NVIDIA_API_KEY"] = os.getenv("NIM_API_KEY")

# Instantiate the LLM wrapper with updated parameter
llm = ChatNVIDIA(
    model="meta/llama-3.3-70b-instruct",
    base_url="https://integrate.api.nvidia.com/v1",
    # temperature=0.2,
    max_completion_tokens=1024  # updated from max_tokens
)


# ---- Build the agent ----
agent = create_react_agent(model=llm, tools=ALL_TOOLS)

prompt = """What is 45 plus 32 and also 7 times 6 and then combine both the results and add 5.11 * 9? 
Then search on internet for it and write a 4 lines poem on it.
output should be in the only JSON format no message:
{
  "final_result": <the final computed result>
  "itenration_steps": [... all the steps the agent took to get to the final result with [tool name which is used]...]
}
"""


# ---- Run the agent ----
callbacks = [StdOutCallbackHandler(), DebugToolLogger()]
result = agent.invoke(
    {"messages": [{"role": "user", "content": prompt}]},
    config={"callbacks": callbacks}
)

print("\n====================")
print("Agent output:")
print(result["messages"][-1].content)
print("====================\n")
