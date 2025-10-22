import os
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
os.environ["NVIDIA_API_KEY"] = os.getenv("NIM_API_KEY")

# Instantiate the LLM wrapper with updated parameter
llm = ChatNVIDIA(
    model="abacusai/dracarys-llama-3.1-70b-instruct",
    base_url="https://integrate.api.nvidia.com/v1",
    temperature=0.5,
    max_completion_tokens=64  # updated from max_tokens
)

prompt = "Hii."

# Invoke the model
result = llm.invoke(prompt)

# Print output
print(result.content)
