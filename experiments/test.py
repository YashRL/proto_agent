import os
from dotenv import load_dotenv
# from xai_sdk import Client
# from xai_sdk.chat import user, system

# # Load environment variables from .env file
load_dotenv()

from openai import OpenAI

client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = os.getenv("NIM_API_KEY")
)

completion = client.chat.completions.create(
  model="abacusai/dracarys-llama-3.1-70b-instruct",
  messages=[{"role":"user","content":""}],
  # temperature=0.5,
  # top_p=1,
  max_tokens=1024,
  # stream=True
)

# for chunk in completion:
#   if chunk.choices[0].delta.content is not None:
#     print(chunk.choices[0].delta.content, end="")

print(completion.choices[0].message.content)