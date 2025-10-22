from groq import Groq
from dotenv import load_dotenv

load_dotenv()


client = Groq()
completion = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
      {
        "role": "user",
        "content": ""
      }
    ],
    temperature=1,
    max_completion_tokens=8192,
    top_p=1,
    reasoning_effort="medium",
    stream=True,
    stop=None,
    tools=[]
)

for chunk in completion:
    print(chunk.choices[0].delta.content or "", end="")
