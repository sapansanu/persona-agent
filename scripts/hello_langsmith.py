"""
Step 1.2 — verify LangSmith tracing is wired up.

Run:  uv run python scripts/hello_langsmith.py
Then check: https://smith.langchain.com  →  project "persona-agent"
"""
from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

llm = ChatAnthropic(model="claude-haiku-4-5-20251001", max_tokens=64)

response = llm.invoke([HumanMessage(content="Reply with exactly: tracing works")])
print(response.content)
