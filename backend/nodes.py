from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.state import messages
from backend.tools import tools


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

llm_with_tools = model.bind_tools(tools)


async def chat_node(state: messages):
    """Ask Gemini to respond or request an MCP tool."""

    chat_messages = state.get("messages", [])

    if not chat_messages:
        raise ValueError(
            "Pass a user message in {'messages': [HumanMessage(...)]}"
        )

    response = await llm_with_tools.ainvoke(chat_messages)
    return {"messages": [response]}