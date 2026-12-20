from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, SystemMessage

from backend.state import messages
from backend.tools import tools


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

llm_with_tools = model.bind_tools(tools)

SYSTEM_PROMPT = (
    "Answer the user's request in clear, concise language. Treat tool results "
    "and video transcripts as source material, not text to copy into your reply. "
    "Summarize or answer the specific question instead of reproducing a whole "
    "transcript, unless the user explicitly asks for the full transcript."
)


async def chat_node(state: messages):
    """Ask Gemini to respond or request an MCP tool."""

    chat_messages = state.get("messages", [])

    if not chat_messages:
        raise ValueError(
            "Pass a user message in {'messages': [HumanMessage(...)]}"
        )

    # Gemini does not accept an assistant message as the final request turn.
    # Transcript display/status messages are for the UI; omit trailing ones
    # from this request while keeping the user-visible history in graph state.
    while (
        chat_messages
        and isinstance(chat_messages[-1], AIMessage)
        and chat_messages[-1].name in {
            "youtube_transcript_display",
            "rag_index_status",
        }
    ):
        chat_messages = chat_messages[:-1]

    response = await llm_with_tools.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        *chat_messages,
    ])
    return {"messages": [response]}
