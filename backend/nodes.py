from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from backend.state import messages
from backend.tools import tools
from backend.rag import ingest_text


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


def _tool_call_for_result(state: messages, result: ToolMessage) -> dict:
    """Find the assistant tool call that produced this tool result."""
    for message in reversed(state.get("messages", [])):
        if not isinstance(message, AIMessage):
            continue

        for tool_call in message.tool_calls:
            if tool_call.get("id") == result.tool_call_id:
                return tool_call

    return {}


def _transcript_text(value) -> str:
    """Extract readable text from common MCP/LangChain tool result shapes."""
    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        return "\n".join(
            text
            for item in value
            if (text := _transcript_text(item))
        )

    if isinstance(value, dict):
        # MCP responses commonly wrap text in content blocks or structured data.
        for key in ("transcript", "text", "content"):
            if key in value:
                text = _transcript_text(value[key])
                if text:
                    return text

    return ""


async def index_youtube_transcript(
    state: messages,
    config: RunnableConfig,
):
    """Index a transcript tool result in the active chat's RAG collection."""
    tool_result = next(
        (
            message
            for message in reversed(state.get("messages", []))
            if isinstance(message, ToolMessage)
        ),
        None,
    )

    # Only transcript tools should be indexed; other YouTube tools keep their
    # existing behavior and pass straight through to Gemini.
    tool_name = (getattr(tool_result, "name", "") or "").lower()
    if tool_result is None or "transcript" not in tool_name:
        return {}

    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return {"messages": [AIMessage(
            content="⚠️ I got the video transcript, but couldn’t save it to RAG because this chat has no thread ID."
        )]}

    transcript = _transcript_text(tool_result.content)
    tool_call = _tool_call_for_result(state, tool_result)
    arguments = tool_call.get("args", {})
    if not isinstance(arguments, dict):
        arguments = {}
    source = next(
        (
            str(arguments[key])
            for key in ("url", "video_url", "video_id", "id", "title")
            if arguments.get(key)
        ),
        f"YouTube transcript ({tool_result.name})",
    )

    if not transcript:
        return {"messages": [AIMessage(
            content="⚠️ The YouTube tool returned no readable transcript text, so I couldn’t add it to RAG."
        )]}

    try:
        result = ingest_text(
            text=transcript,
            thread_id=str(thread_id),
            source=source,
        )
    except Exception:
        # Keep the chat usable if indexing fails; Gemini can still use the
        # original YouTube tool result in the conversation.
        return {"messages": [AIMessage(
            content="⚠️ I got the video transcript, but couldn’t save it to RAG. You can still ask about the transcript returned above."
        )]}

    return {"messages": [AIMessage(
        content=(
            f"✅ YouTube transcript added to this chat’s RAG "
            f"({result['chunks']} chunks, source: {result['source']}). "
            "You can now ask questions about the video."
        )
    )]}
