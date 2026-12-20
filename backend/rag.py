import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, RemoveMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from langgraph.graph import END
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command, interrupt

from backend.state import messages


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

load_dotenv(PROJECT_ROOT / ".env")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


def _collection_name(thread_id: str) -> str:
    """Create a valid, consistent Chroma collection name for this chat."""
    thread_hash = hashlib.sha256(
        str(thread_id).encode("utf-8")
    ).hexdigest()[:32]
    return f"chat_gemini001_{thread_hash}"


def _get_collection(thread_id: str) -> Chroma:
    return Chroma(
        collection_name=_collection_name(thread_id),
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def ingest_text(text: str, thread_id: str, source: str) -> dict:
    """Save text such as a transcript or notes in this chat's Chroma collection."""
    if not text.strip():
        raise ValueError("There is no text to save.")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    ).split_documents([
        Document(
            page_content=text,
            metadata={
                "thread_id": str(thread_id),
                "source": source,
                "document_type": "transcript",
            },
        )
    ])

    content_hash = hashlib.sha256(
        f"{thread_id}:{source}:{text}".encode("utf-8")
    ).hexdigest()
    ids = [f"{content_hash}_{index}" for index in range(len(chunks))]

    _get_collection(thread_id).add_documents(
        documents=chunks,
        ids=ids,
    )

    return {
        "source": source,
        "chunks": len(chunks),
    }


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
    """Extract readable transcript text from common MCP/LangChain result shapes."""
    if isinstance(value, str):
        text = value.strip()

        # MCP sometimes wraps JSON in a descriptive sentence.
        if not text.startswith(("{", "[")):
            json_start = text.find("{")
            if json_start == -1:
                json_start = text.find("[")
            if json_start != -1:
                text = text[json_start:]

        if text.startswith(("{", "[", '"')):
            try:
                decoded = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return text
            return _transcript_text(decoded)

        return text

    if isinstance(value, list):
        parts = []

        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"].strip())
            else:
                item_text = _transcript_text(item)
                if item_text:
                    parts.append(item_text)

        return " ".join(part for part in parts if part)

    if isinstance(value, dict):
        # Common MCP shape: {"transcript": [{"text": "..."}, ...]}
        for key in (
            "transcript",
            "text",
            "content",
            "segments",
            "captions",
            "items",
        ):
            if key in value:
                text = _transcript_text(value[key])
                if text:
                    return text

    return ""


def _youtube_transcript_results(state: messages):
    """Get every transcript result produced by the latest ToolNode run."""
    all_messages = state.get("messages", [])

    last_tool_request = max(
        (
            index
            for index, message in enumerate(all_messages)
            if isinstance(message, AIMessage) and message.tool_calls
        ),
        default=-1,
    )

    transcript_results = []

    for tool_result in all_messages[last_tool_request + 1:]:
        if not isinstance(tool_result, ToolMessage):
            continue

        tool_name = (getattr(tool_result, "name", "") or "").lower()
        if "transcript" not in tool_name:
            continue

        transcript = _transcript_text(tool_result.content)
        tool_call = _tool_call_for_result(state, tool_result)

        arguments = tool_call.get("args", {})
        if not isinstance(arguments, dict):
            arguments = {}

        source = next(
            (
                str(arguments[key])
                for key in (
                    "url",
                    "video_url",
                    "video_id",
                    "videoId",
                    "id",
                    "title",
                )
                if arguments.get(key)
            ),
            f"YouTube transcript ({tool_result.name})",
        )

        if transcript:
            transcript_results.append(
                (tool_result, transcript, source)
            )

    return transcript_results


async def index_youtube_transcript(
    state: messages,
    config: RunnableConfig,
):
    """Ask for approval before indexing; show transcript only after No."""
    transcript_results = _youtube_transcript_results(state)

    if not transcript_results:
        # This was another tool, such as rag_tool. Let Gemini handle its result.
        return Command(
            goto="chat_node",
            update={},
        )

    thread_id = config.get("configurable", {}).get("thread_id")

    if not thread_id:
        return Command(
            goto=END,
            update={
                "messages": [
                    AIMessage(
                        content=(
                            "⚠️ This chat has no thread ID, "
                            "so I can’t save the transcript."
                        )
                    )
                ]
            },
        )

    # Ask before appending any transcript display message.
    decisions = []

    for tool_result, transcript, source in transcript_results:
        should_index = interrupt({
            "type": "youtube_transcript_approval",
            "source": source,
        })

        decisions.append(
            (tool_result, transcript, source, bool(should_index))
        )

    result_messages = []

    for tool_result, transcript, source, should_index in decisions:
        # Remove any transcript bubbles created by an earlier version.
        for message in state.get("messages", []):
            content = message.content if isinstance(message, AIMessage) else ""

            if (
                isinstance(message, AIMessage)
                and message.id
                and (
                    (
                        message.name == "youtube_transcript_display"
                        and message.additional_kwargs.get(
                            "transcript_source"
                        ) == source
                    )
                    or content.startswith(
                        f"Transcript retrieved from {source}:"
                    )
                )
            ):
                result_messages.append(
                    RemoveMessage(id=message.id)
                )

        show_transcript = False

        if should_index:
            try:
                result = ingest_text(
                    text=transcript,
                    thread_id=str(thread_id),
                    source=source,
                )

                tool_status = (
                    f"Transcript from {source} was added to this chat’s RAG "
                    f"({result['chunks']} chunks)."
                )

            except Exception:
                tool_status = (
                    f"Transcript from {source} could not be added to RAG."
                )
                show_transcript = True

        else:
            tool_status = f"Transcript from {source} was not added to RAG."
            show_transcript = True

        # The UI does not display ToolMessages, but replacing their content
        # keeps raw transcript/tool metadata out of the stored conversation.
        result_messages.append(
            tool_result.model_copy(update={"content": tool_status})
        )

        # On No, or if indexing fails, the transcript is the only assistant
        # message returned. On successful Yes, the UI displays its green status.
        if show_transcript:
            result_messages.append(
                AIMessage(
                    content=f"### Transcript from {source}\n\n{transcript}",
                    name="youtube_transcript_display",
                )
            )

    return Command(
        goto=END,
        update={"messages": result_messages},
    )


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: str) -> dict:
    """Split a PDF into chunks and save them in this chat's Chroma collection."""
    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf",
        ) as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        pages = PyPDFLoader(temp_path).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(pages)

        if not chunks:
            raise ValueError("No readable text was found in the PDF.")

        file_hash = hashlib.sha256(file_bytes).hexdigest()
        ids = []

        for index, chunk in enumerate(chunks):
            page = chunk.metadata.get("page", 0)
            chunk.metadata = {
                "thread_id": str(thread_id),
                "source": filename,
                "document_type": "pdf",
                "page": int(page) if str(page).isdigit() else 0,
            }
            ids.append(f"{file_hash}_{index}")

        collection = _get_collection(thread_id)
        collection.add_documents(
            documents=chunks,
            ids=ids,
        )

        return {
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks),
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


@tool
def rag_tool(query: str, runtime: ToolRuntime) -> dict:
    """Find relevant passages in PDFs and video transcripts indexed for this chat."""
    thread_id = runtime.config.get("configurable", {}).get("thread_id")

    if not thread_id:
        return {
            "error": "The current chat thread ID is unavailable."
        }

    matches = _get_collection(
        str(thread_id)
    ).similarity_search(query, k=4)

    if not matches:
        return {
            "error": (
                "No documents or video transcripts are indexed "
                "for this chat yet."
            ),
            "query": query,
        }

    results = []

    for document in matches:
        metadata = document.metadata
        result = {
            "source": metadata.get("source"),
            "document_type": metadata.get(
                "document_type",
                "document",
            ),
            "content": document.page_content,
        }

        if metadata.get("document_type") == "pdf" and "page" in metadata:
            result["page"] = int(metadata["page"]) + 1

        results.append(result)

    return {
        "query": query,
        "matches": results,
    }