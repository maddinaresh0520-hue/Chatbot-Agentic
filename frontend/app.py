import sys
import asyncio
import hashlib
import logging
import queue
import threading
import uuid
from pathlib import Path


# Add the project root before importing backend modules.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st

from backend import build_chatbot, retrive_all_thread_id, clear_database
from backend.database import open_checkpointer
from backend.rag import ingest_pdf
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.types import Command


logger = logging.getLogger(__name__)


# ***************************************
# Stream async LangGraph output to Streamlit
# ***************************************

def ai_only_stream(
    resume_decision=None,
    resume_thread_id=None,
    resume_user_text=None,
    status_holder=None,
    show_tool_status=True,
):
    status_holder = status_holder or {"box": None}
    events = queue.Queue()

    async def stream_graph():
        buffered_text = []

        async with open_checkpointer() as checkpointer:
            chatbot = build_chatbot(checkpointer)
            run_config = {
                "configurable": {
                    "thread_id": (
                        resume_thread_id
                        or CONFIG["configurable"]["thread_id"]
                    ),
                }
            }

            graph_input = (
                {"messages": [HumanMessage(content=user_input)]}
                if resume_decision is None
                else Command(
                    resume=resume_decision,
                    update=(
                        {"messages": [HumanMessage(content=resume_user_text)]}
                        if resume_user_text
                        else None
                    ),
                )
            )

            async for message_chunk, metadata in chatbot.astream(
                graph_input,
                config=run_config,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    events.put((
                        "tool",
                        getattr(message_chunk, "name", "tool"),
                    ))
                    continue

                if not isinstance(message_chunk, AIMessage):
                    continue

                # Ignore text attached to a tool call.
                if (
                    getattr(message_chunk, "tool_calls", None)
                    or getattr(message_chunk, "tool_call_chunks", None)
                ):
                    continue

                content = message_chunk.content

                if isinstance(content, str) and content:
                    buffered_text.append(content)

                elif isinstance(content, list):
                    for block in content:
                        if (
                            isinstance(block, dict)
                            and block.get("type") == "text"
                            and block.get("text")
                        ):
                            buffered_text.append(block["text"])

            # Check for the approval interrupt before displaying any buffered
            # AI text from this graph run.
            snapshot = await chatbot.aget_state(run_config)

            for task in snapshot.tasks:
                for pending_interrupt in task.interrupts:
                    payload = getattr(pending_interrupt, "value", None)

                    if (
                        isinstance(payload, dict)
                        and payload.get("type")
                        == "youtube_transcript_approval"
                    ):
                        events.put((
                            "approval",
                            {
                                **payload,
                                "thread_id": (
                                    run_config["configurable"]["thread_id"]
                                ),
                            },
                        ))
                        return

            # No approval is pending, so this is a normal response or the
            # response after the user chose Yes or No.
            for text in buffered_text:
                events.put(("text", text))

    def run_graph():
        try:
            asyncio.run(stream_graph())
        except Exception as error:
            events.put(("error", error))
        finally:
            events.put(("done", None))

    worker = threading.Thread(target=run_graph, daemon=True)
    worker.start()

    while True:
        event_type, value = events.get()

        if event_type == "tool":
            if not show_tool_status:
                continue

            if status_holder["box"] is None:
                status_holder["box"] = st.status(
                    f"🔧 Using `{value}` …",
                    expanded=True,
                )
            else:
                status_holder["box"].update(
                    label=f"🔧 Using `{value}` …",
                    state="running",
                    expanded=True,
                )

        elif event_type == "text":
            yield value

        elif event_type == "error":
            raise value

        elif event_type == "approval":
            st.session_state["pending_transcript_approval"] = value

        elif event_type == "done":
            break

    worker.join()


# ***************************************
# Thread and conversation functions
# ***************************************

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def resume_transcript_approval(approval, decision, user_text):
    """Resume the paused graph after a Yes or No decision."""
    st.session_state["pending_transcript_approval"] = None

    st.session_state["message_history"].append({
        "role": "user",
        "content": user_text,
    })

    with st.chat_message("user"):
        st.text(user_text)

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        if decision:
            status_holder["box"] = st.status(
                "Adding transcript to RAG…",
                expanded=False,
            )

        try:
            ai_message = st.write_stream(ai_only_stream(
                resume_decision=decision,
                resume_thread_id=approval.get("thread_id"),
                resume_user_text=user_text,
                status_holder=status_holder,
                show_tool_status=decision,
            ))

            if decision and status_holder["box"] is not None:
                status_holder["box"].update(
                    label="✅ Transcript added to RAG",
                    state="complete",
                    expanded=False,
                )

            if ai_message and ai_message.strip():
                st.session_state["message_history"].append({
                    "role": "assistant",
                    "content": ai_message,
                })

        except Exception:
            logger.exception("Transcript approval resume failed")
            st.error(
                "I couldn’t finish the transcript decision.",
                icon="⚠️",
            )

    st.rerun()


def reset_chat():
    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []
    st.session_state["pending_transcript_approval"] = None


async def load_conversation(thread_id):
    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    async with open_checkpointer() as checkpointer:
        chatbot = build_chatbot(checkpointer)
        state = await chatbot.aget_state(config)

    pending_approval = None

    for task in state.tasks:
        for pending_interrupt in task.interrupts:
            payload = getattr(pending_interrupt, "value", None)

            if (
                isinstance(payload, dict)
                and payload.get("type") == "youtube_transcript_approval"
            ):
                pending_approval = {
                    **payload,
                    "thread_id": thread_id,
                }
                break

        if pending_approval:
            break

    return state.values.get("messages", []), pending_approval


def clear_chat_history():
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["chat_threads"] = []
    st.session_state["pending_transcript_approval"] = None

    add_thread(st.session_state["thread_id"])


# ***************************************
# Display a previous conversation
# ***************************************

def display_thread(thread_id):
    messages, pending_approval = asyncio.run(load_conversation(thread_id))
    displayed_messages = []

    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue

        content = message.content

        if isinstance(content, list):
            content = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )

        if not isinstance(content, str) or not content.strip():
            continue

        displayed_messages.append({
            "role": role,
            "content": content,
        })

    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = displayed_messages
    st.session_state["pending_transcript_approval"] = pending_approval


# ***************************************
# Initial setup
# ***************************************

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = asyncio.run(
        retrive_all_thread_id()
    )

if "indexed_pdf_hashes" not in st.session_state:
    st.session_state["indexed_pdf_hashes"] = {}

if "pending_transcript_approval" not in st.session_state:
    st.session_state["pending_transcript_approval"] = None

add_thread(st.session_state["thread_id"])


# ***************************************
# Sidebar
# ***************************************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New chat"):
    reset_chat()

    with st.chat_message("assistant"):
        st.text("Hi! I am your AI assistant. How can I help you today?")


uploaded_pdf = st.sidebar.file_uploader(
    "Choose a PDF for this chat",
    type=["pdf"],
    key=f"pdf_upload_{st.session_state['thread_id']}",
    max_upload_size=500,
)

if uploaded_pdf is not None:
    thread_id = st.session_state["thread_id"]
    pdf_bytes = uploaded_pdf.getvalue()
    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state["indexed_pdf_hashes"].get(thread_id) != pdf_hash:
        try:
            result = ingest_pdf(
                file_bytes=pdf_bytes,
                thread_id=thread_id,
                filename=uploaded_pdf.name,
            )

            st.session_state["indexed_pdf_hashes"][thread_id] = pdf_hash
            st.success(
                f"Indexed {result['filename']} "
                f"({result['chunks']} chunks)"
            )
        except Exception as error:
            logger.exception("PDF indexing failed")
            st.sidebar.error(f"PDF indexing failed: {error}")


st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        display_thread(thread_id)


if st.sidebar.button("Restart"):
    asyncio.run(clear_database())
    clear_chat_history()


# ***************************************
# Main chat
# ***************************************

CONFIG = {
    "configurable": {
        "thread_id": st.session_state["thread_id"],
    }
}

for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# Keep the input bar visible while approval is pending.
approval_pending = st.session_state.get("pending_transcript_approval")
user_input = st.chat_input("Type here")

if user_input and approval_pending:
    st.warning("Please choose Yes or No for the transcript first.")
    user_input = None


if user_input:
    status_holder = {"box": None}

    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input,
    })

    with st.chat_message("user"):
        st.text(user_input)

    with st.chat_message("assistant"):
        try:
            ai_message = st.write_stream(
                ai_only_stream(status_holder=status_holder)
            )

            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label=(
                        "📄 Transcript ready for your approval"
                        if st.session_state.get(
                            "pending_transcript_approval"
                        )
                        else "✅ Tool finished"
                    ),
                    state="complete",
                    expanded=False,
                )

            if ai_message and ai_message.strip():
                st.session_state["message_history"].append({
                    "role": "assistant",
                    "content": ai_message,
                })

        except Exception:
            logger.exception("AI service request failed")
            st.error(
                "I couldn’t connect to the AI service. "
                "Please try again in a moment.",
                icon="⚠️",
            )


# ***************************************
# Human approval for YouTube transcript indexing
# ***************************************

pending_approval = st.session_state.get("pending_transcript_approval")

if pending_approval:
    st.info(
        f"A transcript is ready from "
        f"{pending_approval.get('source', 'YouTube')}. "
        "Choose whether to add it to this chat’s RAG collection."
    )

    yes_column, no_column = st.columns(2)

    if yes_column.button(
        "Yes, add transcript to RAG",
        key="approve_youtube_transcript",
    ):
        resume_transcript_approval(
            pending_approval,
            True,
            "Yes, add the transcript to the RAG",
        )

    if no_column.button(
        "No, skip RAG",
        key="skip_youtube_transcript",
    ):
        resume_transcript_approval(
            pending_approval,
            False,
            "No, skip the RAG",
        )