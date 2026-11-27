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


logger = logging.getLogger(__name__)


# ***************************************
# Stream async LangGraph output to Streamlit
# ***************************************

def ai_only_stream():
    events = queue.Queue()

    async def stream_graph():
        async with open_checkpointer() as checkpointer:
            chatbot = build_chatbot(checkpointer)

            async for message_chunk, metadata in chatbot.astream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    events.put((
                        "tool",
                        getattr(message_chunk, "name", "tool"),
                    ))

                elif isinstance(message_chunk, AIMessage):
                    content = message_chunk.content

                    if isinstance(content, str) and content:
                        events.put(("text", content))

                    elif isinstance(content, list):
                        for block in content:
                            if (
                                isinstance(block, dict)
                                and block.get("type") == "text"
                                and block.get("text")
                            ):
                                events.put(("text", block["text"]))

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


def reset_chat():
    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


async def load_conversation(thread_id):
    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    async with open_checkpointer() as checkpointer:
        chatbot = build_chatbot(checkpointer)
        state = await chatbot.aget_state(config)

    return state.values.get("messages", [])


def clear_chat_history():
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["chat_threads"] = []

    add_thread(st.session_state["thread_id"])


# ***************************************
# Display a previous conversation
# ***************************************

def display_thread(thread_id):
    messages = asyncio.run(load_conversation(thread_id))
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
            st.sidebar.success(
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
        st.text(msg["content"])

user_input = st.chat_input("Type here")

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
            ai_message = st.write_stream(ai_only_stream())

            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="✅ Tool finished",
                    state="complete",
                    expanded=False,
                )

            st.session_state["message_history"].append({
                "role": "assistant",
                "content": ai_message,
            })

        except Exception:
            logger.exception("AI service request failed")

            st.error(
                "I couldn’t connect to the AI service. Please try again in a moment.",
                icon="⚠️",
            )   