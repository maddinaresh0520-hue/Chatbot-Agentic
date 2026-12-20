from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy

from backend.state import messages
from backend.nodes import chat_node
from backend.rag import index_youtube_transcript
from backend.tools import tools
from backend.edges import connect_edges


def build_chatbot(checkpointer):
    graph = StateGraph(messages)

    # Gemini reads the conversation and either answers or requests a tool.
    graph.add_node(
        "chat_node",
        chat_node,
        retry_policy=RetryPolicy(
            max_attempts=3,
            initial_interval=2.0,
            backoff_factor=2.0,
            max_interval=10.0,
            jitter=True,
            retry_on=lambda error: (
                "503" in str(error) or "UNAVAILABLE" in str(error)
            ),
        ),
    )

    # Runs the tool requested by Gemini.
    graph.add_node(
        "tools",
        ToolNode(tools, messages_key="messages"),
    )

    # Pauses for approval; only the No path displays the full transcript.
    graph.add_node(
        "index_youtube_transcript",
        index_youtube_transcript,
    )

    graph.add_edge(START, "chat_node")

    # Connect the nodes, including tool routing and transcript approval flow.
    connect_edges(graph)

    # The checkpointer is needed to pause and resume at the approval interrupt.
    return graph.compile(checkpointer=checkpointer)
