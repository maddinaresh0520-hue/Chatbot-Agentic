from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy

from backend.state import messages
from backend.nodes import chat_node, index_youtube_transcript
from backend.tools import tools
from backend.edges import route_tools


def build_chatbot(checkpointer):
    graph = StateGraph(messages)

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

    graph.add_node(
        "tools",
        ToolNode(tools, messages_key="messages"),
    )

    graph.add_node("index_youtube_transcript", index_youtube_transcript)

    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges(
        "chat_node",
        route_tools,
        {
            "tools": "tools",
            END: END,
        },
    )

    graph.add_edge("tools", "index_youtube_transcript")
    graph.add_edge("index_youtube_transcript", "chat_node")

    return graph.compile(checkpointer=checkpointer)
