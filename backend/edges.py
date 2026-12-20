from langgraph.graph import END
from langgraph.prebuilt import tools_condition


def route_tools(state):
    """Route to tools when the latest AI message requests one."""
    return tools_condition(
        state,
        messages_key="messages",
    )


def connect_edges(graph):
    """Connect the registered chatbot nodes into the workflow."""
    graph.add_conditional_edges(
        "chat_node",
        route_tools,
        {
            "tools": "tools",
            END: END,
        },
    )

    graph.add_edge("tools", "index_youtube_transcript")