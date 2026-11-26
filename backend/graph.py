
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy

from backend.state import messages
from backend.nodes import chat_node
from backend.tools import tools
from backend.edges import route_tools
from backend.database import checkpointers


# ***************************************
# Initialize StateGraph
# ***************************************

graph = StateGraph(messages)


# ***************************************
# Add Chat Node
# ***************************************

graph.add_node(
    "chat_node",
    chat_node,
    retry_policy=RetryPolicy(
        max_attempts=3,
        initial_interval=2.0,
        backoff_factor=2.0,
        max_interval=10.0,
        jitter=True,
        retry_on=lambda e: "503" in str(e) or "UNAVAILABLE" in str(e),
    ),
)


# ***************************************
# Add Tool Node
# ***************************************

tool_node = ToolNode(
    tools,
    messages_key="messages"
)

graph.add_node("tools", tool_node)


# ***************************************
# Define Graph Edges
# ***************************************

# START -> Chat Node
graph.add_edge(START, "chat_node")


# Conditional routing
graph.add_conditional_edges(
    "chat_node",
    route_tools,
    {
        "tools": "tools",
        END: END
    }
)


# Tools -> Chat Node
graph.add_edge("tools", "chat_node")


# ***************************************
# Compile Graph with Checkpointer
# ***************************************

chatbot = graph.compile(
    checkpointer=checkpointers
)
