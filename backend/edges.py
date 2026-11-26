
from langgraph.prebuilt import tools_condition


# ***************************************
# Conditional Routing
# ***************************************

def route_tools(state):
    """
    Checks the latest AI message.

    If the AI requests a tool:
        Route to ToolNode.

    If the AI does not request a tool:
        Route to END.
    """

    return tools_condition(
        state,
        messages_key="messages"
    )
