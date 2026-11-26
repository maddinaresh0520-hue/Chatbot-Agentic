
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


from langchain_google_genai import ChatGoogleGenerativeAI

from backend.state import messages
from backend.tools import tools


# ***************************************
# Initialize Gemini Model
# ***************************************

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


# Bind tools to Gemini
llm_with_tools = model.bind_tools(tools)


# ***************************************
# Chat Node
# ***************************************

def chat_node(state: messages):
    """LLM node that may answer or request a tool call."""

    chat_messages = state.get("messages", [])

    if not chat_messages:
        raise ValueError(
            "Pass a user message in {'messages': [HumanMessage(...)]}"
        )

    response = llm_with_tools.invoke(chat_messages)

    return {"messages": [response]}
