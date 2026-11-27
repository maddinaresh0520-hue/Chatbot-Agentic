import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from backend.rag import rag_tool


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MCP_SERVER = PROJECT_ROOT / "local_mcp.py"

# Load keys before launching either MCP server.
load_dotenv(PROJECT_ROOT / ".env")

youtube_env = {
    key: os.environ[key]
    for key in (
        "YOUTUBE_API_KEY",
        "YOUTUBE_API_KEY2",
        "YOUTUBE_API_KEY3",
        "YOUTUBE_TRANSCRIPT_LANG",
    )
    if os.getenv(key)
}

if not any(
    youtube_env.get(key)
    for key in ("YOUTUBE_API_KEY", "YOUTUBE_API_KEY2", "YOUTUBE_API_KEY3")
):
    raise RuntimeError(
        "Add YOUTUBE_API_KEY to the project .env file before starting the app."
    )


MCP_SERVERS = {
    "mcpServers": {
        "chatbot": {
            "command": sys.executable,
            "args": [str(LOCAL_MCP_SERVER)],
        },
        "youtube": {
            # Launch npx through Windows Command Prompt.
            "command": "cmd.exe",
            "args": [
                "/d",
                "/c",
                "npx -y zubeid-youtube-mcp-server",
            ],
            "env": youtube_env,
        },
    }
}


async def load_mcp_tools():
    async with MCPAdapter(MCP_SERVERS) as adapter:
        return await adapter.list_tools()


tools = asyncio.run(load_mcp_tools()) + [rag_tool]