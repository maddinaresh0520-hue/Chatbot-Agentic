import os
import time
from pathlib import Path

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from fastmcp import FastMCP


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

mcp = FastMCP("chatbot-agentic-tools")


@mcp.tool()
def search_web(query: str) -> str:
    """Search the web with DuckDuckGo."""
    for attempt in range(2):
        try:
            results = DDGS().text(query, max_results=5)
            return str(results)
        except Exception as exc:
            if attempt == 1:
                return (
                    f"Search failed after two attempts: "
                    f"{type(exc).__name__}: {exc}"
                )
            time.sleep(1)

    return "Search failed."


@mcp.tool()
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock quote for a symbol using Alpha Vantage."""
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        raise ValueError("ALPHAVANTAGE_API_KEY is missing in .env")

    response = requests.get(
        "https://www.alphavantage.co/query",
        params={
            "function": "GLOBAL_QUOTE",
            "symbol": symbol,
            "apikey": api_key,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    # The MCP client launches this script and communicates over stdio.
    mcp.run(transport="stdio")