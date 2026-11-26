
import os
import time
import requests

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper


# ***************************************
# DuckDuckGo Search Configuration
# ***************************************

search_wrapper = DuckDuckGoSearchAPIWrapper(
    region="us-en",
    backend="html",
)

search_tool = DuckDuckGoSearchRun(
    region="us-en",
    backend="html",
    api_wrapper=search_wrapper
)


# ***************************************
# Web Search Tool
# ***************************************

@tool
def search_web(query: str) -> str:
    """Search the web with DuckDuckGo."""

    for attempt in range(2):

        try:
            return search_tool.invoke(query)

        except Exception as e:

            if attempt == 1:
                return f"Search failed after two attempts: {type(e).__name__}: {e}"

            time.sleep(1)


# ***************************************
# Stock Price Tool
# ***************************************

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol
    using Alpha Vantage.
    """

    api_key = os.getenv("ALPHAVANTAGE_API_KEY")

    if not api_key:
        raise ValueError("ALPHAVANTAGE_API_KEY is missing in .env")

    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    )

    response = requests.get(url, timeout=30)

    response.raise_for_status()

    return response.json()


# ***************************************
# Register Tools
# ***************************************

tools = [
    search_web,
    get_stock_price
]
