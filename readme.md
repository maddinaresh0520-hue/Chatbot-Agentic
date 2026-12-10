# Agentic AI Chatbot using LangGraph

## Overview

An intelligent Agentic AI chatbot built using Python, LangGraph, LangChain, and Google Gemini. The application uses an agent-based workflow to understand user queries, make decisions, select appropriate tools, and execute tasks.

It integrates multiple MCP servers, web search capabilities, stock market tools, and a custom RAG tool to extend the chatbot beyond traditional question-answering.

## Problem Statement

Traditional chatbots mainly generate responses based on user prompts. They often lack dynamic decision-making, external tool integration, multi-step task execution, and persistent conversation management.

The objective of this project is to develop an Agentic AI application that can understand user queries, decide which tools are required, retrieve external information, and generate context-aware responses.

## Solution

Developed an Agentic AI chatbot using LangGraph to orchestrate an intelligent workflow.

Google Gemini acts as the LLM for understanding queries and generating responses. LangGraph manages the agent workflow, state transitions, and conditional routing.

The application integrates MCP servers to provide external tools and combines them with a custom RAG tool for document-based information retrieval.


## Tech Stack

### Programming Language
- Python

### Agent Framework
- LangChain
- LangGraph

### LLM
- Google Gemini

### MCP Integration
- Model Context Protocol (MCP)
- FastMCP
- LangChain MCP Adapters
- YouTube MCP Server

### Search and External Tools
- DuckDuckGo Search
- Stock Market Tools

### RAG and Vector Database
- ChromaDB
- LangChain Chroma
- LangChain Text Splitters
- PyPDF

### Database and Memory
- SQLite
- LangGraph Checkpoint SQLite

### Frontend
- Streamlit

### Utilities
- Python-dotenv
- Requests
- Uvicorn



## Key Features

- Agent-based workflow using LangGraph.
- LLM integration using Google Gemini.
- Dynamic tool integration through MCP.
- YouTube MCP server integration.
- Custom Python-based MCP server.
- DuckDuckGo web search integration.
- Stock market tool integration.
- Custom RAG tool for document retrieval.
- State management and conditional routing.
- Persistent conversation management using SQLite.
- Interactive chatbot interface using Streamlit.
- Modular backend architecture.

## Integrated Tools

### 1. YouTube MCP Server

Integrated the YouTube MCP server using `zubeid-youtube-mcp-server`.

- Connects YouTube-related capabilities to the AI agent through MCP.
- Uses YouTube API credentials for authentication.
- Supports the operations exposed by the connected YouTube MCP server.
- Configures transcript language through environment variables.

### 2. Custom Local MCP Server

Developed a local MCP server using Python.

- Exposes custom tools to the AI agent.
- Provides an interface for integrating additional functionalities.
- Runs as a separate local process.
- Connects to the application through MCP.

### 3. DuckDuckGo Search

- Provides web search capabilities.
- Helps retrieve relevant external information.
- Supports queries requiring information from web search results.

### 4. Stock Market Tools

- Integrates stock-related tools into the agent workflow.
- Helps retrieve stock-related information.
- Extends the chatbot to handle stock market queries.

### 5. RAG Tool

Integrated a custom RAG tool into the agent workflow.

- Retrieves relevant information from available documents.
- Uses retrieved context to support question answering.
- Helps generate responses grounded in document information.

## Project Architecture

The application follows a modular architecture.

### Main Components

1. **Frontend:** Streamlit handles user interaction.
2. **Agent Workflow:** LangGraph manages the agent execution flow.
3. **LLM:** Google Gemini processes user queries and generates responses.
4. **MCP Adapter:** Connects configured MCP servers and retrieves available tools.
5. **YouTube MCP Server:** Provides YouTube-related tools.
6. **Local MCP Server:** Exposes custom Python tools.
7. **Search Tools:** Provide DuckDuckGo web search capabilities.
8. **Stock Tools:** Provide stock-related functionality.
9. **RAG Tool:** Retrieves relevant document information.
10. **Database:** SQLite supports persistent conversation and checkpoint management.

## MCP Integration Workflow

The application uses LangChain's `MCPAdapter` to connect multiple MCP servers.

1. Loads environment variables from the `.env` file.
2. Configures the local Python MCP server.
3. Launches the YouTube MCP server using NPX.
4. Establishes connections with the configured MCP servers.
5. Retrieves available tools using `adapter.list_tools()`.
6. Combines the retrieved MCP tools with the custom RAG tool.
7. Makes the collected tools available to the agent workflow.

### MCP Implementation

- `MCP_SERVERS`: Defines the MCP server configurations.
- `load_mcp_tools()`: Establishes connections and retrieves available tools.
- `MCPAdapter`: Manages MCP server integration.
- `rag_tool`: Adds custom RAG functionality to the tool collection.

## Project Structure

```text
Chatbot-Agentic/
│
├── backend/
│   ├── __init__.py
│   ├── database.py
│   ├── edges.py
│   ├── nodes.py
│   ├── state.py
│   ├── tools.py
│   └── rag.py
│
├── frontend/
│   └── app.py
│
├── local_mcp.py
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: Update this structure if your actual project contains additional files or folders.*

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/maddinaresh0520-hue/Chatbot-Agentic.git
```

### 2. Navigate to the Project Directory

```bash
cd Chatbot-Agentic
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

Make sure Node.js and NPX are installed for launching the YouTube MCP server.

## Environment Variables

Create a `.env` file in the project root directory.

```env
GOOGLE_API_KEY=your_google_api_key

YOUTUBE_API_KEY=your_youtube_api_key
YOUTUBE_API_KEY2=your_second_youtube_api_key
YOUTUBE_API_KEY3=your_third_youtube_api_key

YOUTUBE_TRANSCRIPT_LANG=en
```

Add other environment variables required by your local MCP tools and stock market integration.

**Security:** Never upload your `.env` file or API keys to GitHub. Add `.env` to `.gitignore`.

## Running the Application

Start the Streamlit application from the project root directory:

```bash
streamlit run frontend/app.py
```

The application will launch in your browser.

## Results

The project brings together multiple AI capabilities in a single agent-based application.

- Built an Agentic AI chatbot using LangGraph.
- Integrated Google Gemini for LLM-based reasoning and response generation.
- Connected multiple MCP servers using LangChain MCPAdapter.
- Integrated YouTube-related functionality through an MCP server.
- Added web search and stock-related tools.
- Integrated a custom RAG tool for document-based question answering.
- Implemented modular agent workflow and persistent conversation management.

## Future Improvements

- Add more MCP servers and external tools.
- Improve agent planning and multi-step execution.
- Enhance RAG retrieval and document processing.
- Implement authentication and user management.
- Deploy the application to a cloud platform.
- Add monitoring and evaluation for agent performance.

## Author

**Naresh Maddi**

- GitHub: https://github.com/maddinaresh0520-hue
- LinkedIn: https://www.linkedin.com/in/naresh-maddi-b89787292

