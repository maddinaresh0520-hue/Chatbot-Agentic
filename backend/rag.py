import hashlib
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.prebuilt import ToolRuntime
from langchain_core.documents import Document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

load_dotenv(PROJECT_ROOT / ".env")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


def _collection_name(thread_id: str) -> str:
    """Create a valid, consistent Chroma collection name for this chat."""
    thread_hash = hashlib.sha256(str(thread_id).encode("utf-8")).hexdigest()[:32]
    return f"chat_gemini001_{thread_hash}"


def _get_collection(thread_id: str) -> Chroma:
    return Chroma(
        collection_name=_collection_name(thread_id),
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

from langchain_core.documents import Document

def ingest_text(text: str, thread_id: str, source: str) -> dict:
    """Save text such as a transcript or notes in this chat's Chroma collection."""
    if not text.strip():
        raise ValueError("There is no text to save.")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    ).split_documents([
        Document(
            page_content=text,
            metadata={"thread_id": str(thread_id), "source": source},
        )
    ])

    content_hash = hashlib.sha256(
        f"{thread_id}:{source}:{text}".encode("utf-8")
    ).hexdigest()
    ids = [f"{content_hash}_{index}" for index in range(len(chunks))]

    _get_collection(thread_id).add_documents(documents=chunks, ids=ids)

    return {"source": source, "chunks": len(chunks)}


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: str) -> dict:
    """Split a PDF into chunks and save them in this chat's Chroma collection."""
    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        pages = PyPDFLoader(temp_path).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(pages)

        if not chunks:
            raise ValueError("No readable text was found in the PDF.")

        file_hash = hashlib.sha256(file_bytes).hexdigest()
        ids = []

        for index, chunk in enumerate(chunks):
            page = chunk.metadata.get("page", 0)
            chunk.metadata = {
                "thread_id": str(thread_id),
                "source": filename,
                "page": int(page) if str(page).isdigit() else 0,
            }
            ids.append(f"{file_hash}_{index}")

        collection = _get_collection(thread_id)
        collection.add_documents(documents=chunks, ids=ids)

        return {
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks),
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


@tool
def rag_tool(query: str, runtime: ToolRuntime) -> dict:
    """Find relevant passages in PDFs uploaded to the current chat."""
    thread_id = runtime.config.get("configurable", {}).get("thread_id")

    if not thread_id:
        return {"error": "The current chat thread ID is unavailable."}

    matches = _get_collection(str(thread_id)).similarity_search(query, k=4)

    if not matches:
        return {
            "error": "No PDF is indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    return {
        "query": query,
        "matches": [
            {
                "source": document.metadata.get("source"),
                "page": int(document.metadata.get("page", 0)) + 1,
                "content": document.page_content,
            }
            for document in matches
        ],
    }