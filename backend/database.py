from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "chatbot_db"


def open_checkpointer():
    return AsyncSqliteSaver.from_conn_string(str(DB_PATH))


async def retrive_all_thread_id():
    """Return unique thread IDs stored in the checkpoint database."""
    thread_ids = set()

    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        async for checkpoint in checkpointer.alist(None):
            thread_id = checkpoint.config.get("configurable", {}).get("thread_id")
            if thread_id:
                thread_ids.add(thread_id)

    return list(thread_ids)


async def clear_database():
    """Delete all saved conversation threads."""
    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        thread_ids = set()

        async for checkpoint in checkpointer.alist(None):
            thread_id = checkpoint.config.get("configurable", {}).get("thread_id")
            if thread_id:
                thread_ids.add(thread_id)

        for thread_id in thread_ids:
            await checkpointer.adelete_thread(thread_id)