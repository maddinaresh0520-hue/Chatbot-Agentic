
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


# ***************************************
# SQLite Database Connection
# ***************************************

conn = sqlite3.connect(
    database="chatbot_db",
    check_same_thread=False
)


# ***************************************
# LangGraph Checkpointer
# ***************************************

checkpointers = SqliteSaver(
    conn=conn
)


# ***************************************
# Retrieve All Conversation Thread IDs
# ***************************************

def retrive_all_thread_id():

    all_tread_id = set()

    for checkpointer in checkpointers.list(None):

        all_tread_id.add(
            checkpointer.config['configurable']['thread_id']
        )

    return list(all_tread_id)
