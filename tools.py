import sqlite3
from langchain_core.tools import tool
from dotenv import load_dotenv
from langchain_tavily import TavilySearch

import os

load_dotenv()  

import config

tavily = TavilySearch(max_results=config.MAX_TAVILY_SEARCH_RESULTS)


def get_connection() -> sqlite3.Connection:
    os.makedirs("data", exist_ok=True)
    connection = sqlite3.connect(config.TODO_DB)
    connection.execute("""
      CREATE TABLE IF NOT EXISTS todos (
          id   INTEGER PRIMARY KEY AUTOINCREMENT,
          task TEXT    NOT NULL,
          done INTEGER NOT NULL DEFAULT 0
      )
  """)

    connection.commit()

    return connection


def load_todos() -> list:
    with get_connection() as connection:
        rows = connection.execute("""SELECT id, task, done FROM todos""").fetchall()

    return [{"id": row[0], "task": row[1], "done": bool(row[2])} for row in rows]


@tool
def web_search(query: str) -> str:
    """
    Search the internet for up-to-date information.
    Use this when the user asks about news, current events, weather,
    prices, or anything that requires fresh data.

    Args:
        query: A concise search query string.

    Returns:
        A short summary of the top search results.
    """
    try:
        results = tavily.invoke(query)

        if not isinstance(results, dict):
            return str(results)

        items = results.get("results", [])

        if items:
            lines = [
                f"- [{r.get('url', '')}] {r.get('content', '')}"
                for r in items
            ]
            return "\n".join(lines)

        answer = results.get("answer")
        return answer if answer else "No results found."

    except Exception as exc:
        return f"Search failed: {exc}"

@tool
def todo_add(task: str) -> str:
    """
    Add a new task to the user's to-do list.

    Args:
        task: A short description of the task to add.

    Returns:
        Confirmation that the task was added.
    """
    with get_connection() as connection:
        connection.execute("INSERT INTO todos (task, done) VALUES (?, 0)", (task,))
        connection.commit()
    return f"Added task: \"{task}\""


@tool
def todo_list() -> str:
    """
    Read and return the current to-do list.
    Use this to check what tasks exist before deciding what to do.

    Returns:
        A formatted list of all tasks with their completion status.
    """
    todos = load_todos()
    if not todos:
        return "The to-do list is empty."

    lines = [
        f"[{'x' if todo['done'] else ' '}] {todo['id']}. {todo['task']}"
        for todo in todos
    ]
    return "\n".join(lines)


@tool
def todo_done(index: int) -> str:
    """
    Mark a task as completed by its ID number.
    Always call todo_list first if you are unsure of the task ID.

    Args:
        index: The task ID to mark as done (from todo_list).

    Returns:
        Confirmation message.
    """
    with get_connection() as conn:
        row = conn.execute(
            "SELECT task FROM todos WHERE id = ?", (index,)
        ).fetchone()
        if not row:
            return f"No task found with ID {index}. Use todo_list to see current tasks."
        conn.execute("UPDATE todos SET done = 1 WHERE id = ?", (index,))
        conn.commit()
    return f"Marked task {index} (\"{row[0]}\") as done."


# exports

ALL_TOOLS = [web_search, todo_add, todo_list, todo_done]
TOOL_MAP = {tool.name: tool for tool in ALL_TOOLS}

if __name__ == "__main__":
    result = web_search.invoke({"query": "sweet savory pancake recipes"})
    print(result)