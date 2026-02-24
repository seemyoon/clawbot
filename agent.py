from typing import Any
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

load_dotenv()

import config
from memory import VectorDB
from tools import ALL_TOOLS, TOOL_MAP, load_todos


class Agent:
    def __init__(self, ollama_model: str = config.OLLAMA_MODEL):
        self.ollama_model = ollama_model
        self.vectorDB = VectorDB()

    def run(self, user_input: str, state: Any) -> tuple[str, list[dict]]:

        monologue: list[dict] = []

        memories = self.vectorDB.query(user_input, top_k=3)
        memory_context = (
            "\n".join(f"• {memory}" for memory in memories) if memories else ""
        )

        llm = ChatOllama(
            model=config.OLLAMA_MODEL,
            temperature=config.OLLAMA_MODEL_TEMPERATURE
        )

        llm_with_tools = llm.bind_tools(ALL_TOOLS)

        system_msg = SystemMessage(
            content=self._build_system_prompt(state, memory_context)
        )
        history = self._build_history(state.messages)
        messages = [system_msg] + history + [HumanMessage(content=user_input)]

        for iteration in range(config.MAX_LOOP):
            response: AIMessage = llm_with_tools.invoke(messages)

            step: dict = {
                "step": iteration + 1,
                "thought": self._extract_thought(response, iteration),
                "tool": None,
                "observation": None,
            }

            if not response.tool_calls:
                answer = response.content.strip()
                monologue.append({**step, "answer": answer})
                self._maybe_save_memory(user_input, answer)
                return answer, monologue

            messages.append(response)

            for tc in response.tool_calls:
                tool_name = tc["name"]
                tool_args = tc["args"]

                monologue_entry = {
                    **step,
                    "tool": tool_name,
                    "args": tool_args,
                }

                if tool_name in TOOL_MAP:
                    try:
                        observation = TOOL_MAP[tool_name].invoke(tool_args)
                    except Exception as exc:
                        observation = f"Tool error: {exc}"
                else:
                    observation = f"Unknown tool: {tool_name}"

                monologue_entry["observation"] = observation
                monologue.append(monologue_entry)

                messages.append(
                    ToolMessage(
                        content=str(observation),
                        tool_call_id=tc["id"],
                    )
                )

        fallback = (
            "I ran into a bit of trouble working that out. "
            "Could you rephrase or give me more detail?"
        )
        monologue.append({
            "step": config.MAX_LOOP + 1,
            "thought": "loop_exhausted",
            "answer": fallback,
        })
        return fallback, monologue

    def _maybe_save_memory(self, user_input: str, answer: str) -> None:
        saved_categories = set()

        for text, source in [(user_input, "user_input"), (answer, "answer")]:
            lower = text.lower()

            for category, keywords in config.MEMORY_PATTERNS.items():
                if category in saved_categories:
                    continue

                if any(keyword in lower for keyword in keywords):
                    self.vectorDB.save(
                    f"User said: {user_input}\nAgent responded: {answer}",
                    metadata={"source": source, "category": category}
                )
                saved_categories.add(category)



    def check_proactive_todos(self) -> str | None:
        todos = load_todos()
        undone = [todo for todo in todos if not todo["done"]]

        if not undone:
            return None

        first = undone[0]["task"]
        count = len(undone)

        if count == 1:
            return f"Hey! I noticed there's still an unfinished task: **\"{first}\"**. Want me to work on it now?"
        return f"Hey! You have **{count} unfinished tasks**, including: **\"{first}\"**. Shall I start on any of them?"


    @staticmethod
    def _build_system_prompt(state: Any, memory_context: str) -> str:
        persona_block = (
            f"You are {state.agent_name}, a {state.agent_role}.\n"
            f"The user's name is {state.user_name}.\n"
            f"User info: {state.user_info or 'None provided.'}\n"
            f"Special instructions: {state.agent_instructions}\n"
        )

        memory_block = ""
        if memory_context:
            memory_block = (
                "\n## What you already know about this user\n"
                f"{memory_context}\n"
            )

        tool_guidance = (
            "\n## Tool use guidance\n"
            "- Use `web_search` only when you need information you don't have.\n"
            "- Use `todo_list` before adding or completing tasks.\n"
            "- Use `todo_add` to add a task the user explicitly requests.\n"
            "- Use `todo_done` when the user says a task is finished.\n"
            "- If you do NOT need a tool, reply directly to the user.\n"
        )

        return persona_block + memory_block + tool_guidance

    def _extract_thought(self, response: AIMessage, iteration: int) -> str:
        if response.tool_calls:
            tool_names = [tool_call["name"] for tool_call in response.tool_calls]
            return f"Iteration {iteration + 1}: decided to use tool(s): {', '.join(tool_names)}"
        return f"Iteration {iteration + 1}: no tool needed, answering directly"

    def _build_history(self, messages: list[dict]) -> list:
        history = []
        for message in messages[-config.SHORT_TERM_WINDOW:-1]:
            if message["role"] == "user":
                history.append(HumanMessage(content=message["content"]))
            elif message["role"] == "assistant":
                history.append(AIMessage(content=message["content"]))
        return history


agent = Agent()