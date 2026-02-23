import streamlit as st
from agent import agent
from tools import load_todos
from memory import VectorDB
import config

st.set_page_config(
    page_title="OpenClaw Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session():
    defaults = {
        "user_name": "User",
        "user_info": "",
        "agent_name": "Claw",
        "agent_role": "Personal Assistant",
        "agent_instructions": "You are a helpful, friendly, and proactive assistant.",
        "ollama_model": config.OLLAMA_MODEL,
        "messages": [],
        "monologue": [],
        "proactive_shown": False,
        "profile_saved": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session()

db = VectorDB()

with st.sidebar:
    st.title("OpenClaw ⚙️")
    st.caption("Configure your agent below.")
    st.divider()

    st.subheader("👤 User Profile")

    prev_name = st.session_state.user_name
    prev_info = st.session_state.user_info

    new_name = st.text_input("Your Name", value=prev_name)
    new_info = st.text_area(
        "About You (optional)",
        value=prev_info,
        height=80,
        placeholder="e.g. Software engineer, likes hiking, based in Berlin",
    )

    if new_name != prev_name or new_info != prev_info:
        st.session_state.user_name = new_name
        st.session_state.user_info = new_info
        st.session_state.profile_saved = False
    st.divider()

    st.subheader("🤖 Agent Persona")
    st.session_state.agent_name = st.text_input("Agent Name", value=st.session_state.agent_name)
    role_options = ["Personal Assistant", "Grumpy Coder", "Research Assistant", "Life Coach", "Custom…"]
    selected_role = st.selectbox("Role", options=role_options, index=0)
    if selected_role == "Custom…":
        st.session_state.agent_role = st.text_input("Custom role", value=st.session_state.agent_role)
    else:
        st.session_state.agent_role = selected_role
    st.session_state.agent_instructions = st.text_area(
        "System Instructions",
        value=st.session_state.agent_instructions,
        height=120,
        placeholder="Describe how the agent should behave…",
    )
    st.divider()

    st.subheader("🧠 Model")
    model_options = ["qwen2.5:3b", "qwen2.5:7b", "llama3.1", "mistral", "gemma:2b"]
    st.session_state.ollama_model = st.selectbox(
        "Ollama Model",
        options=model_options,
        index=model_options.index(config.OLLAMA_MODEL),

    )
    st.caption(f"Run `ollama pull {config.OLLAMA_MODEL}` before starting.")
    st.divider()

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.monologue = []
        st.session_state.proactive_shown = False
        st.rerun()

if (
        st.session_state.user_name
        and st.session_state.user_name != "User"
        and not st.session_state.profile_saved
):
    db.delete_by_category("identity")

    db.save(
        f"The user's name is {st.session_state.user_name}. "
        f"Additional info: {st.session_state.user_info or 'none provided.'}",
        metadata={
            "source": "profile",
            "category": "identity",
        },
    )

    st.session_state.profile_saved = True

tab_agent, tab_debug = st.tabs(["🦾 Agent", "🔬 Under the Hood"])

with tab_agent:
    col_chat, col_todo = st.columns([3, 1], gap="large")

    with col_todo:
        st.subheader("📋 To-Do Board")
        todos = load_todos()
        pending = [t for t in todos if not t["done"]]
        done = [t for t in todos if t["done"]]

        if not todos:
            st.info("No tasks yet.\nAsk the agent to add some!")
        else:
            if pending:
                st.markdown("**🔲 Pending**")
                for t in pending:
                    st.markdown(f"- {t['task']}")
            if done:
                st.markdown("**✅ Done**")
                for t in done:
                    st.markdown(f"- ~~{t['task']}~~")
            st.divider()
            st.caption(f"{len(pending)} pending · {len(done)} done")

    with col_chat:
        st.title(f"🦾 {st.session_state.agent_name}")
        st.caption(f"Role: *{st.session_state.agent_role}* · Model: `{st.session_state.ollama_model}`")

        if not st.session_state.proactive_shown:
            st.session_state.proactive_shown = True
            proactive_msg = agent.check_proactive_todos()
            if proactive_msg:
                st.session_state.messages.append({"role": "assistant", "content": proactive_msg})

        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        if prompt := st.chat_input(f"Message {st.session_state.agent_name}…"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(prompt)

            with chat_container:
                with st.chat_message("assistant"):
                    with st.spinner(f"{st.session_state.agent_name} is thinking…"):
                        try:
                            answer, monologue = agent.run(prompt, st.session_state)
                        except Exception as exc:
                            answer = f"⚠️ Something went wrong: `{exc}`\n\nMake sure Ollama is running and the model is pulled."
                            monologue = []
                    st.markdown(answer)

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.monologue = monologue
            st.rerun()

with tab_debug:
    st.title("🔬 Under the Hood")
    st.caption("Inspect the agent's working memory, long-term storage, and last reasoning trace.")

    sub_wm, sub_lt, sub_mono = st.tabs(
        ["🧠 Working Memory", "💾 Long-Term Storage", "💭 Internal Monologue"]
    )

    with sub_wm:
        st.subheader("Active Context Window")
        st.caption("Raw messages currently sent to Ollama on every request.")
        msgs = st.session_state.get("messages", [])
        if not msgs:
            st.info("No messages yet. Start a conversation on the Agent tab.")
        else:
            st.metric("Messages in context", len(msgs))
            st.divider()
            for i, m in enumerate(msgs):
                icon = {"user": "🟦", "assistant": "🟩", "system": "🟨"}.get(m["role"], "⬜")
                with st.expander(f"{icon} [{i + 1}] {m['role'].upper()}", expanded=(i == len(msgs) - 1)):
                    st.text(m["content"])

    # ── Long-Term Storage ─────────────────────────────────────────────────────
    with sub_lt:
        st.subheader("Vector Database (ChromaDB)")
        st.caption("Everything the agent has decided to remember from past conversations.")
        count = db.memory_count()
        st.metric("Stored memory chunks", count)

        if count == 0:
            st.info("No memories stored yet. The agent saves important user facts automatically.")
        else:
            data = db.get_all_memories()
            docs = data.get("documents", [])
            metas = data.get("metadatas", [])
            st.divider()
            for i, (doc, meta) in enumerate(zip(docs, metas)):
                ts = meta.get("timestamp", "—")
                category = meta.get("category", "—")
                with st.expander(f"📌 Memory #{i + 1}  ·  {ts}  ·  {category}"):
                    st.write(doc)

            st.divider()
            st.subheader("🔍 Relevance Query Tester")
            test_query = st.text_input("Query:", placeholder="e.g. What does the user like?")
            if test_query:
                results = db.query_memories_with_scores(test_query, n=5)
                if results:
                    for doc, score, meta in results:
                        col1, col2 = st.columns([4, 1])
                        with col1:
                            st.success(doc)
                        with col2:
                            st.metric("Relevance", f"{max(0, round(score * 100, 1))}%")
                else:
                    st.warning("No relevant memories found.")

    # ── Internal Monologue ────────────────────────────────────────────────────
    with sub_mono:
        st.subheader("Agent's Last Reasoning Trace")
        st.caption("Step-by-step Thought → Tool → Observation → Answer loop.")
        monologue = st.session_state.get("monologue", [])
        if not monologue:
            st.info("No reasoning trace yet. Send a message to the agent first.")
        else:
            for step in monologue:
                has_tool = bool(step.get("tool"))
                tool_used = step.get("tool") or "—"
                header = f"Step {step.get('step', '?')}"
                header += f"  🔧 Tool: `{tool_used}`" if has_tool else "  ✅ Final Answer"
                with st.expander(header, expanded=True):
                    if step.get("thought"):
                        st.info(f"💭 **Thought:** {step['thought']}")
                    if has_tool:
                        st.markdown(f"**⚙️ Args:** `{step.get('args', {})}`")
                        if step.get("observation"):
                            st.markdown("**👁️ Observation:**")
                            st.code(str(step["observation"]), language="text")
                    if step.get("answer"):
                        st.success(f"💬 **Answer:** {step['answer']}")
