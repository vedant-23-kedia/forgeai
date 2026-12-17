"""Streamlit front end for ForgeAI.   streamlit run app.py

Tab 1 builds an agent (brief + folder -> requirements you can edit -> generation).
Tab 2 chats with any agent_definition.json found under runs/.
Needs a local ollama with the model pulled; it will not work on hosts that cannot run ollama.
"""
import json
import time
from pathlib import Path

import streamlit as st

from forgeai import factory, intake
from forgeai.llm import DEFAULT_MODEL, LLM, Budget
from forgeai.runtime import Agent

ROOT = Path(__file__).parent
st.set_page_config(page_title="ForgeAI", layout="wide")
st.title("ForgeAI")
st.caption("one paragraph + a folder of documents in, a tested agent and an honest report out")

model = st.sidebar.text_input("Ollama model", DEFAULT_MODEL)
budget_min = st.sidebar.number_input("Time budget (minutes, 0 = none)", 0, 240, 0)
tournament = st.sidebar.checkbox("Prompt tournament (3 candidates)", value=False)
llm_probe = LLM(model=model)
if not llm_probe.alive():
    st.sidebar.error(f"Ollama not reachable or {model} not pulled")

tab_build, tab_chat = st.tabs(["Build an agent", "Chat with an agent"])

# ------------------------------------------------------------------ build
with tab_build:
    brief = st.text_area("Brief", height=120, placeholder="I need an assistant that answers HR policy questions for shore staff...")
    docs_dir = st.text_input("Folder with documents (pdf / txt / md / csv)", str(ROOT / "demos" / "hr_policy" / "docs"))
    run_name = st.text_input("Run name", "my_run")
    out_dir = ROOT / "runs" / run_name

    if st.button("1. Read the brief and draft requirements", disabled=not brief.strip()):
        llm = LLM(model=model, cache_dir=ROOT / "runs" / ".llm_cache")
        with st.status("Interviewing + checking groundability...") as status:
            from forgeai import docs as docmod
            prof = docmod.profile(docmod.load_folder(docs_dir))
            st.session_state["questions"] = intake.propose_questions(brief, prof, llm)
            st.session_state["draft"] = None
            status.update(label="Questions ready", state="complete")

    if st.session_state.get("questions") and not st.session_state.get("draft"):
        st.subheader("Clarifying questions")
        answers = {}
        for i, q in enumerate(st.session_state["questions"]):
            answers[q] = st.text_input(q, key=f"ans{i}")
        if st.button("2. Draft requirements"):
            llm = LLM(model=model, cache_dir=ROOT / "runs" / ".llm_cache")
            qa = [{"question": q, "answer": a.strip() or "No preference.", "basis": "requester" if a.strip() else "assumption"}
                  for q, a in answers.items()]
            with st.status("Drafting requirements, choosing tools, checking groundability...") as status:
                state = factory.draft_requirements(brief, docs_dir, out_dir, llm, qa=qa, log=lambda m: st.write(m))
                st.session_state["draft"] = state
                status.update(label="Draft ready", state="complete")

    state = st.session_state.get("draft")
    if state:
        if state["ground"]["abort"]:
            st.error("The documents cannot support most of this brief. Nothing will be generated.")
            for u in state["ground"]["unsupported"]:
                st.write(f"- **{u['topic']}**: {u['reason']}")
        else:
            for u in state["ground"]["unsupported"]:
                st.warning(f"Not supported by the documents: **{u['topic']}** - {u['reason']} (the agent will refuse this)")
            st.write("Tools attached:", ", ".join(state["tool_sel"]["tools"]) or "none")
            st.subheader("Requirements (edit if you want, then approve)")
            edited = st.text_area("requirements.json", json.dumps(state["req"], indent=2), height=400)
            if st.button("3. Approve and build the agent"):
                try:
                    state["req"] = json.loads(edited)
                except json.JSONDecodeError as e:
                    st.error(f"that is not valid json: {e}")
                    st.stop()
                llm = LLM(model=model, cache_dir=ROOT / "runs" / ".llm_cache",
                          budget=Budget(0, budget_min * 60))
                log_box = st.empty()
                lines = []

                def log(m):
                    lines.append(m)
                    log_box.code("\n".join(lines[-25:]))
                state["t_start"] = time.time()
                run = factory.build_agent(state, llm, tournament=tournament, log=log)
                st.success("Done")
                st.session_state["last_run"] = str(out_dir)

    last = st.session_state.get("last_run") or (str(out_dir) if (out_dir / "REPORT.md").exists() else None)
    if last and (Path(last) / "REPORT.md").exists():
        st.subheader("Report")
        st.markdown((Path(last) / "REPORT.md").read_text(encoding="utf-8"))

# ------------------------------------------------------------------ chat
with tab_chat:
    defs = sorted((ROOT / "runs").glob("*/agent_definition.json"))
    if not defs:
        st.info("No agents yet. Build one in the first tab or run the factory from the command line.")
    else:
        pick = st.selectbox("Agent", defs, format_func=lambda p: p.parent.name)
        if st.session_state.get("loaded") != str(pick):
            st.session_state["loaded"] = str(pick)
            st.session_state["agent"] = Agent.from_file(pick, LLM(model=model))
            st.session_state["history"] = []
            st.session_state["chat"] = []
        agent = st.session_state["agent"]
        st.caption(f"{agent.d['name']} - tools: {', '.join(agent.d['tools']) or 'none'} - {len(agent.chunks)} chunks")
        for role, text in st.session_state["chat"]:
            st.chat_message(role).write(text)
        q = st.chat_input("Ask the agent something")
        if q:
            st.chat_message("user").write(q)
            res = agent.ask(q, st.session_state["history"])
            msg = f"**[{res.status}]** {res.answer}"
            if res.sources:
                msg += "\n\n" + "\n".join(f"- _{s['doc']}_: \"{s['quote']}\"" for s in res.sources)
            st.chat_message("assistant").write(msg)
            st.session_state["chat"] += [("user", q), ("assistant", msg)]
            st.session_state["history"].append((q, res.answer))
