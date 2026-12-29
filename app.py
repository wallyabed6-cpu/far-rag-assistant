"""Run with python -m streamlit run app.py."""

from html import escape
from pathlib import Path
from sqlite3 import Error as DatabaseError

import streamlit as st
from chromadb.errors import NotFoundError

from config import MODE, USE_MINILM_LOCALLY
from demo import MAX_QUESTION, reserve_question
from rag import answer


EXAMPLES = [
    "How must contracting officers treat contractors?",
    "When is a small business subcontracting plan required?",
    "How soon must a contractor report a cyber incident to DoD?",
    "What limits an officer’s authority to bind the Government?",
]


REASONS = {
    "no_results": "No passages matched this question.",
    "low_confidence": "The retrieved passages were too weak a match.",
    "model_abstained": "The model found no answer in the passages.",
    "invalid_output": "The model returned an incomplete or unreadable answer.",
    "invalid_evidence": "A claim or its supporting quote failed verification.",
}


def source_link(row):
    # only link to the official source in the local dataset
    label = escape(row["citation"])
    url = row["source_url"]
    if not url.startswith("https://www.ecfr.gov/"):
        return label
    return (f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
            f'{label} ↗</a>')


def show_result(result, mode):
    st.html(f'<div class="label">Assistant · {mode} search</div>')
    cited = set()
    if result["needs_human_review"]:
        st.text(result["answer"])
        reason = REASONS[result["abstain_reason"]]
        st.warning(f"**Needs human review** · {reason}")
    else:
        # keep each claim next to its citation and exact supporting words
        for item in result["evidence"]:
            cited.add(item["chunk_id"])
            st.html(f'<div class="claim">{escape(item["claim"])} {source_link(item)}</div>'
                    f'<blockquote>“{escape(item["quote"])}”</blockquote>')

    chunks = result["chunks"]
    if not chunks:
        return
    with st.expander(f"Retrieved passages ({len(chunks)})"):
        for rank, row in enumerate(chunks, start=1):
            tag = " · Cited" if row["chunk_id"] in cited else ""
            title = escape(row["section_title"])
            st.html(f'<div class="passage"><b>{rank}. {source_link(row)}{tag}</b>'
                    f'<br>{title}</div><div class="excerpt">{escape(row["text"])}</div>')


def use_example(question):
    st.session_state.example = question


def settings():
    # read the hosted key only when the deployment opts in
    try:
        mode = st.secrets.get("APP_MODE", MODE)
        key = st.secrets.get("OPENAI_API_KEY", "") if mode == "demo" else ""
    except FileNotFoundError:
        mode, key = MODE, ""
    return mode, key


def examples(demo):
    if demo:
        columns = st.columns(2)
        for i, prompt in enumerate(EXAMPLES):
            columns[i % 2].button(prompt, icon=":material/north_east:", width="stretch", wrap=True,
                                  on_click=use_example, args=(prompt,))
        question = "What is the capital of France?"
        st.button(f"Try an out-of-scope question · {question}", width="stretch",
                  icon=":material/help_outline:", on_click=use_example, args=(question,))
    else:
        for prompt in [EXAMPLES[0], "FAR 15.304"]:
            st.button(prompt, icon=":material/north_east:", width="stretch",
                      on_click=use_example, args=(prompt,))


def main():
    st.set_page_config(page_title="FAR / DFARS Assistant", page_icon="📖")
    st.html(Path(__file__).with_name("style.css"))
    deployment, key = settings()
    demo = deployment == "demo"
    note = "Study tool, not legal advice. Check the linked sections before relying on an answer."
    if demo:
        note = "Demo study tool, not legal advice."
    st.html(f"""
        <header class="mast">
            <div class="label">Title 48 · Federal acquisition regulations</div>
            <h1>FAR / DFARS Assistant</h1>
            <div><strong>{note}</strong></div>
        </header>
    """)

    if deployment not in ("local", "demo"):
        st.error("Choose local or demo for APP_MODE.")
        return
    if demo:
        st.html('<div class="privacy">Use only public information. Questions and retrieved '
                'passages may be sent to OpenAI.</div>')
        if not isinstance(key, str) or not key.strip():
            st.warning("The demo is waiting for the owner to configure Streamlit secrets.")
            return

    if "history" not in st.session_state:
        st.session_state.history = []
    history = st.session_state.history
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    mode = left.selectbox("Search mode", ["Hybrid", "Vector", "BM25"],
                          help="Hybrid combines vector similarity with BM25 keyword matching.")
    if right.button("New chat", icon=":material/add:", width="stretch"):
        history.clear()

    question = st.chat_input("Ask a question or enter a section number",
                             max_chars=MAX_QUESTION if demo else None)
    question = question or st.session_state.pop("example", None)
    if not history and not question:
        st.html("""
            <div class="intro">
                <h2>What would you like to check?</h2>
                Ask a complete question each time. Each search uses only your latest message.
            </div>
        """)
        with st.container(key="starters"):
            examples(demo)
    engine = "Hosted demo · MiniLM" if demo else "Local Ollama"
    st.caption(f"{engine}  ·  eCFR edition of December 22, 2026")

    # render saved answers without running the model again
    for prompt, search, result in history:
        st.html(f'<div class="question">{escape(prompt)}</div>')
        show_result(result, search)

    if question and question.strip():
        question = question.strip()
        st.html(f'<div class="question">{escape(question)}</div>')
        try:
            if demo:
                if len(question) > MAX_QUESTION:
                    st.warning(f"Please use at most {MAX_QUESTION} characters.")
                    return
                if not reserve_question():
                    st.warning("Demo limit reached for today. Please try again after midnight UTC.")
                    return
            with st.spinner("Checking FAR and DFARS passages…"):
                if demo:
                    result = answer(question, mode=mode.lower(), demo_key=key.strip())
                elif USE_MINILM_LOCALLY:
                    result = answer(question, mode=mode.lower(), portable=True)
                else:
                    result = answer(question, mode=mode.lower())
        except (FileNotFoundError, NotFoundError):
            if demo or USE_MINILM_LOCALLY:
                st.error("The prebuilt search index is unavailable. See DEPLOY.md.")
            else:
                st.error("Missing local data. Run scripts/02_chunk.py and scripts/03_index.py, then retry.")
            return
        except (OSError, RuntimeError, ValueError, DatabaseError):
            if demo:
                st.error("The demo is temporarily unavailable. Please try again later.")
            else:
                st.error("Search failed. Check Ollama, the installed models and the indexes in data_notes.md.")
            return
        history.append((question, mode, result))
        if demo:
            del history[:-8]
        show_result(result, mode)


main()
