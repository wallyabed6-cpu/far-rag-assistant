"""Run with python -m streamlit run app.py."""

from html import escape
from pathlib import Path

import streamlit as st
from chromadb.errors import NotFoundError

from rag import answer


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


def main():
    st.set_page_config(page_title="FAR / DFARS Assistant", page_icon="📖")
    st.html(Path(__file__).with_name("style.css"))
    st.html("""
        <header class="mast">
            <div class="label">Title 48 · Federal acquisition regulations</div>
            <h1>FAR / DFARS Assistant</h1>
            <div>Study tool, not legal advice. Check the linked sections before relying on an answer.</div>
        </header>
    """)

    if "history" not in st.session_state:
        st.session_state.history = []
    history = st.session_state.history
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    mode = left.selectbox("Search mode", ["Hybrid", "Vector", "BM25"],
                          help="Hybrid combines vector similarity with BM25 keyword matching.")
    if right.button("New chat", icon=":material/add:", width="stretch"):
        history.clear()

    question = st.chat_input("Ask a question or enter a section number")
    question = question or st.session_state.pop("example", None)
    if not history and not question:
        st.html("""
            <div class="intro">
                <h2>What would you like to check?</h2>
                Ask a complete question each time. Each search uses only your latest message.
            </div>
        """)
        examples = ["How must contracting officers treat contractors?", "FAR 15.304"]
        for example in examples:
            st.button(example, icon=":material/north_east:", width="stretch",
                      on_click=use_example, args=(example,))
    st.caption("Local Ollama  ·  eCFR edition of December 22, 2026")

    # render saved answers without running the model again
    for prompt, search, result in history:
        st.html(f'<div class="question">{escape(prompt)}</div>')
        show_result(result, search)

    if question and question.strip():
        question = question.strip()
        st.html(f'<div class="question">{escape(question)}</div>')
        try:
            with st.spinner("Checking the local FAR and DFARS passages…"):
                result = answer(question, mode=mode.lower())
        except (FileNotFoundError, NotFoundError):
            st.error("Missing local data. Run scripts/02_chunk.py and scripts/03_index.py, then retry.")
            return
        except (OSError, RuntimeError, ValueError):
            st.error("Search failed. Check Ollama, the installed models and the indexes in data_notes.md.")
            return
        history.append((question, mode, result))
        show_result(result, mode)


main()
