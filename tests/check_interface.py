"""Check the Streamlit interface without starting Ollama."""

import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import ABSTAIN
from rag import answer


def html(app):
    return "\n".join(element.value for element in app.get("html"))


def main():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert "Study tool, not legal advice" in html(app)

    # run the real answer checks against a small, fixed retrieval
    url = "https://www.ecfr.gov/on/2026-12-22/title-48/section-1.602-2"
    row = {"chunk_id": "FAR:1.602-2:1", "citation": "FAR 1.602-2",
           "regulation": "FAR", "section": "1.602-2",
           "section_title": "Responsibilities.", "source_url": url,
           "text": "Ensure that contractors receive impartial, fair, and equitable treatment."}
    claim = {"claim": "Treat contractors fairly.", "source": 1,
             "evidence": "impartial, fair, and equitable treatment"}
    with patch("rag.retrieve", return_value=[row]), patch("rag.generate_claims", return_value=[claim]):
        result = answer("FAR 1.602-2")

    with patch("rag.answer", return_value=result) as ask:
        app.chat_input[0].set_value("FAR 1.602-2").run()
        ask.assert_called_once_with("FAR 1.602-2", mode="hybrid")
        assert not app.exception
        page = html(app)
        assert claim["claim"] in page and claim["evidence"] in page
        assert f'href="{url}"' in page and "FAR 1.602-2 ↗" in page
        assert app.expander[0].label == "Retrieved passages (1)"
        assert row["text"] in page and "· Cited" in page

        # a widget rerun must not regenerate the first answer
        app.selectbox[0].select("BM25").run()
        assert ask.call_count == 1
        assert "Hybrid search" in html(app)
        ask.return_value = answer("...")
        app.chat_input[0].set_value("<b>test</b>").run()
        ask.assert_called_with("<b>test</b>", mode="bm25")
        assert "&lt;b&gt;test&lt;/b&gt;" in html(app)
        assert app.text[0].value == ABSTAIN
        assert "Needs human review" in app.warning[0].value
        assert len(app.expander) == 1

        # weak matches stay visible even when no claim was accepted
        with patch("rag.retrieve", return_value=[row]):
            ask.return_value = answer("capital of France", mode="bm25")
        app.chat_input[0].set_value("capital of France").run()
        assert "too weak" in app.warning[1].value
        assert len(app.expander) == 2
        assert html(app).count(row["text"]) == 2
        assert html(app).count("· Cited") == 1

        app.button[0].click().run()
        assert not app.session_state.history and not app.warning
        ask.side_effect = FileNotFoundError()
        app.button[1].click().run()
        assert "Missing local data" in app.error[0].value
        assert not app.session_state.history and not app.exception

    print("Verified citations, passages, search modes, review, reset and missing data.")


if __name__ == "__main__":
    main()
