"""Run the demo with real retrieval and a simulated hosted response."""

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import demo
import portable
import rag
from config import ABSTAIN, DEMO_MODEL
from portable import MODEL, embed_cpu, load_index


def check_incomplete_bundle(temp):
    folder = Path(temp) / "broken"
    folder.mkdir()
    (folder / "part-00").write_bytes(b"incomplete")
    folder.with_suffix(".sha256").write_text("0" * 64)
    with patch.object(portable, "BUNDLE", folder):
        try:
            load_index()
        except ValueError as error:
            assert "incomplete" in str(error)
        else:
            raise AssertionError("Accepted an incomplete archive")


def check_index():
    folder, rows = load_index()
    collection = rag.load_vectors(folder, MODEL)
    ids, bm25 = rag.load_bm25(folder)
    assert list(rows) == ids and bm25.corpus_size == len(rows)
    assert set(collection.get(include=[])["ids"]) == set(ids)
    sample = collection.get(ids=[ids[0], ids[len(ids) // 2], ids[-1]], include=["embeddings"])
    for key, stored in zip(sample["ids"], sample["embeddings"]):
        vector = embed_cpu([rag.document(rows[key])])[0]
        dot = sum(a * b for a, b in zip(stored, vector))
        assert len(stored) == len(vector) == 384
        assert dot / (math.hypot(*stored) * math.hypot(*vector)) > 0.999
    for mode in ["bm25", "vector", "hybrid"]:
        hits = rag.retrieve("FAR 1.602-2", mode=mode, portable=True)
        assert hits and all(hit["citation"] == "FAR 1.602-2" for hit in hits)
    print(f"Matched {len(rows)} Chroma and BM25 IDs and reproduced sampled MiniLM vectors.")


def check_hosted_errors():
    # a bad quote cannot pass just because it has a real section number
    bad = {"claim": "Example", "source": 1, "evidence": "this quote is invented"}
    message = {"content": json.dumps({"claims": [bad]})}
    reply = {"choices": [{"finish_reason": "stop", "message": message}]}
    with patch.object(demo, "urlopen", return_value=BytesIO(json.dumps(reply).encode())):
        result = rag.answer("FAR 1.602-2", demo_key="test-secret")
        assert result["abstain_reason"] == "invalid_evidence" and result["answer"] == ABSTAIN

    with patch.object(demo, "urlopen", side_effect=OSError("test-secret")):
        app = start()
        app.secrets["OPENAI_API_KEY"] = "test-secret"
        app.run()
        app.chat_input[0].set_value("FAR 1.602-2").run()
        assert not app.exception and "temporarily unavailable" in app.error[0].value
        assert "test-secret" not in app.error[0].value
    print("Rejected an invented quote and handled a simulated provider outage.")


def check_limit():
    with patch.object(demo, "DAILY_LIMIT", 10):
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda _: demo.reserve_question(), range(20)))
        assert sum(results) == 10
        assert not demo.reserve_question()
    print("Concurrent submissions respected the shared limit.")


def start():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    app.secrets["APP_MODE"] = "demo"
    return app


def fake_response(request, timeout):
    body = json.loads(request.data)
    assert request.full_url == "https://api.openai.com/v1/chat/completions"
    assert body["model"] == DEMO_MODEL and body["store"] is False
    assert body["response_format"]["json_schema"]["strict"]
    prompt = body["messages"][1]["content"]
    assert "test-secret" not in prompt
    assert "Passage 1 | FAR 1.602-2 |" in prompt
    item = {"claim": "Treat contractors fairly.", "source": 1,
            "evidence": "impartial, fair, and equitable treatment"}
    message = {"content": json.dumps({"claims": [item]})}
    reply = {"choices": [{"message": message, "finish_reason": "stop"}]}
    return BytesIO(json.dumps(reply).encode())


def check_app():
    missing = start().run()
    assert not missing.exception and "secrets" in missing.warning[0].value
    app = start()
    app.secrets["OPENAI_API_KEY"] = "test-secret"
    app.run()
    assert not app.exception and len(app.button) == 6
    assert any("Demo study tool, not legal advice." in h.value for h in app.get("html"))

    with patch.object(demo, "urlopen", side_effect=fake_response) as api:
        app.chat_input[0].set_value("FAR 1.602-2").run()
        assert not app.exception and api.call_count == 1
        rendered = " ".join(item.value for item in app.get("html"))
        assert "section-1.602-2" in rendered and "test-secret" not in rendered
        assert "Treat contractors fairly" in rendered
        app.button[0].click().run()
        app.button[-1].click().run()
        assert app.text[0].value == ABSTAIN and api.call_count == 1

        second = start()
        second.secrets["OPENAI_API_KEY"] = "test-secret"
        second.run()
        second.button[1].click().run()
        assert "Demo limit reached" in second.warning[0].value
        assert not second.exception and api.call_count == 1
    print("Verified secrets, linked answer, abstention, new chat and quota across sessions.")


if __name__ == "__main__":
    with TemporaryDirectory() as temp, patch.object(rag, "ollama", side_effect=AssertionError):
        with patch.object(demo, "USAGE", Path(temp) / "usage.db"):
            check_limit()
        check_incomplete_bundle(temp)
        check_index()
        with patch.object(demo, "USAGE", Path(temp) / "errors.db"):
            check_hosted_errors()
        with patch.object(demo, "USAGE", Path(temp) / "app.db"), patch.object(demo, "DAILY_LIMIT", 2):
            check_app()
