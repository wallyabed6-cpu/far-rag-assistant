"""Server-side controls for the public Streamlit demo."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from config import DAILY_LIMIT, DEMO_MODEL


USAGE = Path.home() / ".cache/far-rag/usage.db"
MAX_QUESTION = 700


def reserve_question():
    # share one atomic counter across visitors on this host
    USAGE.parent.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).date().isoformat()
    with closing(sqlite3.connect(USAGE, timeout=10)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, count INTEGER)")
            db.execute("INSERT OR IGNORE INTO usage VALUES (?, 0)", (day,))
            update = db.execute("UPDATE usage SET count = count + 1 WHERE day = ? AND count < ?",
                                (day, DAILY_LIMIT))
            return update.rowcount == 1


def hosted_claims(messages, schema, key):
    # use the same claim format and evidence checks as local answers
    output = {"name": "cited_claims", "schema": schema, "strict": True}
    data = {"model": DEMO_MODEL, "messages": messages, "store": False,
            "max_completion_tokens": 600, "reasoning_effort": "none",
            "response_format": {"type": "json_schema", "json_schema": output}}
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    req = Request("https://api.openai.com/v1/chat/completions",
                  data=json.dumps(data).encode(), headers=headers)
    with urlopen(req, timeout=55) as response:
        reply = json.load(response)
    choices = reply.get("choices")
    if not choices or choices[0].get("finish_reason") != "stop":
        return None
    message = choices[0].get("message", {})
    if message.get("refusal") or not message.get("content"):
        return None
    try:
        parsed = json.loads(message["content"])
    except (ValueError, TypeError):
        return None
    return parsed.get("claims") if isinstance(parsed, dict) else None
