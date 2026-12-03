"""
db_logger.py — SQLite history logging for Gesture Genix.

Logs recognized sentences, token sequences, timestamps, and average confidence
scores into a persistent SQLite database for session history and review.
"""

import sqlite3
import json
from datetime import datetime
import config

DB_PATH = config.DATA_DIR / "history.db"


def get_connection() -> sqlite3.Connection:
    """Return a connection to the SQLite history database."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize the history table if it doesn't already exist."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = get_connection()
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS recognition_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    sentence TEXT NOT NULL,
                    tokens TEXT,
                    avg_confidence REAL DEFAULT 1.0
                )
            """)
    finally:
        conn.close()


def log_sentence(sentence: str, tokens: list[str] | None = None, avg_confidence: float = 1.0) -> int:
    """
    Log an interpreted sentence to the database.

    Returns the inserted row ID.
    """
    if not sentence or not sentence.strip():
        return -1

    init_db()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tokens_json = json.dumps(tokens) if tokens is not None else "[]"

    conn = get_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO recognition_history (timestamp, sentence, tokens, avg_confidence)
                VALUES (?, ?, ?, ?)
                """,
                (ts, sentence.strip(), tokens_json, float(avg_confidence)),
            )
            return cursor.lastrowid
    finally:
        conn.close()


def get_history(limit: int = 50) -> list[dict]:
    """Retrieve the most recent recognition history entries."""
    init_db()
    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            SELECT id, timestamp, sentence, tokens, avg_confidence
            FROM recognition_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        result = []
        for r in rows:
            try:
                tokens_list = json.loads(r["tokens"]) if r["tokens"] else []
            except Exception:
                tokens_list = []
            result.append({
                "id": r["id"],
                "timestamp": r["timestamp"],
                "sentence": r["sentence"],
                "tokens": tokens_list,
                "avg_confidence": round(float(r["avg_confidence"]), 2),
            })
        return result
    finally:
        conn.close()


def clear_history() -> None:
    """Clear all records from the history table."""
    init_db()
    conn = get_connection()
    try:
        with conn:
            conn.execute("DELETE FROM recognition_history")
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    test_id = log_sentence("Hello, thank you!", tokens=["hello", "thank_you"], avg_confidence=0.95)
    print(f"Logged test entry ID: {test_id}")
    history = get_history(5)
    print(f"Recent history ({len(history)} entries):")
    for item in history:
        print(f"  [{item['timestamp']}] {item['sentence']} (conf: {item['avg_confidence']})")
