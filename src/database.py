"""SQLite storage for every prediction the API makes."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "predictions.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dictionaries
    return conn


def init_db() -> None:
    """Create the predictions table if it does not exist yet."""
    DB_PATH.parent.mkdir(exist_ok=True)
    with closing(get_connection()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                neighbourhood TEXT NOT NULL,
                waiting_days INTEGER NOT NULL,
                sms_received INTEGER NOT NULL,
                no_show_probability REAL NOT NULL,
                risk_level TEXT NOT NULL
            )
            """
        )


def save_prediction(
    age: int,
    gender: str,
    neighbourhood: str,
    waiting_days: int,
    sms_received: int,
    no_show_probability: float,
    risk_level: str,
) -> None:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(get_connection()) as conn, conn:
        conn.execute(
            """
            INSERT INTO predictions
                (created_at, age, gender, neighbourhood, waiting_days,
                 sms_received, no_show_probability, risk_level)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (created_at, age, gender, neighbourhood, waiting_days,
             sms_received, no_show_probability, risk_level),
        )


def get_predictions(limit: int = 20) -> list[dict]:
    """Return the most recent predictions, newest first."""
    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]