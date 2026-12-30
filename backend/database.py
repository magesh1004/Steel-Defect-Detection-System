import sqlite3
import json

from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent

DB_DIR = BASE_DIR / "database"

DB_PATH = DB_DIR / "predictions.db"


def get_connection():

    DB_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                image_name TEXT NOT NULL,

                predicted_class TEXT NOT NULL,

                confidence REAL NOT NULL,

                probabilities TEXT NOT NULL,

                created_at TEXT NOT NULL

            )
        """)


def save_prediction(
    image_name,
    predicted_class,
    confidence,
    probabilities
):

    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO predictions (
                image_name,
                predicted_class,
                confidence,
                probabilities,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            image_name,
            predicted_class,
            confidence,
            json.dumps(probabilities),
            created_at
        ))

        return cursor.lastrowid


def get_all_predictions(limit=50):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT * FROM predictions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    results = []

    for row in rows:

        item = dict(row)

        item["probabilities"] = json.loads(
            item["probabilities"]
        )

        results.append(item)

    return results


def get_prediction_by_id(prediction_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT * FROM predictions
            WHERE id = ?
        """, (prediction_id,)).fetchone()

    if row is None:
        return None

    result = dict(row)

    result["probabilities"] = json.loads(
        result["probabilities"]
    )

    return result


def delete_prediction(prediction_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            DELETE FROM predictions
            WHERE id = ?
        """, (prediction_id,))

        return cursor.rowcount > 0


def get_prediction_count():

    with get_connection() as conn:

        result = conn.execute("""
            SELECT COUNT(*) FROM predictions
        """).fetchone()

    return result[0]