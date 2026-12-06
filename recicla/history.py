import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from recicla.model import Prediction
from recicla.site import LABELS


class History:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS classifications (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
                    final_category TEXT NOT NULL,
                    instruction TEXT NOT NULL,
                    corrected INTEGER NOT NULL CHECK (corrected IN (0, 1)),
                    model_version TEXT NOT NULL
                )
            """)

    def save(
        self, entry_id: str, prediction: Prediction, final_category: str, instruction: str,
    ) -> None:
        if final_category not in LABELS or prediction.category not in LABELS:
            raise ValueError("Categoría inválida.")
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                """
                INSERT INTO classifications (
                    id, created_at, prediction, confidence, final_category,
                    instruction, corrected, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                (
                    entry_id, datetime.now(timezone.utc).isoformat(), prediction.category,
                    prediction.confidence, final_category, instruction,
                    int(final_category != prediction.category), prediction.model_version,
                ),
            )

    def recent(self, limit: int, offset: int) -> list[sqlite3.Row]:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            return connection.execute(
                "SELECT * FROM classifications ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
