import os
import sqlite3
from typing import Any


class InterviewSessionStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent_dir = os.path.dirname(self.db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interview_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    company_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    user_context TEXT NOT NULL,
                    ai_question TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_interview_turns_query
                ON interview_turns(session_id, company_id, role, id)
                """
            )

    def add_turn(
        self,
        session_id: str,
        company_id: int,
        role: str,
        user_context: str,
        ai_question: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interview_turns(session_id, company_id, role, user_context, ai_question)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, company_id, role, user_context, ai_question),
            )

    def get_recent_turns(
        self,
        session_id: str,
        company_id: int,
        role: str,
        rounds: int = 3,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT user_context, ai_question, created_at
                FROM interview_turns
                WHERE session_id = ? AND company_id = ? AND role = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, company_id, role, rounds),
            ).fetchall()

        results = [
            {
                "user_context": row[0],
                "ai_question": row[1],
                "created_at": row[2],
            }
            for row in rows
        ]
        results.reverse()
        return results
