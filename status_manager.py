# status_manager.py
import sqlite3
from pathlib import Path

STATUS_DB_PATH = Path(__file__).parent / "status.db"

class SQLiteStatus:
    """مدیریت وضعیت‌ها با SQLite"""
    def __init__(self, db_path=None):
        if db_path is None:
            db_path = STATUS_DB_PATH
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS processing_status (
                    file_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    message TEXT,
                    progress INTEGER DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.commit()

    def set(self, file_id, status, message="", progress=0):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO processing_status (file_id, status, message, progress, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(file_id) DO UPDATE SET
                    status = excluded.status,
                    message = excluded.message,
                    progress = excluded.progress,
                    updated_at = CURRENT_TIMESTAMP
            ''', (file_id, status, message, progress))
            conn.commit()

    def get(self, file_id):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute('SELECT * FROM processing_status WHERE file_id = ?', (file_id,)).fetchone()
            if row:
                return dict(row)
            return None

    def clear(self, file_id):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('DELETE FROM processing_status WHERE file_id = ?', (file_id,))
            conn.commit()

    def all(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute('SELECT * FROM processing_status ORDER BY updated_at DESC').fetchall()
            return {row['file_id']: dict(row) for row in rows}
        
