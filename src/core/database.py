"""
SQLite database management for RAG system.
"""

import sqlite3
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Complete SQLite database management."""

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize the database manager.

        Args:
            db_path: Path to the database file. If None, a default path is used.
        """
        if db_path is None:
            # Default path
            base_dir = Path(__file__).parent.parent.parent
            self.db_path = base_dir / "data" / "rag_database.db"
        else:
            self.db_path = Path(db_path)

        # Ensure the data directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection: Optional[sqlite3.Connection] = None
        self.setup_database()

        logger.info(f"✅ Database initialized: {self.db_path}")

    def connect(self) -> sqlite3.Connection:
        """Establish a connection to the database."""
        if self.connection is None:
            self.connection = sqlite3.connect(self.db_path)
            # Enable advanced features
            self.connection.execute("PRAGMA foreign_keys = ON")
            self.connection.execute("PRAGMA journal_mode = WAL")
        return self.connection

    def close(self):
        """Close the database connection."""
        if self.connection:
            self.connection.close()
            self.connection = None

    def setup_database(self):
        """Create initial tables."""
        create_tables_sql = """
        -- Documents table
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT UNIQUE,  -- Unique document identifier (optional)
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            summary TEXT,
            source_type TEXT,  -- Source type: law, regulation, instruction, ...
            category TEXT,
            language TEXT DEFAULT 'fa',
            metadata JSON,  -- Additional information as JSON
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_active BOOLEAN DEFAULT 1
        );

        -- Document chunks table (for large documents)
        CREATE TABLE IF NOT EXISTS document_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,  -- Chunk number
            chunk_text TEXT NOT NULL,
            token_count INTEGER,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
            UNIQUE(document_id, chunk_index)
        );

        -- Users table (if authentication is needed)
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT,
            organization TEXT,
            role TEXT DEFAULT 'user',  -- admin, editor, viewer
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_active BOOLEAN DEFAULT 1
        );

        -- Search history table
        CREATE TABLE IF NOT EXISTS search_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            query_text TEXT NOT NULL,
            filters JSON,  -- Applied filters
            results_count INTEGER,
            response_time_ms INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
        );

        -- System logs table
        CREATE TABLE IF NOT EXISTS system_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_level TEXT,  -- INFO, WARNING, ERROR
            module TEXT,
            message TEXT,
            details JSON,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        -- Categories table
        CREATE TABLE IF NOT EXISTS categories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            description TEXT,
            parent_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (parent_id) REFERENCES categories(id) ON DELETE SET NULL
        );

        -- Indexes for performance
        CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category);
        CREATE INDEX IF NOT EXISTS idx_documents_source_type ON documents(source_type);
        CREATE INDEX IF NOT EXISTS idx_documents_created_at ON documents(created_at);
        CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id ON document_chunks(document_id);
        CREATE INDEX IF NOT EXISTS idx_search_history_created_at ON search_history(created_at);
        """

        try:
            conn = self.connect()
            cursor = conn.cursor()

            # Execute table creation statements
            cursor.executescript(create_tables_sql)

            # Insert default categories
            self._seed_categories(cursor)

            conn.commit()
            logger.info("✅ Database tables created successfully.")

        except sqlite3.Error as e:
            logger.error(f"❌ Error creating database: {e}")
            raise

    def _seed_categories(self, cursor: sqlite3.Cursor):
        """Insert default categories."""
        default_categories = [
            ("قانون", "قوانین و مقررات مصوب"),
            ("آیین‌نامه", "آیین‌نامه‌های اجرایی"),
            ("دستورالعمل", "دستورالعمل‌های فنی و اداری"),
            ("بخشنامه", "بخشنامه‌های سازمانی"),
            ("گزارش", "گزارش‌های تحلیلی و آماری"),
            ("مقاله", "مقالات علمی و تخصصی"),
            ("پایان‌نامه", "پایان‌نامه‌های دانشگاهی"),
            ("کتاب", "کتاب‌های تخصصی"),
            ("سایر", "سایر مستندات")
        ]

        for name, description in default_categories:
            cursor.execute(
                "INSERT OR IGNORE INTO categories (name, description) VALUES (?, ?)",
                (name, description)
            )

    def add_document(self,
                    title: str,
                    content: str,
                    category: Optional[str] = None,
                    source_type: Optional[str] = None,
                    summary: Optional[str] = None,
                    metadata: Optional[Dict[str, Any]] = None,
                    doc_id: Optional[str] = None) -> int:
        """
        Add a new document to the database.

        Returns:
            ID of the created document.
        """
        if metadata is None:
            metadata = {}

        conn = self.connect()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT INTO documents
                (doc_id, title, content, summary, source_type, category, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id,
                title,
                content,
                summary,
                source_type,
                category,
                json.dumps(metadata, ensure_ascii=False)
            ))

            document_id = cursor.lastrowid

            # If the text is long, split it into chunks
            if len(content) > 1000:
                self._chunk_and_store_document(cursor, document_id, content)

            conn.commit()
            logger.info(f"✅ Document added: {title} (ID: {document_id})")

            return document_id

        except sqlite3.Error as e:
            conn.rollback()
            logger.error(f"❌ Error adding document: {e}")
            raise

    def _chunk_and_store_document(self,
                                 cursor: sqlite3.Cursor,
                                 document_id: int,
                                 content: str,
                                 chunk_size: int = 500):
        """Split text into chunks and store in the database."""
        # Split text by word count
        words = content.split()
        chunks = []

        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)

        # Store chunks
        for idx, chunk_text in enumerate(chunks):
            cursor.execute("""
                INSERT INTO document_chunks
                (document_id, chunk_index, chunk_text, token_count)
                VALUES (?, ?, ?, ?)
            """, (
                document_id,
                idx,
                chunk_text,
                len(chunk_text.split())  # Approximate token count
            ))

        logger.info(f"📄 Document {document_id} split into {len(chunks)} chunks.")

    def get_document(self, document_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a document by its ID."""
        conn = self.connect()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                id, doc_id, title, content, summary,
                source_type, category, language, metadata,
                created_at, updated_at
            FROM documents
            WHERE id = ? AND is_active = 1
        """, (document_id,))

        row = cursor.fetchone()

        if row:
            return {
                'id': row[0],
                'doc_id': row[1],
                'title': row[2],
                'content': row[3],
                'summary': row[4],
                'source_type': row[5],
                'category': row[6],
                'language': row[7],
                'metadata': json.loads(row[8]) if row[8] else {},
                'created_at': row[9],
                'updated_at': row[10]
            }

        return None

    def search_documents(self,
                        query: Optional[str] = None,
                        category: Optional[str] = None,
                        source_type: Optional[str] = None,
                        limit: int = 50,
                        offset: int = 0) -> List[Dict[str, Any]]:
        """
        Simple document search (text search).

        Args:
            query: Search text (in title and content).
            category: Filter by category.
            source_type: Filter by source type.
            limit: Number of results.
            offset: Starting point.

        Returns:
            List of matching documents.
        """
        conn = self.connect()
        cursor = conn.cursor()

        conditions = ["is_active = 1"]
        params = []

        if query:
            conditions.append("(title LIKE ? OR content LIKE ?)")
            search_term = f"%{query}%"
            params.extend([search_term, search_term])

        if category:
            conditions.append("category = ?")
            params.append(category)

        if source_type:
            conditions.append("source_type = ?")
            params.append(source_type)

        where_clause = " AND ".join(conditions)

        sql = f"""
            SELECT
                id, doc_id, title, content, summary,
                source_type, category, created_at
            FROM documents
            WHERE {where_clause}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        """

        params.extend([limit, offset])

        cursor.execute(sql, params)
        rows = cursor.fetchall()

        documents = []
        for row in rows:
            documents.append({
                'id': row[0],
                'doc_id': row[1],
                'title': row[2],
                'content_preview': row[3][:200] + "..." if len(row[3]) > 200 else row[3],
                'summary': row[4],
                'source_type': row[5],
                'category': row[6],
                'created_at': row[7]
            })

        return documents

    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        conn = self.connect()
        cursor = conn.cursor()

        stats = {}

        # Document count
        cursor.execute("SELECT COUNT(*) FROM documents WHERE is_active = 1")
        stats['total_documents'] = cursor.fetchone()[0]

        # Document count by category
        cursor.execute("""
            SELECT category, COUNT(*)
            FROM documents
            WHERE is_active = 1 AND category IS NOT NULL
            GROUP BY category
        """)
        stats['documents_by_category'] = dict(cursor.fetchall())

        # Chunk count
        cursor.execute("SELECT COUNT(*) FROM document_chunks")
        stats['total_chunks'] = cursor.fetchone()[0]

        # Last document date
        cursor.execute("SELECT MAX(created_at) FROM documents")
        stats['last_document_date'] = cursor.fetchone()[0]

        # Database size
        if self.db_path.exists():
            stats['database_size_mb'] = self.db_path.stat().st_size / (1024 * 1024)
        else:
            stats['database_size_mb'] = 0

        return stats

    def log_search(self,
                  query_text: str,
                  results_count: int,
                  response_time_ms: int,
                  user_id: Optional[int] = None,
                  filters: Optional[Dict[str, Any]] = None):
        """Log a search query."""
        conn = self.connect()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO search_history
            (user_id, query_text, filters, results_count, response_time_ms)
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            query_text,
            json.dumps(filters, ensure_ascii=False) if filters else None,
            results_count,
            response_time_ms
        ))

        conn.commit()

    def log_system_event(self,
                        log_level: str,
                        module: str,
                        message: str,
                        details: Optional[Dict[str, Any]] = None):
        """Log a system event."""
        conn = self.connect()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO system_logs
            (log_level, module, message, details)
            VALUES (?, ?, ?, ?)
        """, (
            log_level,
            module,
            message,
            json.dumps(details, ensure_ascii=False) if details else None
        ))

        conn.commit()


# Singleton instance for use across the system
database_manager = DatabaseManager()


def get_database() -> DatabaseManager:
    """Get the database instance (for FastAPI dependency)."""
    return database_manager