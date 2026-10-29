"""Database access layer for the SecureVote application.

All connections and cursors are managed through the :func:`_cursor` context
manager so that commits, rollbacks, and resource cleanup happen consistently.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import mysql.connector

from config import CANDIDATES, DB_CONFIG

# Columns that may be selected from the voters table when scanning biometrics.
_BIOMETRIC_COLUMNS = {
    "face_encoding": "face",
    "fingerprint_data": "fingerprint",
    "voice_encoding": "voice",
}


def get_connection():
    """Returns a new MySQL connection."""
    return mysql.connector.connect(**DB_CONFIG)


@contextmanager
def _cursor(dictionary: bool = False) -> Iterator[Tuple[Any, Any]]:
    """Yields ``(connection, cursor)`` and handles commit/rollback/cleanup."""
    connection = get_connection()
    cursor = connection.cursor(dictionary=dictionary)
    try:
        yield connection, cursor
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


def _fetch_one(sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
    with _cursor(dictionary=True) as (_, cursor):
        cursor.execute(sql, params)
        return cursor.fetchone()


def _fetch_all(sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    with _cursor(dictionary=True) as (_, cursor):
        cursor.execute(sql, params)
        return cursor.fetchall()


def _execute(sql: str, params: Sequence[Any] = ()) -> None:
    with _cursor() as (_, cursor):
        cursor.execute(sql, params)


# ─────────────────────────────────────────────────────────────
# SCHEMA
# ─────────────────────────────────────────────────────────────


def _column_exists(cursor, table: str, column: str) -> bool:
    cursor.execute(
        """
        SELECT 1
          FROM information_schema.columns
         WHERE table_schema = DATABASE()
           AND table_name = %s
           AND column_name = %s
        """,
        (table, column),
    )
    return cursor.fetchone() is not None


def _ensure_column(cursor, table: str, column: str, definition: str) -> None:
    if _column_exists(cursor, table, column):
        return
    cursor.execute(f"ALTER TABLE `{table}` ADD COLUMN `{column}` {definition}")
    print(f"[DB] Added missing column {table}.{column}.")


def _ensure_unique_vote_constraint(cursor) -> None:
    cursor.execute(
        """
        SELECT 1
          FROM information_schema.statistics
         WHERE table_schema = DATABASE()
           AND table_name = 'votes'
           AND column_name = 'voter_id'
           AND non_unique = 0
        """
    )
    if cursor.fetchone():
        return
    try:
        cursor.execute(
            "ALTER TABLE votes ADD CONSTRAINT unique_voter_vote UNIQUE (voter_id)"
        )
        print("[DB] Unique voter constraint active on votes table.")
    except mysql.connector.Error as error:
        # 1061 = duplicate key name, 1062 = duplicate entry, 1826 = duplicate FK
        if error.errno not in (1061, 1062, 1826):
            print(f"[DB WARN] Could not add votes unique constraint: {error}")


def init_db() -> None:
    """Creates or upgrades the database schema. Safe to call repeatedly."""
    with _cursor() as (_, cursor):
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS voters (
                voter_id          INT AUTO_INCREMENT PRIMARY KEY,
                name              VARCHAR(100)  NOT NULL,
                aadhaar_number    VARCHAR(12)   UNIQUE NOT NULL,
                email             VARCHAR(150)  NOT NULL,
                face_encoding     LONGBLOB,
                face_snapshot     LONGBLOB,
                fingerprint_data  LONGBLOB,
                voice_encoding    LONGBLOB,
                has_voted         BOOLEAN       DEFAULT FALSE,
                registered_at     TIMESTAMP     DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Upgrade databases created by older versions of the application.
        _ensure_column(cursor, "voters", "voice_encoding", "LONGBLOB")
        _ensure_column(cursor, "voters", "face_snapshot", "LONGBLOB")
        _ensure_column(cursor, "voters", "email", "VARCHAR(150)")

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS votes (
                vote_id    INT AUTO_INCREMENT PRIMARY KEY,
                voter_id   INT UNIQUE,
                candidate  VARCHAR(150),
                voted_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (voter_id) REFERENCES voters(voter_id)
            )
            """
        )
        _ensure_unique_vote_constraint(cursor)

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_logs (
                log_id           INT AUTO_INCREMENT PRIMARY KEY,
                aadhaar_number   VARCHAR(12),
                face_score       FLOAT,
                fp_score         FLOAT,
                voice_score      FLOAT,
                fused_score      FLOAT,
                ml_confidence    FLOAT,
                result           VARCHAR(10),
                attempted_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        _ensure_column(cursor, "auth_logs", "voice_score", "FLOAT")

    print("Database initialised successfully.")


# ─────────────────────────────────────────────────────────────
# VOTER CRUD
# ─────────────────────────────────────────────────────────────


def register_voter(
    name: str,
    aadhaar: str,
    email: str,
    face_bytes: bytes,
    snapshot_bytes: bytes,
    fingerprint_bytes: bytes,
    voice_bytes: Optional[bytes] = None,
) -> None:
    _execute(
        """
        INSERT INTO voters
               (name, aadhaar_number, email, face_encoding, face_snapshot,
                fingerprint_data, voice_encoding)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (name, aadhaar, email, face_bytes, snapshot_bytes, fingerprint_bytes, voice_bytes),
    )


def get_voter_by_aadhaar(aadhaar: str) -> Optional[Dict[str, Any]]:
    return _fetch_one("SELECT * FROM voters WHERE aadhaar_number = %s", (aadhaar,))


def get_voter_by_email(email: str) -> Optional[Dict[str, Any]]:
    return _fetch_one("SELECT * FROM voters WHERE email = %s", (email,))


def get_voter_by_id(voter_id: int) -> Optional[Dict[str, Any]]:
    return _fetch_one("SELECT * FROM voters WHERE voter_id = %s", (voter_id,))


def _get_voters_with_biometric(column: str, only_voted: bool) -> List[Dict[str, Any]]:
    if column not in _BIOMETRIC_COLUMNS:
        raise ValueError(f"Unsupported biometric column: {column}")

    voted_clause = ""
    if only_voted:
        voted_clause = (
            "AND (has_voted = TRUE OR voter_id IN (SELECT voter_id FROM votes))"
        )

    return _fetch_all(
        f"""
        SELECT voter_id, name, aadhaar_number, {column}, has_voted
          FROM voters
         WHERE {column} IS NOT NULL
               {voted_clause}
        """
    )


def get_all_voters_face_encodings() -> List[Dict[str, Any]]:
    return _get_voters_with_biometric("face_encoding", only_voted=False)


def get_voted_voters_face_encodings() -> List[Dict[str, Any]]:
    return _get_voters_with_biometric("face_encoding", only_voted=True)


def get_all_voters_voice_encodings() -> List[Dict[str, Any]]:
    return _get_voters_with_biometric("voice_encoding", only_voted=False)


def get_voted_voters_voice_encodings() -> List[Dict[str, Any]]:
    return _get_voters_with_biometric("voice_encoding", only_voted=True)


def get_all_voters_fingerprints() -> List[Dict[str, Any]]:
    return _get_voters_with_biometric("fingerprint_data", only_voted=False)


def get_voted_voters_fingerprints() -> List[Dict[str, Any]]:
    return _get_voters_with_biometric("fingerprint_data", only_voted=True)


def mark_voted(voter_id: int, candidate: str) -> Tuple[bool, str]:
    """Atomically records a vote, preventing duplicates at the database level.

    Returns ``(success, message)``.
    """
    with _cursor(dictionary=True) as (connection, cursor):
        try:
            cursor.execute(
                "SELECT voter_id, name, has_voted FROM voters WHERE voter_id = %s FOR UPDATE",
                (voter_id,),
            )
            voter = cursor.fetchone()
            if not voter:
                return False, "Voter record not found."

            if voter.get("has_voted"):
                return False, "Duplicate voting prevented: You have already cast your vote."

            cursor.execute(
                "UPDATE voters SET has_voted = TRUE WHERE voter_id = %s", (voter_id,)
            )
            cursor.execute(
                "INSERT INTO votes (voter_id, candidate) VALUES (%s, %s)",
                (voter_id, candidate),
            )
        except mysql.connector.Error as error:
            connection.rollback()
            if error.errno == 1062:
                return (
                    False,
                    "Duplicate voting prevented: A vote has already been recorded for this voter.",
                )
            return False, f"Database error during vote casting: {error}"

    return True, "Vote recorded successfully."


# ─────────────────────────────────────────────────────────────
# AUTH LOGGING
# ─────────────────────────────────────────────────────────────


def log_attempt(
    aadhaar: str,
    face_score: Optional[float],
    fp_score: Optional[float],
    fused_score: Optional[float],
    ml_conf: Optional[float],
    result: str,
    voice_score: Optional[float] = None,
) -> None:
    _execute(
        """
        INSERT INTO auth_logs
               (aadhaar_number, face_score, fp_score, voice_score,
                fused_score, ml_confidence, result)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (aadhaar, face_score, fp_score, voice_score, fused_score, ml_conf, result),
    )


# ─────────────────────────────────────────────────────────────
# RESULTS / ANALYTICS
# ─────────────────────────────────────────────────────────────


def get_vote_counts() -> List[Dict[str, Any]]:
    rows = _fetch_all(
        "SELECT candidate, COUNT(*) AS total FROM votes GROUP BY candidate"
    )
    counts = {row["candidate"]: row["total"] for row in rows}

    results = [
        {"candidate": candidate, "total": counts.get(candidate, 0)}
        for candidate in CANDIDATES
    ]
    # Include any candidate found in the database but missing from config.
    results.extend(
        {"candidate": candidate, "total": total}
        for candidate, total in counts.items()
        if candidate not in CANDIDATES
    )
    return results


def get_total_voters() -> int:
    with _cursor() as (_, cursor):
        cursor.execute("SELECT COUNT(*) FROM voters")
        return int(cursor.fetchone()[0])


def get_total_voted() -> int:
    with _cursor() as (_, cursor):
        cursor.execute("SELECT COUNT(*) FROM voters WHERE has_voted = TRUE")
        return int(cursor.fetchone()[0])
