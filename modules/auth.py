"""User authentication, account management, and per-user chat persistence."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from utils.helpers import AUTH_DB_PATH

_PBKDF2_ITERATIONS = 120_000


class AuthError(ValueError):
    """Raised when registration or login validation fails."""


@dataclass
class UserAccount:
    """Authenticated user account profile."""

    username: str
    full_name: str
    email: str
    role: str
    created_at: str
    last_login: str | None = None


def _connect(db_path: Path = AUTH_DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db(db_path: Path = AUTH_DB_PATH) -> None:
    """Create accounts and chat_messages tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL DEFAULT 'Student',
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                inspection_id TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _hash_password(password: str, salt_hex: str) -> str:
    salt_bytes = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, _PBKDF2_ITERATIONS)
    return digest.hex()


def register_user(
    username: str,
    full_name: str,
    email: str,
    password: str,
    role: str = "Student",
    db_path: Path = AUTH_DB_PATH,
) -> UserAccount:
    """Validate inputs, hash password with PBKDF2-HMAC-SHA256, and store a new user."""
    init_auth_db(db_path)
    clean_user = username.strip().lower()
    clean_name = full_name.strip()
    clean_email = email.strip().lower()
    clean_role = role.strip() or "Student"

    if not re.fullmatch(r"[a-z0-9_]{3,24}", clean_user):
        raise AuthError(
            "Username must be 3–24 characters using only letters, numbers, or underscores."
        )
    if len(clean_name) < 2:
        raise AuthError("Please enter your full name (at least 2 characters).")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", clean_email):
        raise AuthError("Please enter a valid email address.")
    if len(password) < 6:
        raise AuthError("Password must be at least 6 characters long.")

    salt_hex = secrets.token_hex(16)
    pwd_hash = _hash_password(password, salt_hex)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO users (username, full_name, email, role, password_hash, salt, created_at, last_login)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (clean_user, clean_name, clean_email, clean_role, pwd_hash, salt_hex, now_str, now_str),
            )
            conn.commit()
    except sqlite3.IntegrityError as exc:
        msg = str(exc).lower()
        if "username" in msg:
            raise AuthError(f"Username '@{clean_user}' is already taken.") from exc
        if "email" in msg:
            raise AuthError(f"Email '{clean_email}' is already registered.") from exc
        raise AuthError("Account already exists.") from exc

    return UserAccount(
        username=clean_user,
        full_name=clean_name,
        email=clean_email,
        role=clean_role,
        created_at=now_str,
        last_login=now_str,
    )


def authenticate_user(
    identifier: str,
    password: str,
    db_path: Path = AUTH_DB_PATH,
) -> UserAccount:
    """Authenticate by username or email and return the UserAccount."""
    init_auth_db(db_path)
    clean_id = identifier.strip().lower()
    if not clean_id or not password:
        raise AuthError("Please enter both your username/email and password.")

    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (clean_id, clean_id),
        ).fetchone()
        if row is None:
            raise AuthError("No account found with that username or email.")

        computed = _hash_password(password, row["salt"])
        if not hmac.compare_digest(computed, row["password_hash"]):
            raise AuthError("Incorrect password. Please try again.")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "UPDATE users SET last_login = ? WHERE id = ?",
            (now_str, row["id"]),
        )
        conn.commit()

    return UserAccount(
        username=row["username"],
        full_name=row["full_name"],
        email=row["email"],
        role=row["role"],
        created_at=row["created_at"],
        last_login=now_str,
    )


def save_chat_message(
    username: str,
    role: str,
    content: str,
    inspection_id: str | None = None,
    db_path: Path = AUTH_DB_PATH,
) -> None:
    """Persist a chat message for a user account."""
    init_auth_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (username, role, content, inspection_id, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username.strip().lower(), role, content, inspection_id, now_str),
        )
        conn.commit()


def load_chat_messages(
    username: str,
    limit: int = 60,
    db_path: Path = AUTH_DB_PATH,
) -> list[dict[str, str | None]]:
    """Return recent chat messages for a given username in chronological order."""
    init_auth_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT role, content, inspection_id, created_at
            FROM chat_messages
            WHERE username = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (username.strip().lower(), limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def clear_chat_messages(username: str, db_path: Path = AUTH_DB_PATH) -> None:
    """Clear saved chat history for a user account."""
    init_auth_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM chat_messages WHERE username = ?", (username.strip().lower(),))
        conn.commit()
