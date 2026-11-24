"""Input validation, bcrypt password hashing, and signup/login logic."""
import re
from typing import Optional, Tuple

import bcrypt

import database

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,20}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

# Used to keep login timing similar when the username does not exist.
_DUMMY_HASH = bcrypt.hashpw(b"dummy-password", bcrypt.gensalt())


# ---------- validation ----------
def validate_username(username: str) -> Optional[str]:
    if not USERNAME_RE.match(username):
        return "Username must be 3-20 characters: letters, numbers, underscores only."
    return None


def validate_email(email: str) -> Optional[str]:
    if len(email) > 254 or not EMAIL_RE.match(email):
        return "Please enter a valid email address."
    return None


def validate_password(password: str) -> Optional[str]:
    if len(password) < 8:
        return "Password must be at least 8 characters."
    if len(password.encode("utf-8")) > 72:  # bcrypt ignores bytes beyond 72
        return "Password is too long (max 72 bytes)."
    if not re.search(r"[A-Z]", password):
        return "Password needs at least one uppercase letter."
    if not re.search(r"[a-z]", password):
        return "Password needs at least one lowercase letter."
    if not re.search(r"\d", password):
        return "Password needs at least one number."
    if not re.search(r"[^A-Za-z0-9]", password):
        return "Password needs at least one special character."
    return None


# ---------- hashing ----------
def hash_password(password: str) -> bytes:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())


def verify_password(password: str, password_hash: bytes) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash)
    except ValueError:
        return False


# ---------- flows ----------
def signup(username: str, email: str, password: str, confirm: str) -> Tuple[bool, str]:
    username, email = username.strip(), email.strip().lower()

    for error in (
        validate_username(username),
        validate_email(email),
        validate_password(password),
    ):
        if error:
            return False, error
    if password != confirm:
        return False, "Passwords do not match."

    if database.get_user_by_username(username):
        return False, "That username is already taken."
    if database.email_exists(email):
        return False, "An account with that email already exists."

    if not database.add_user(username, email, hash_password(password)):
        return False, "Could not create the account. Please try again."
    return True, "Account created! You can now log in."


def login(username: str, password: str) -> Tuple[bool, str, Optional[dict]]:
    username = username.strip()
    if not username or not password:
        return False, "Please enter both username and password.", None

    user = database.get_user_by_username(username)
    if user is None:
        verify_password(password, _DUMMY_HASH)  # equalise timing
        return False, "Invalid username or password.", None
    if not verify_password(password, user["password_hash"]):
        return False, "Invalid username or password.", None

    return True, "Login successful.", {"id": user["id"], "username": user["username"]}
