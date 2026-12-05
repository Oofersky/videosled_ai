"""Simple cookie auth for the training panel only."""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Annotated

from fastapi import Cookie, Depends, HTTPException, status

COOKIE_NAME = "train_session"


def train_user() -> str:
    return os.getenv("TRAIN_USER", "admin")


def train_password() -> str:
    return os.getenv("TRAIN_PASSWORD", "admin")


def train_secret() -> str:
    return os.getenv("TRAIN_SECRET", "icookie-train-dev-secret")


def make_token(username: str) -> str:
    raw = f"{username}:{train_password()}"
    return hmac.new(train_secret().encode(), raw.encode(), hashlib.sha256).hexdigest()


def check_credentials(username: str, password: str) -> bool:
    user_ok = hmac.compare_digest(username, train_user())
    pass_ok = hmac.compare_digest(password, train_password())
    return user_ok and pass_ok


def require_train_auth(
    train_session: Annotated[str | None, Cookie(alias=COOKIE_NAME)] = None,
) -> str:
    expected = make_token(train_user())
    if not train_session or not hmac.compare_digest(train_session, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Нужен вход в панель обучения",
        )
    return train_user()
