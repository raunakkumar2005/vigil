"""Local analyst and admin accounts, plus a separate scoring credential."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from secrets import compare_digest, token_urlsafe
from threading import Lock
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select

from api.models import DashboardSession

COOKIE = "vigil_session"
SESSION_TTL = timedelta(hours=8)
LOGIN_WINDOW_SECONDS = 15 * 60
CLIENT_FAILURES = 10
# Bounds guessing from many addresses. Higher, so one client cannot lock an account.
ACCOUNT_FAILURES = 100


class LoginLimiter:
    """Count recent failed logins in this process, by client and by account."""

    def __init__(self):
        self._lock = Lock()
        self._failures = []  # (time, username, client), oldest first

    def verify(self, username, client, received, expected):
        with self._lock:
            now = monotonic()
            self._failures = [item for item in self._failures if now - item[0] < LOGIN_WINDOW_SECONDS]
            account = [item for item in self._failures if item[1] == username]
            if (len(account) >= ACCOUNT_FAILURES
                    or sum(item[2] == client for item in account) >= CLIENT_FAILURES):
                # Even the right password is refused, so a blocked client learns nothing.
                raise HTTPException(429, "Too many failed sign-ins. Try again in 15 minutes.",
                                    headers={"Retry-After": str(LOGIN_WINDOW_SECONDS)})
            if not expected or not compare_digest(received.encode(), expected.encode()):
                self._failures.append((now, username, client))
                raise HTTPException(401, "Invalid username or password")


class Login(BaseModel):
    username: Literal["analyst", "admin"]
    password: str = Field(min_length=1, max_length=512)


def token_digest(token):
    return sha256(token.encode()).hexdigest()


def check_origin(connection):
    origin = connection.headers.get("origin")
    if not origin:
        return
    try:
        parsed = urlsplit(origin)
        if parsed.scheme in ("http", "https") and parsed.netloc == connection.headers.get("host"):
            return
    except ValueError:
        pass
    raise HTTPException(403, "Cross-origin requests are not allowed")


def valid_key(request, expected):
    received = request.headers.get("x-api-key", "")
    return bool(expected) and compare_digest(received.encode(), expected.encode())


def current_user(connection, session):
    token = connection.cookies.get(COOKIE)
    if not token:
        return None
    return session.scalar(select(DashboardSession.username).where(
        DashboardSession.token_digest == token_digest(token), DashboardSession.expires_at > func.now(),
    ))


def sign_in(body, request, response, session, settings, limiter):
    check_origin(request)
    password = settings.admin_password if body.username == "admin" else settings.analyst_password
    client = request.client.host if request.client else ""
    limiter.verify(body.username, client, body.password, password)
    token = token_urlsafe(32)
    session.execute(delete(DashboardSession).where(DashboardSession.expires_at <= func.now()))
    revoke_session(request, session)
    session.add(DashboardSession(
        token_digest=token_digest(token), username=body.username,
        expires_at=datetime.now(timezone.utc) + SESSION_TTL,
    ))
    session.commit()
    response.set_cookie(COOKIE, token, max_age=int(SESSION_TTL.total_seconds()), httponly=True,
                        secure=settings.secure_cookie, samesite="strict")
    return {"username": body.username, "role": body.username}


def revoke_session(request, session):
    token = request.cookies.get(COOKIE)
    if token:
        session.execute(delete(DashboardSession).where(DashboardSession.token_digest == token_digest(token)))
