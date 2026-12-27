"""Settings read from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DATABASE_URL = "postgresql+psycopg://vigil:vigil@127.0.0.1:5432/vigil"


def database_url():
    url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    # Hosting providers issue generic URLs, which SQLAlchemy would open with psycopg2.
    for scheme in ("postgres://", "postgresql://"):
        if url.startswith(scheme):
            return "postgresql+psycopg://" + url.removeprefix(scheme)
    return url


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=database_url)
    artifact_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("ARTIFACT_DIR", "artifacts"))
    )
    analyst_password: str = field(default_factory=lambda: os.getenv("VIGIL_ANALYST_PASSWORD", ""), repr=False)
    admin_password: str = field(default_factory=lambda: os.getenv("VIGIL_ADMIN_PASSWORD", ""), repr=False)
    api_key: str = field(default_factory=lambda: os.getenv("VIGIL_API_KEY", ""), repr=False)
    secure_cookie: bool = field(default_factory=lambda: os.getenv("VIGIL_SECURE_COOKIE", "1") != "0")
    review_sample_rate: float = field(default_factory=lambda: float(os.getenv("VIGIL_REVIEW_SAMPLE_RATE", "0.01")))
    frontend_dir: Path = field(default_factory=lambda: Path(os.getenv("VIGIL_FRONTEND_DIR", "frontend/dist")))
