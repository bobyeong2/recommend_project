import pytest
from pydantic import ValidationError

from app.core.config import Settings


def make_settings(origins):
    return Settings(
        _env_file=None,
        DATABASE_URL="sqlite://",
        SECRET_KEY="x" * 32,
        BACKEND_CORS_ORIGINS=origins,
    )


@pytest.mark.parametrize("origins", [["*"], ["http://localhost:5173", "*"]])
def test_rejects_wildcard_cors_origins(origins):
    with pytest.raises(ValidationError, match="BACKEND_CORS_ORIGINS cannot contain a wildcard"):
        make_settings(origins)


def test_accepts_explicit_cors_origins():
    origins = ["http://localhost:5173", "https://app.example.com"]
    assert make_settings(origins).BACKEND_CORS_ORIGINS == origins
