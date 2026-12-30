import asyncio

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.main import app

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as session:
        yield session


@pytest.mark.parametrize("path", ["/movies", "/movies/1"])
@pytest.mark.parametrize("failure", [ConnectionError, TimeoutError])
async def test_query_failure_returns_safe_500(monkeypatch, path, failure):
    attempted = []

    async def fail_query(self, statement, *args, **kwargs):
        attempted.append(statement)
        await asyncio.sleep(0.02 if failure is TimeoutError else 0)
        raise failure("private-db-host:3306 SELECT * FROM movies")

    monkeypatch.setattr(AsyncSessionLocal.class_, "execute", fail_query)
    # Starlette sends the error response and then re-raises to the ASGI server.
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as session:
        response = await asyncio.wait_for(session.get("/api/v1" + path), timeout=3)
    assert attempted
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "Internal Server Error"


@pytest.mark.parametrize("case", ["string", "truncated", "large-truncated", "large-array"])
async def test_invalid_login_json(client, case):
    body = b'"not an object"' if case == "string" else b'{"email":'
    if case == "large-truncated":
        body += b'"' + b"x" * (2 * 1024 * 1024)
    elif case == "large-array":
        body = b'["' + b"x" * (2 * 1024 * 1024) + b'"]'
    response = await asyncio.wait_for(
        client.post(
            "/api/v1/auth/login",
            content=body,
            headers={
                "Content-Type": "application/json",
                "X-CSRF-Guard": "1",
                "Origin": settings.BACKEND_CORS_ORIGINS[0],
            },
        ),
        timeout=5,
    )
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"][0] == "body"
    if case.endswith("truncated"):
        assert error["type"] == "json_invalid"
    else:
        assert error["loc"] == ["body"]


@pytest.mark.parametrize("path, location", [
    ("/movies/not-an-int", ["path", "movie_id"]),
    ("/movies?skip=-1", ["query", "skip"]),
    ("/movies?limit=101", ["query", "limit"]),
])
async def test_invalid_movie_numbers(client, path, location):
    response = await client.get("/api/v1" + path)
    assert response.status_code == 422
    assert location in [error["loc"] for error in response.json()["detail"]]


async def test_negative_movie_id_is_missing(client):
    response = await client.get("/api/v1/movies/-1")
    assert response.status_code == 404
    assert response.json()["detail"] == "Movie not found"
