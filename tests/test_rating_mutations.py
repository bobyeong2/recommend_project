from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.v1.endpoints import ratings
from app.core.database import AsyncSessionLocal, engine
from app.models.movie import Movie
from app.models.user import User

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def rating_api(monkeypatch):
    api = FastAPI()
    api.include_router(ratings.router, prefix="/ratings")
    cache = Mock(invalidate_user_cache=AsyncMock(),
                 consume_shown_recommendation=AsyncMock(return_value=None))
    stats = AsyncMock()
    monkeypatch.setattr(ratings, "redis_client", cache)
    monkeypatch.setattr(ratings, "update_movie_stats", stats)
    # Endpoint commits join an outer transaction rolled back on connection close.
    async with engine.connect() as connection:
        await connection.begin()
        async with AsyncSessionLocal(bind=connection) as db:
            users = [
                User(username=name, email=f"{name}@example.org", hashed_password="unused")
                for name in (uuid4().hex, uuid4().hex)
            ]
            movie = Movie(title="Rating fixture")
            db.add_all([*users, movie])
            await db.flush()
            api.dependency_overrides[ratings.get_db] = lambda: db
            api.dependency_overrides[ratings.get_current_user] = lambda: users[0]
            async with AsyncClient(transport=ASGITransport(app=api), base_url="http://test") as client:
                yield client, users, movie.id, cache.invalidate_user_cache, stats


async def test_rating_lifecycle(rating_api):
    client, users, movie_id, invalidate, stats = rating_api
    lookup = f"/ratings/movie/{movie_id}"
    created = await client.post("/ratings", json={"movie_id": movie_id, "rating": 1})
    assert created.status_code == 201, created.text
    path = f"/ratings/{created.json()['id']}"
    for value in (7.5, 10):
        invalidate.reset_mock()
        stats.reset_mock()
        updated = await client.put(path, json={"rating": value})
        assert updated.status_code == 200, updated.text
        assert updated.json()["rating"] == value
        assert (await client.get(lookup)).json() == updated.json()
        invalidate.assert_awaited_once_with(users[0].id)
        stats.assert_awaited_once_with(movie_id)

    listing = (await client.get("/ratings")).json()
    assert [(r["movie_title"], r["rating"]) for r in listing] == [("Rating fixture", 10)]
    assert (await client.get("/ratings/stats/summary")).json() == {
        "total_ratings": 1, "average_rating": 10, "highest_rating": 10, "lowest_rating": 10,
    }
    invalidate.reset_mock()
    stats.reset_mock()
    deleted = await client.delete(path)
    assert deleted.status_code == 204 and deleted.content == b""
    invalidate.assert_awaited_once_with(users[0].id)
    stats.assert_awaited_once_with(movie_id)
    assert (await client.get(lookup)).status_code == 404
    assert (await client.get("/ratings/stats/summary")).json() == {
        "total_ratings": 0, "average_rating": 0, "highest_rating": 0, "lowest_rating": 0,
    }


async def test_rating_write_rejections(rating_api):
    client, users, movie_id, invalidate, stats = rating_api
    payload = {"movie_id": movie_id, "rating": 6}
    assert (await client.post("/ratings", json=dict(payload, movie_id=-1))).status_code == 404
    created = await client.post("/ratings", json=payload)
    assert created.status_code == 201
    path = f"/ratings/{created.json()['id']}"
    invalidate.reset_mock()
    stats.reset_mock()
    assert (await client.post("/ratings", json=payload)).status_code == 400
    for value in (0.5, 10.5, 6.25):
        assert (await client.put(path, json={"rating": value})).status_code == 422
        assert (await client.post("/ratings", json=dict(payload, rating=value))).status_code == 422

    users.reverse()  # Switch the authenticated dependency to the second user.
    assert (await client.get(f"/ratings/movie/{movie_id}")).status_code == 404
    for target in (path, "/ratings/-1"):
        assert (await client.put(target, json={"rating": 9})).status_code == 404
        assert (await client.delete(target)).status_code == 404
    users.reverse()
    assert (await client.get(f"/ratings/movie/{movie_id}")).json() == created.json()
    invalidate.assert_not_awaited()
    stats.assert_not_awaited()
