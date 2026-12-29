from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import inspect, text

from app.api.v1.endpoints import ratings
from app.core.database import engine
from app.main import app
from app.services.movie_stats_updater import update_movie_stats


@pytest.fixture
async def stats_case():
    # init_test_db omits the training table queried by the background task.
    movie_id = 100_000_000 + uuid4().int % 900_000_000
    username = f"stats{uuid4().hex[:12]}"
    params = {"id": movie_id}
    async with engine.begin() as conn:
        has_training = await conn.run_sync(
            lambda sync: inspect(sync).has_table("training_ratings")
        )
        if not has_training:
            await conn.execute(text(
                "CREATE TABLE training_ratings (movie_id INT, rating FLOAT)"
            ))
        await conn.execute(text(
            "INSERT INTO movies (id, title) VALUES (:id, 'Stats test')"
        ), params)
    try:
        yield movie_id, username
    finally:
        async with engine.begin() as conn:
            await conn.execute(text("DELETE FROM user_ratings WHERE movie_id = :id"), params)
            await conn.execute(text("DELETE FROM movie_stats WHERE movie_id = :id"), params)
            await conn.execute(text("DELETE FROM movies WHERE id = :id"), params)
            await conn.execute(
                text("DELETE FROM users WHERE email = :email"),
                {"email": f"{username}@test.com"},
            )
            if not has_training:
                await conn.execute(text("DROP TABLE training_ratings"))


@pytest.mark.asyncio
async def test_rating_mutations_refresh_stats(stats_case, monkeypatch):
    stats_movie, username = stats_case
    updater = AsyncMock(wraps=update_movie_stats)
    monkeypatch.setattr(ratings, "update_movie_stats", updater)

    async def assert_stats(average, count):
        updater.assert_awaited_once_with(stats_movie)
        updater.reset_mock()
        async with engine.connect() as conn:
            result = await conn.execute(text(
                "SELECT avg_rating, rating_count FROM movie_stats WHERE movie_id = :id"
            ), {"id": stats_movie})
            assert tuple(result.one()) == (average, count)

    credentials = {"email": f"{username}@test.com", "password": "Test1234!"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/auth/register", json={**credentials, "username": username}
        )
        assert response.status_code == 201, response.text
        response = await client.post("/api/v1/auth/login", json=credentials)
        assert response.status_code == 200, response.text
        client.headers["Authorization"] = f"Bearer {response.json()['access_token']}"

        response = await client.post(
            "/api/v1/ratings", json={"movie_id": stats_movie, "rating": 8.5}
        )
        assert response.status_code == 201, response.text
        await assert_stats(8.5, 1)

        url = f"/api/v1/ratings/{response.json()['id']}"
        response = await client.put(url, json={"rating": 6.0})
        assert response.status_code == 200, response.text
        await assert_stats(6.0, 1)

        response = await client.delete(url)
        assert response.status_code == 204, response.text
        await assert_stats(0, 0)
