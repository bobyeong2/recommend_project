import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_onboarding_movies_are_diverse_and_unique():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/movies/onboarding")
        assert response.status_code == 200

        movies = response.json()
        assert 1 <= len(movies) <= 12

        ids = [m["id"] for m in movies]
        assert len(ids) == len(set(ids))  # 중복 없음

        for movie in movies:
            assert movie["title"]


@pytest.mark.asyncio
async def test_onboarding_is_public():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/movies/onboarding")
        assert response.status_code == 200  # 인증 없이도 접근 가능
