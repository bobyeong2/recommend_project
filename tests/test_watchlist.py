import asyncio
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, func

from app.core.database import AsyncSessionLocal
from app.main import app
from app.models.movie import Movie


async def _register_and_login(client, username):
    credentials = {"email": f"{username}@test.com", "username": username, "password": "Test1234!"}
    register_response = await client.post("/api/v1/auth/register", json=credentials)
    assert register_response.status_code == 201, register_response.text

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": credentials["email"], "password": credentials["password"]},
    )
    assert login_response.status_code == 200, login_response.text
    return login_response.json()


async def _a_movie_id() -> int:
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Movie.id).limit(1))
        return result.scalar_one()


@pytest.mark.asyncio
async def test_add_then_list_and_ids():
    movie_id = await _a_movie_id()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"wl{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        add_response = await client.post(f"/api/v1/watchlist/{movie_id}", headers=headers)
        assert add_response.status_code == 200, add_response.text
        assert add_response.json()["movie_id"] == movie_id

        ids_response = await client.get("/api/v1/watchlist/ids", headers=headers)
        assert ids_response.json() == [movie_id]

        list_response = await client.get("/api/v1/watchlist", headers=headers)
        assert len(list_response.json()) == 1
        assert list_response.json()[0]["movie_id"] == movie_id


@pytest.mark.asyncio
async def test_concurrent_add_does_not_500_or_duplicate():
    """
    같은 사용자가 같은 영화를 거의 동시에 두 번 찜하면(더블클릭 등), 조회-후-삽입
    사이의 레이스로 한쪽이 UniqueConstraint 위반 500을 낼 수 있었음 -> 둘 다 200이고
    실제 행은 하나만 생겨야 함.
    """
    movie_id = await _a_movie_id()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"wlrace{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}
        user_id = (await client.get("/api/v1/auth/me", headers=headers)).json()["id"]

        responses = await asyncio.gather(
            client.post(f"/api/v1/watchlist/{movie_id}", headers=headers),
            client.post(f"/api/v1/watchlist/{movie_id}", headers=headers),
        )

        for response in responses:
            assert response.status_code == 200, response.text

        from app.models.watchlist import Watchlist

        async with AsyncSessionLocal() as db:
            count = (
                await db.execute(
                    select(func.count()).select_from(Watchlist).where(
                        Watchlist.movie_id == movie_id, Watchlist.user_id == user_id
                    )
                )
            ).scalar_one()
        assert count == 1


@pytest.mark.asyncio
async def test_add_is_idempotent():
    movie_id = await _a_movie_id()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"wl{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        first = await client.post(f"/api/v1/watchlist/{movie_id}", headers=headers)
        second = await client.post(f"/api/v1/watchlist/{movie_id}", headers=headers)
        assert first.status_code == 200
        assert second.status_code == 200

        ids_response = await client.get("/api/v1/watchlist/ids", headers=headers)
        assert ids_response.json() == [movie_id]  # 중복 등록되지 않음


@pytest.mark.asyncio
async def test_remove_is_idempotent():
    movie_id = await _a_movie_id()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"wl{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        await client.post(f"/api/v1/watchlist/{movie_id}", headers=headers)

        first_delete = await client.delete(f"/api/v1/watchlist/{movie_id}", headers=headers)
        second_delete = await client.delete(f"/api/v1/watchlist/{movie_id}", headers=headers)
        assert first_delete.status_code == 204
        assert second_delete.status_code == 204  # 이미 없어도 에러 없음

        ids_response = await client.get("/api/v1/watchlist/ids", headers=headers)
        assert ids_response.json() == []


@pytest.mark.asyncio
async def test_add_nonexistent_movie_returns_404():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"wl{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        response = await client.post("/api/v1/watchlist/999999999", headers=headers)
        assert response.status_code == 404


@pytest.mark.asyncio
async def test_watchlist_requires_auth():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/watchlist")
        assert response.status_code == 403


@pytest.mark.asyncio
async def test_watchlist_is_isolated_per_user():
    movie_id = await _a_movie_id()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens_a = await _register_and_login(client, f"wla{uuid4().hex[:10]}")
        tokens_b = await _register_and_login(client, f"wlb{uuid4().hex[:10]}")

        await client.post(
            f"/api/v1/watchlist/{movie_id}",
            headers={"Authorization": f"Bearer {tokens_a['access_token']}"},
        )

        ids_b = await client.get(
            "/api/v1/watchlist/ids",
            headers={"Authorization": f"Bearer {tokens_b['access_token']}"},
        )
        assert ids_b.json() == []  # user_a의 찜 목록이 user_b에게 보이면 안 됨
