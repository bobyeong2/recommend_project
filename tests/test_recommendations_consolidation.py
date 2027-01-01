from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from tests.auth_client import auth_client
from sqlalchemy import text

from app.api.v1.endpoints import recommendations
from app.core.database import AsyncSessionLocal, engine
from app.models.user_rating import UserRating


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


@pytest.mark.asyncio
async def test_cached_candidate_rated_without_invalidation(monkeypatch):
    generate = AsyncMock(wraps=recommendations._generate_recommendations)
    monkeypatch.setattr(recommendations, "_generate_recommendations", generate)
    async with auth_client() as client:
        tokens = await _register_and_login(client, f"cache{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}
        me = await client.get("/api/v1/auth/me", headers=headers)
        user_id = me.json()["id"]
        url = "/api/v1/recommendations"

        first = await client.get(url, headers=headers)
        assert first.status_code == 200, first.text
        movie_id = first.json()["recommendations"][0]["movie_id"]
        cached = await client.get(url, headers=headers)
        assert cached.status_code == 200, cached.text
        assert cached.json() == first.json()
        generate.assert_awaited_once()

        # Bypass the rating endpoint so the Redis version stays unchanged.
        async with AsyncSessionLocal() as db:
            db.add(UserRating(user_id=user_id, movie_id=movie_id, rating=9.0))
            await db.commit()

        fresh = await client.get(url, headers=headers)
        assert fresh.status_code == 200, fresh.text
        assert movie_id not in {item["movie_id"] for item in fresh.json()["recommendations"]}
        assert generate.await_count == 2


@pytest.mark.asyncio
async def test_non_admin_cannot_view_other_users_recommendations():
    async with auth_client() as client:
        tokens_a = await _register_and_login(client, f"usera{uuid4().hex[:10]}")
        username_b = f"userb{uuid4().hex[:10]}"
        tokens_b = await _register_and_login(client, username_b)

        # user_b의 id를 알아내기 위해 /me 호출
        me_b = await client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {tokens_b['access_token']}"}
        )
        user_b_id = me_b.json()["id"]

        # user_a(비관리자)가 user_b의 추천을 조회하려 하면 거부되어야 함
        response = await client.get(
            f"/api/v1/recommendations/{user_b_id}",
            headers={"Authorization": f"Bearer {tokens_a['access_token']}"},
        )
        assert response.status_code == 403, response.text


@pytest.mark.asyncio
async def test_admin_can_view_and_results_match_self_service():
    async with auth_client() as client:
        username = f"selfsvc{uuid4().hex[:10]}"
        tokens = await _register_and_login(client, username)
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        me = await client.get("/api/v1/auth/me", headers=headers)
        user_id = me.json()["id"]

        async with engine.begin() as conn:
            await conn.execute(
                text("UPDATE users SET role = 'admin' WHERE id = :id"), {"id": user_id}
            )

        self_service = await client.get("/api/v1/recommendations", headers=headers)
        assert self_service.status_code == 200, self_service.text

        via_admin_path = await client.get(f"/api/v1/recommendations/{user_id}", headers=headers)
        assert via_admin_path.status_code == 200, via_admin_path.text

        # 캐시를 공유하므로 두 경로가 완전히 동일한 결과를 반환해야 함 (일관성 검증)
        assert self_service.json() == via_admin_path.json()
