from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, update

from app.core.database import AsyncSessionLocal
from app.core.metrics import metrics
from app.main import app
from app.models.user import User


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


def _counter_value(counter, **labels):
    if labels:
        return counter.labels(**labels)._value.get()
    return counter._value.get()


@pytest.mark.asyncio
async def test_embedding_coverage_requires_admin():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"covreq{uuid4().hex[:10]}")
        response = await client.get(
            "/api/v1/recommendations/embedding-coverage",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        assert response.status_code == 403


@pytest.mark.asyncio
async def test_embedding_coverage_returns_shape_for_admin():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"covadm{uuid4().hex[:10]}"
        tokens = await _register_and_login(client, username)

        async with AsyncSessionLocal() as db:
            await db.execute(update(User).where(User.email == f"{username}@test.com").values(role="admin"))
            await db.commit()

        response = await client.get(
            "/api/v1/recommendations/embedding-coverage",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert set(body.keys()) == {"eligible_users", "users_with_embedding", "coverage_ratio"}
        assert body["users_with_embedding"] <= body["eligible_users"]
        assert 0.0 <= body["coverage_ratio"] <= 1.0


@pytest.mark.asyncio
async def test_rating_a_shown_recommendation_counts_as_conversion():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"conv{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        rec_response = await client.get("/api/v1/recommendations", headers=headers)
        assert rec_response.status_code == 200
        rec_body = rec_response.json()
        strategy = rec_body["strategy"]
        movie_id = rec_body["recommendations"][0]["movie_id"]

        before = _counter_value(metrics.recommendation_conversions, strategy=strategy)

        rate_response = await client.post(
            "/api/v1/ratings", json={"movie_id": movie_id, "rating": 8}, headers=headers
        )
        assert rate_response.status_code == 201

        after = _counter_value(metrics.recommendation_conversions, strategy=strategy)
        assert after == before + 1


@pytest.mark.asyncio
async def test_rating_an_unrecommended_movie_does_not_count_as_conversion():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"noconv{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        rec_response = await client.get("/api/v1/recommendations", headers=headers)
        strategy = rec_response.json()["strategy"]
        shown_ids = {item["movie_id"] for item in rec_response.json()["recommendations"]}

        async with AsyncSessionLocal() as db:
            from app.models.movie import Movie
            result = await db.execute(select(Movie.id).where(Movie.id.notin_(shown_ids)).limit(1))
            other_movie_id = result.scalar_one()

        before = _counter_value(metrics.recommendation_conversions, strategy=strategy)

        rate_response = await client.post(
            "/api/v1/ratings", json={"movie_id": other_movie_id, "rating": 7}, headers=headers
        )
        assert rate_response.status_code == 201

        after = _counter_value(metrics.recommendation_conversions, strategy=strategy)
        assert after == before  # 추천에 없던 영화는 전환으로 집계되면 안 됨


@pytest.mark.asyncio
async def test_delete_then_recreate_does_not_double_count_conversion():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, f"dupconv{uuid4().hex[:10]}")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        rec_response = await client.get("/api/v1/recommendations", headers=headers)
        strategy = rec_response.json()["strategy"]
        movie_id = rec_response.json()["recommendations"][0]["movie_id"]

        before = _counter_value(metrics.recommendation_conversions, strategy=strategy)

        create_response = await client.post(
            "/api/v1/ratings", json={"movie_id": movie_id, "rating": 8}, headers=headers
        )
        rating_id = create_response.json()["id"]
        after_first = _counter_value(metrics.recommendation_conversions, strategy=strategy)
        assert after_first == before + 1

        await client.delete(f"/api/v1/ratings/{rating_id}", headers=headers)
        recreate_response = await client.post(
            "/api/v1/ratings", json={"movie_id": movie_id, "rating": 6}, headers=headers
        )
        assert recreate_response.status_code == 201

        after_second = _counter_value(metrics.recommendation_conversions, strategy=strategy)
        assert after_second == after_first  # 같은 노출 기록으로 두 번 집계되면 안 됨


@pytest.mark.asyncio
async def test_admin_viewing_another_users_recommendations_does_not_record_impression():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        target_username = f"tgt{uuid4().hex[:10]}"
        target_tokens = await _register_and_login(client, target_username)
        target_me = await client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {target_tokens['access_token']}"}
        )
        target_user_id = target_me.json()["id"]

        admin_username = f"admview{uuid4().hex[:10]}"
        admin_tokens = await _register_and_login(client, admin_username)
        async with AsyncSessionLocal() as db:
            await db.execute(update(User).where(User.email == f"{admin_username}@test.com").values(role="admin"))
            await db.commit()

        # 관리자가 target 사용자의 추천을 대신 조회함 (target은 이걸 본 적 없음)
        admin_view = await client.get(
            f"/api/v1/recommendations/{target_user_id}",
            headers={"Authorization": f"Bearer {admin_tokens['access_token']}"},
        )
        assert admin_view.status_code == 200
        strategy = admin_view.json()["strategy"]
        shown_movie_id = admin_view.json()["recommendations"][0]["movie_id"]

        before = _counter_value(metrics.recommendation_conversions, strategy=strategy)

        # target이 "관리자가 봤던" 그 영화를 평가함 - 자신은 추천으로 받아본 적
        # 없으므로 전환으로 집계되면 안 됨
        rate_response = await client.post(
            "/api/v1/ratings",
            json={"movie_id": shown_movie_id, "rating": 7},
            headers={"Authorization": f"Bearer {target_tokens['access_token']}"},
        )
        assert rate_response.status_code == 201

        after = _counter_value(metrics.recommendation_conversions, strategy=strategy)
        assert after == before
