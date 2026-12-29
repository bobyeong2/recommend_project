from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.redis_client import redis_client
from app.main import app


@pytest.fixture
def credentials():
    username = f"tok{uuid4().hex[:12]}"
    return {"email": f"{username}@test.com", "username": username, "password": "Test1234!"}


async def _register_and_login(client, credentials):
    register_response = await client.post("/api/v1/auth/register", json=credentials)
    assert register_response.status_code == 201, register_response.text

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": credentials["email"], "password": credentials["password"]},
    )
    assert login_response.status_code == 200, login_response.text
    return login_response.json()


@pytest.mark.asyncio
async def test_refresh_token_cannot_be_reused(credentials):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, credentials)
        old_refresh = tokens["refresh_token"]

        # 첫 refresh는 성공해야 함
        first = await client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
        assert first.status_code == 200, first.text
        new_tokens = first.json()
        assert new_tokens["refresh_token"] != old_refresh

        # 같은 refresh_token 재사용(replay) 시도는 거부되어야 함
        replay = await client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
        assert replay.status_code == 401, replay.text

        # 새로 발급받은 refresh_token은 정상적으로 다시 사용 가능해야 함
        second = await client.post("/api/v1/auth/refresh", json={"refresh_token": new_tokens["refresh_token"]})
        assert second.status_code == 200, second.text


@pytest.mark.asyncio
async def test_logout_revokes_access_token(credentials):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, credentials)
        access_token = tokens["access_token"]
        headers = {"Authorization": f"Bearer {access_token}"}

        # 로그아웃 전에는 정상 동작
        me_before = await client.get("/api/v1/auth/me", headers=headers)
        assert me_before.status_code == 200, me_before.text

        logout_response = await client.post("/api/v1/auth/logout", headers=headers)
        assert logout_response.status_code == 200, logout_response.text

        # 로그아웃 후 같은 access token은 더 이상 통하지 않아야 함
        me_after = await client.get("/api/v1/auth/me", headers=headers)
        assert me_after.status_code == 401, me_after.text


@pytest.mark.asyncio
async def test_logout_also_revokes_provided_refresh_token(credentials):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, credentials)
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        logout_response = await client.post(
            "/api/v1/auth/logout",
            headers=headers,
            json={"refresh_token": tokens["refresh_token"]},
        )
        assert logout_response.status_code == 200, logout_response.text

        refresh_attempt = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        )
        assert refresh_attempt.status_code == 401, refresh_attempt.text


@pytest.mark.asyncio
async def test_logout_fails_closed_when_refresh_token_blacklist_write_fails(credentials, monkeypatch):
    """
    access token 블랙리스트 등록은 성공하고 refresh token 쪽만 실패하는 경우,
    로그아웃이 200(성공)을 반환해서는 안 됨 - 그러면 사용자는 로그아웃됐다고
    믿지만 탈취된 refresh token은 계속 유효한 상태로 남게 됨.
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        tokens = await _register_and_login(client, credentials)
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        original_blacklist_token = redis_client.blacklist_token
        mock_blacklist = AsyncMock(side_effect=[True, False])
        monkeypatch.setattr(redis_client, "blacklist_token", mock_blacklist)
        try:
            logout_response = await client.post(
                "/api/v1/auth/logout",
                headers=headers,
                json={"refresh_token": tokens["refresh_token"]},
            )
        finally:
            monkeypatch.setattr(redis_client, "blacklist_token", original_blacklist_token)

        assert logout_response.status_code == 503, logout_response.text


@pytest.mark.asyncio
async def test_two_logins_produce_distinct_tokens(credentials):
    """jti가 없으면 같은 초(second)에 발급된 토큰이 동일한 문자열이 될 수 있었음."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        register_response = await client.post("/api/v1/auth/register", json=credentials)
        assert register_response.status_code == 201, register_response.text

        login_payload = {"email": credentials["email"], "password": credentials["password"]}
        first = await client.post("/api/v1/auth/login", json=login_payload)
        second = await client.post("/api/v1/auth/login", json=login_payload)
        assert first.json()["access_token"] != second.json()["access_token"]
        assert first.json()["refresh_token"] != second.json()["refresh_token"]


@pytest.mark.asyncio
async def test_ready_endpoint_reports_ok():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/ready")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "ready"
        assert body["checks"]["database"] == "ok"
