from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.main import app


@pytest.mark.asyncio
async def test_login_rate_limit_returns_429_after_threshold(monkeypatch):
    # 테스트 스위트의 다른 요청들은 TESTING=true로 rate limit이 꺼져 있음.
    # 이 테스트만 한도 동작 자체를 검증하기 위해 일시적으로 켬.
    monkeypatch.setattr(settings, "TESTING", False)

    credentials = {
        "email": f"ratelimit{uuid4().hex[:10]}@test.com",
        "username": f"ratelimit{uuid4().hex[:10]}",
        "password": "Test1234!",
    }
    # 혹시 모를 버킷 충돌을 피하기 위해 테스트 전용 IP 사용
    fake_ip = f"203.0.113.{uuid4().int % 250 + 1}"
    headers = {"x-forwarded-for": fake_ip}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        register_response = await client.post("/api/v1/auth/register", json=credentials, headers=headers)
        assert register_response.status_code == 201, register_response.text

        login_payload = {"email": credentials["email"], "password": "wrong-password"}

        statuses = []
        for _ in range(12):
            response = await client.post("/api/v1/auth/login", json=login_payload, headers=headers)
            statuses.append(response.status_code)

        # 처음 10회는 (비밀번호가 틀렸으므로) 401, 그 이후는 429여야 함
        assert statuses[:10] == [401] * 10
        assert statuses[10:] == [429] * 2


@pytest.mark.asyncio
async def test_recommendations_rate_limit_triggers_per_user(monkeypatch):
    monkeypatch.setattr(settings, "TESTING", False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"ratelimitrec{uuid4().hex[:10]}"
        credentials = {"email": f"{username}@test.com", "username": username, "password": "Test1234!"}
        await client.post("/api/v1/auth/register", json=credentials)
        login = await client.post(
            "/api/v1/auth/login", json={"email": credentials["email"], "password": credentials["password"]}
        )
        assert login.status_code == 200, login.text
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        statuses = []
        for _ in range(62):
            response = await client.get("/api/v1/recommendations", headers=headers)
            statuses.append(response.status_code)

        assert statuses[:60] == [200] * 60
        assert statuses[60:] == [429] * 2
