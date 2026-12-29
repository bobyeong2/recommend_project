from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
def credentials():
    username = f"usr{uuid4().hex[:12]}"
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
async def test_update_username_to_already_taken_name_returns_409(credentials):
    other_credentials = {
        "email": f"other{uuid4().hex[:12]}@test.com",
        "username": f"other{uuid4().hex[:12]}",
        "password": "Test1234!",
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await _register_and_login(client, other_credentials)
        tokens = await _register_and_login(client, credentials)
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        response = await client.put(
            "/api/v1/users/me",
            headers=headers,
            json={"username": other_credentials["username"]},
        )

        assert response.status_code == 409, response.text
