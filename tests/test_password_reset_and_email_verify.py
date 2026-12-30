from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


async def _register_and_login(client, username, password="Test1234!"):
    credentials = {"email": f"{username}@test.com", "username": username, "password": password}
    register_response = await client.post("/api/v1/auth/register", json=credentials)
    assert register_response.status_code == 201, register_response.text

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": credentials["email"], "password": password},
    )
    assert login_response.status_code == 200, login_response.text
    return login_response.json()


@pytest.mark.asyncio
async def test_password_reset_request_is_indistinguishable_for_unknown_email():
    """이메일 존재 여부를 노출하면 안 되므로, 가입 여부와 무관하게 메시지가 같아야 함"""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"pwr{uuid4().hex[:10]}"
        await _register_and_login(client, username)

        known = await client.post(
            "/api/v1/auth/password-reset/request", json={"email": f"{username}@test.com"}
        )
        unknown = await client.post(
            "/api/v1/auth/password-reset/request", json={"email": "no-such-user-xyz@test.com"}
        )

        assert known.status_code == 200
        assert unknown.status_code == 200
        assert known.json() == unknown.json()


@pytest.mark.asyncio
async def test_password_reset_full_flow():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"pwrflow{uuid4().hex[:10]}"
        email = f"{username}@test.com"
        await _register_and_login(client, username, password="OldPass123!")

        from app.core.redis_client import redis_client

        # 실제 이메일 발송은 없으므로(SMTP 미설정), 토큰은 Redis에서 직접 추출함.
        # 엔드포인트 자체는 이메일 내용에 토큰을 실어 보내는 것과 동일한 토큰을 씀
        import secrets as _secrets
        from unittest.mock import patch

        fixed_token = "test-fixed-token-" + uuid4().hex
        with patch.object(_secrets, "token_urlsafe", return_value=fixed_token):
            request_response = await client.post(
                "/api/v1/auth/password-reset/request", json={"email": email}
            )
        assert request_response.status_code == 200

        confirm_response = await client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": fixed_token, "new_password": "NewPass456!"},
        )
        assert confirm_response.status_code == 200

        old_login = await client.post(
            "/api/v1/auth/login", json={"email": email, "password": "OldPass123!"}
        )
        assert old_login.status_code == 401

        new_login = await client.post(
            "/api/v1/auth/login", json={"email": email, "password": "NewPass456!"}
        )
        assert new_login.status_code == 200

        # 같은 토큰 재사용 불가
        reuse_response = await client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": fixed_token, "new_password": "AnotherPass789!"},
        )
        assert reuse_response.status_code == 400


@pytest.mark.asyncio
async def test_password_reset_confirm_rejects_invalid_token():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": "this-token-does-not-exist", "new_password": "NewPass456!"},
        )
        assert response.status_code == 400


@pytest.mark.asyncio
async def test_password_reset_confirm_enforces_password_policy():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": "irrelevant", "new_password": "short"},  # 정책 위반(특수문자/숫자 없음)
        )
        assert response.status_code == 422  # 토큰 조회 전에 스키마 검증에서 먼저 걸림


@pytest.mark.asyncio
async def test_email_verification_full_flow():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"ever{uuid4().hex[:10]}"
        tokens = await _register_and_login(client, username)
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        me_before = await client.get("/api/v1/auth/me", headers=headers)
        assert me_before.json()["is_verified"] is False

        import secrets as _secrets
        from unittest.mock import patch

        fixed_token = "test-fixed-verify-token-" + uuid4().hex
        with patch.object(_secrets, "token_urlsafe", return_value=fixed_token):
            request_response = await client.post("/api/v1/auth/email-verify/request", headers=headers)
        assert request_response.status_code == 200

        confirm_response = await client.post(
            "/api/v1/auth/email-verify/confirm", json={"token": fixed_token}
        )
        assert confirm_response.status_code == 200

        me_after = await client.get("/api/v1/auth/me", headers=headers)
        assert me_after.json()["is_verified"] is True

        # 이미 인증된 상태에서 재요청하면 메일을 또 보내지 않고 바로 메시지만 반환
        second_request = await client.post("/api/v1/auth/email-verify/request", headers=headers)
        assert second_request.status_code == 200
        assert "이미" in second_request.json()["message"]


@pytest.mark.asyncio
async def test_email_verification_requires_auth():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/auth/email-verify/request")
        assert response.status_code == 403


@pytest.mark.asyncio
async def test_email_verification_confirm_rejects_invalid_token():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/auth/email-verify/confirm", json={"token": "no-such-token"}
        )
        assert response.status_code == 400


async def _reset_password_via_token(client, email, new_password, fixed_token):
    import secrets as _secrets
    from unittest.mock import patch

    with patch.object(_secrets, "token_urlsafe", return_value=fixed_token):
        request_response = await client.post(
            "/api/v1/auth/password-reset/request", json={"email": email}
        )
    assert request_response.status_code == 200

    confirm_response = await client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": fixed_token, "new_password": new_password},
    )
    assert confirm_response.status_code == 200


@pytest.mark.asyncio
async def test_password_reset_invalidates_existing_access_token():
    """
    탈취된 토큰이 있었다고 가정해도, 비밀번호를 재설정하면 그 전에 발급된
    access token은 만료 시한(15분)과 무관하게 즉시 못 쓰게 돼야 함
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"pwrtok{uuid4().hex[:10]}"
        email = f"{username}@test.com"
        old_tokens = await _register_and_login(client, username, password="OldPass123!")
        old_headers = {"Authorization": f"Bearer {old_tokens['access_token']}"}

        me_before = await client.get("/api/v1/auth/me", headers=old_headers)
        assert me_before.status_code == 200

        await _reset_password_via_token(
            client, email, "NewPass456!", "fixed-token-" + uuid4().hex
        )

        me_after = await client.get("/api/v1/auth/me", headers=old_headers)
        assert me_after.status_code == 401


@pytest.mark.asyncio
async def test_password_reset_invalidates_existing_refresh_token():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"pwrreftok{uuid4().hex[:10]}"
        email = f"{username}@test.com"
        old_tokens = await _register_and_login(client, username, password="OldPass123!")

        await _reset_password_via_token(
            client, email, "NewPass456!", "fixed-token-" + uuid4().hex
        )

        refresh_response = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": old_tokens["refresh_token"]}
        )
        assert refresh_response.status_code == 401


@pytest.mark.asyncio
async def test_new_tokens_after_reset_remain_valid():
    """재설정 이후 새로 로그인해서 받은 토큰은 당연히 정상 동작해야 함 (버전 체크가 과하게 막지 않는지 확인)"""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"pwrnewtok{uuid4().hex[:10]}"
        email = f"{username}@test.com"
        await _register_and_login(client, username, password="OldPass123!")

        await _reset_password_via_token(
            client, email, "NewPass456!", "fixed-token-" + uuid4().hex
        )

        new_login = await client.post(
            "/api/v1/auth/login", json={"email": email, "password": "NewPass456!"}
        )
        assert new_login.status_code == 200
        new_headers = {"Authorization": f"Bearer {new_login.json()['access_token']}"}

        me_response = await client.get("/api/v1/auth/me", headers=new_headers)
        assert me_response.status_code == 200

        refresh_response = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": new_login.json()["refresh_token"]}
        )
        assert refresh_response.status_code == 200


@pytest.mark.asyncio
async def test_stale_reset_link_rejected_after_another_reset_already_happened():
    """
    같은 계정으로 재설정 링크를 두 번 요청했다가(예: 메일이 안 와서 재전송 요청)
    먼저 받은 링크로 이미 재설정을 완료한 뒤, 나중에 받은(또는 먼저 받았지만 나중에
    클릭한) 다른 링크를 또 쓰려고 하면 거부돼야 함 - 그렇지 않으면 둘 다 30분 TTL
    동안 독립적으로 유효해서, 공격자가 예전에 가로챈 링크로 비밀번호를 다시 바꿔버릴
    여지가 있었음
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"stale{uuid4().hex[:10]}"
        email = f"{username}@test.com"
        await _register_and_login(client, username, password="OldPass123!")

        from app.core.redis_client import redis_client
        from app.models.user import User
        from sqlalchemy import select
        from app.core.database import AsyncSessionLocal

        async with AsyncSessionLocal() as db:
            user = (await db.execute(select(User).where(User.email == email))).scalar_one()
            user_id = user.id
            original_version = user.token_version

        stale_token = "stale-token-" + uuid4().hex
        # "예전에 발급됐던" 토큰을 직접 흉내냄 (당시의 token_version을 그대로 묶어서)
        await redis_client.create_one_time_token(
            "pwreset", stale_token, f"{user_id}:{original_version}", 30 * 60
        )

        # 그 사이 다른 재설정 링크로 먼저 비밀번호를 바꿈 (token_version 증가)
        await _reset_password_via_token(client, email, "NewPass456!", "fresh-token-" + uuid4().hex)

        # 이제 예전 토큰을 쓰려고 하면 거부되어야 함
        stale_confirm = await client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": stale_token, "new_password": "AttackerPass999!"},
        )
        assert stale_confirm.status_code == 400

        # 공격자의 시도가 반영되지 않았는지 확인 (여전히 두 번째로 설정한 비밀번호여야 함)
        login_with_new = await client.post(
            "/api/v1/auth/login", json={"email": email, "password": "NewPass456!"}
        )
        assert login_with_new.status_code == 200


@pytest.mark.asyncio
async def test_password_reset_request_cooldown_prevents_repeated_dispatch():
    """
    같은 이메일로 60초 안에 재요청하면, 두 번째 요청에서는 새 토큰을 만들지 않음
    (특정 수신자 메일함을 반복 요청으로 스팸 발송하는 것을 막기 위함) - 응답
    메시지는 매번 동일하지만(그 자체로는 쿨다운 동작을 증명 못 함), 실제로 두
    번째 호출 시점에 발급된 토큰은 유효하지 않아야 함을 직접 확인함
    """
    import secrets as _secrets
    from unittest.mock import patch

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        username = f"cooldown{uuid4().hex[:10]}"
        email = f"{username}@test.com"
        await _register_and_login(client, username)

        first_token = "cooldown-first-" + uuid4().hex
        with patch.object(_secrets, "token_urlsafe", return_value=first_token):
            first = await client.post("/api/v1/auth/password-reset/request", json={"email": email})
        assert first.status_code == 200

        second_token = "cooldown-second-" + uuid4().hex
        with patch.object(_secrets, "token_urlsafe", return_value=second_token):
            second = await client.post("/api/v1/auth/password-reset/request", json={"email": email})
        assert second.status_code == 200
        assert first.json() == second.json()  # 응답 메시지로는 쿨다운 여부가 드러나면 안 됨

        # 쿨다운 때문에 두 번째 토큰은 애초에 생성되지 않았어야 함
        second_confirm = await client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": second_token, "new_password": "ShouldNotWork123!"},
        )
        assert second_confirm.status_code == 400

        # 반면 첫 번째 토큰은 정상적으로 발급되어 있었어야 함
        first_confirm = await client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": first_token, "new_password": "ShouldWork123!"},
        )
        assert first_confirm.status_code == 200
