import asyncio
from http.cookies import SimpleCookie
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from jose import jwt
from app.core.config import settings

from redis.exceptions import RedisError

from app.core.redis_client import redis_client
from app.core.security import (
    ALGORITHM, AUTH_VERSION, REFRESH_TOKEN_EXPIRE_DAYS,
    create_access_token, create_refresh_token, decode_token,
)
from tests.auth_client import auth_client

COOKIE = "__Secure-refresh"


def _assert_cookie(response, deleted=False):
    assert response.headers["cache-control"] == "no-store"
    cookie = SimpleCookie(response.headers["set-cookie"])[COOKIE]
    assert cookie["secure"] and cookie["httponly"]
    assert cookie["samesite"].lower() == "strict"
    assert cookie["path"] == "/api/v1/auth" and not cookie["domain"]
    if deleted:
        assert cookie["max-age"] == "0" and not cookie.value
        assert cookie["expires"] == "Thu, 01 Jan 1970 00:00:00 GMT"
    else:
        assert int(cookie["max-age"]) == REFRESH_TOKEN_EXPIRE_DAYS * 86400
        assert decode_token(cookie.value)["auth_version"] == AUTH_VERSION
        assert set(response.json()) == {"access_token", "token_type"}
        assert response.json()["token_type"] == "bearer"


def _pair(response):
    _assert_cookie(response)
    return {**response.json(), "refresh_token": response.cookies[COOKIE]}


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
    return _pair(login_response)


def _headers(tokens):
    return {"Authorization": f"Bearer {tokens['access_token']}"}


async def _refresh(client, token):
    client.cookies.clear()
    client.cookies.set(COOKIE, token, domain="test.example", path="/api/v1/auth")
    return await client.post("/api/v1/auth/refresh")


@pytest.mark.asyncio
async def test_concurrent_refresh_claims_token_once(credentials):
    async with auth_client() as client:
        token = (await _register_and_login(client, credentials))["refresh_token"]
        responses = await asyncio.gather(_refresh(client, token), _refresh(client, token))

    winner, replay = sorted(responses, key=lambda response: response.status_code)
    assert (winner.status_code, replay.status_code) == (200, 401)
    jti = decode_token(token)["jti"]
    assert decode_token(winner.cookies[COOKIE])["jti"] != jti
    assert replay.json()["detail"] == "이미 사용되었거나 유효하지 않은 Refresh Token입니다"
    assert await redis_client.is_token_blacklisted(jti)


@pytest.mark.asyncio
async def test_refresh_token_cannot_be_reused(credentials):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        old_refresh = tokens["refresh_token"]

        # 첫 refresh는 성공해야 함
        first = await client.post("/api/v1/auth/refresh")
        assert first.status_code == 200, first.text
        new_tokens = _pair(first)
        assert new_tokens["refresh_token"] != old_refresh

        # 같은 refresh_token 재사용(replay) 시도는 거부되어야 함
        replay = await _refresh(client, old_refresh)
        assert replay.status_code == 401, replay.text

        # 새로 발급받은 refresh_token은 정상적으로 다시 사용 가능해야 함
        second = await _refresh(client, new_tokens["refresh_token"])
        assert second.status_code == 200, second.text


@pytest.mark.asyncio
async def test_logout_revokes_access_token(credentials):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        access_token = tokens["access_token"]
        headers = {"Authorization": f"Bearer {access_token}"}

        # 로그아웃 전에는 정상 동작
        me_before = await client.get("/api/v1/auth/me", headers=headers)
        assert me_before.status_code == 200, me_before.text

        client.cookies.clear()
        logout_response = await client.post("/api/v1/auth/logout", headers=headers)
        assert logout_response.status_code == 200, logout_response.text

        # 로그아웃 후 같은 access token은 더 이상 통하지 않아야 함
        me_after = await client.get("/api/v1/auth/me", headers=headers)
        assert me_after.status_code == 401, me_after.text

        refresh = tokens["refresh_token"]
        assert not await redis_client.is_token_blacklisted(decode_token(refresh)["jti"])
        assert (await _refresh(client, refresh)).status_code == 401


@pytest.mark.asyncio
async def test_logout_also_revokes_provided_refresh_token(credentials):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        logout_response = await client.post(
            "/api/v1/auth/logout",
            headers=headers,
        )
        assert logout_response.status_code == 200, logout_response.text

        _assert_cookie(logout_response, deleted=True)
        assert COOKIE not in client.cookies
        assert await redis_client.is_token_blacklisted(decode_token(tokens["refresh_token"])["jti"])
        refresh_attempt = await _refresh(client, tokens["refresh_token"])
        assert refresh_attempt.status_code == 401, refresh_attempt.text


@pytest.mark.asyncio
async def test_logout_can_retry_after_batch_failure(credentials, monkeypatch):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        with monkeypatch.context() as patch:
            blacklist = AsyncMock(return_value=False)
            patch.setattr(redis_client, "blacklist_tokens", blacklist)
            failed = await client.post("/api/v1/auth/logout", headers=headers)
            assert failed.status_code == 503, failed.text
            blacklist.assert_awaited_once()
            assert len(blacklist.await_args.args[0]) == 2

        retry = await client.post("/api/v1/auth/logout", headers=headers)
        assert retry.status_code == 200, retry.text

        me = await client.get("/api/v1/auth/me", headers=headers)
        assert me.status_code == 401, me.text
        refresh = await _refresh(client, tokens["refresh_token"])
        assert refresh.status_code == 401, refresh.text


@pytest.mark.asyncio
async def test_two_logins_produce_distinct_tokens(credentials):
    """jti가 없으면 같은 초(second)에 발급된 토큰이 동일한 문자열이 될 수 있었음."""
    async with auth_client() as client:
        register_response = await client.post("/api/v1/auth/register", json=credentials)
        assert register_response.status_code == 201, register_response.text

        login_payload = {"email": credentials["email"], "password": credentials["password"]}
        first = await client.post("/api/v1/auth/login", json=login_payload)
        second = await client.post("/api/v1/auth/login", json=login_payload)
        assert first.json()["access_token"] != second.json()["access_token"]
        assert first.cookies[COOKIE] != second.cookies[COOKIE]
        a, b = _pair(first), _pair(second)
        assert decode_token(a["access_token"])["sid"] != decode_token(b["access_token"])["sid"]
        logout = await client.post(
            "/api/v1/auth/logout", headers=_headers(a)
        )
        assert logout.status_code == 200
        assert (await _refresh(client, a["refresh_token"])).status_code == 401
        assert (await client.get("/api/v1/auth/me", headers=_headers(b))).status_code == 200
        assert (await _refresh(client, b["refresh_token"])).status_code == 200


@pytest.mark.asyncio
async def test_ready_endpoint_reports_ok():
    async with auth_client() as client:
        response = await client.get("/ready")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "ready"
        assert body["checks"]["database"] == "ok"


@pytest.mark.asyncio
async def test_logout_revokes_rotated_pair(credentials):
    async with auth_client() as client:
        original = await _register_and_login(client, credentials)
        response = await _refresh(client, original["refresh_token"])
        assert response.status_code == 200
        rotated = _pair(response)
        sid = decode_token(original["access_token"])["sid"]
        for pair in (original, rotated):
            for name in ("access_token", "refresh_token"):
                assert decode_token(pair[name])["sid"] == sid

        logout = await client.post("/api/v1/auth/logout", headers=_headers(original))
        assert logout.status_code == 200
        assert (await client.get("/api/v1/auth/me", headers=_headers(rotated))).status_code == 401
        assert (await _refresh(client, rotated["refresh_token"])).status_code == 401


@pytest.mark.asyncio
async def test_logout_during_rotation(credentials, monkeypatch):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        claim = redis_client.claim_jti_once

        async def claim_then_logout(jti, exp):
            assert await claim(jti, exp)
            logout = await client.post("/api/v1/auth/logout", headers=_headers(tokens))
            assert logout.status_code == 200
            return True

        monkeypatch.setattr(redis_client, "claim_jti_once", claim_then_logout)
        assert (await _refresh(client, tokens["refresh_token"])).status_code == 401
        payload = decode_token(tokens["access_token"])
        assert not await redis_client.redis.exists(f"session:active:{payload['sub']}:{payload['sid']}")


@pytest.mark.asyncio
async def test_invalid_session_claims(credentials):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        payload = decode_token(tokens["access_token"])
        for extra in ({}, {"sid": "bad"}, {"sid": 123}):
            claims = {"sub": payload["sub"], "token_version": payload["token_version"], **extra}
            headers = _headers({"access_token": create_access_token(claims)})
            assert (await client.get("/api/v1/auth/me", headers=headers)).status_code == 401
            assert (await _refresh(client, create_refresh_token(claims))).status_code == 401


@pytest.mark.asyncio
async def test_session_redis_failure(credentials, monkeypatch):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        exists = redis_client.redis.exists

        async def fail_session_lookup(key):
            if key.startswith("session:active:"):
                raise RedisError("session lookup failed")
            return await exists(key)

        monkeypatch.setattr(redis_client.redis, "exists", fail_session_lookup)
        assert (await client.get("/api/v1/auth/me", headers=_headers(tokens))).status_code == 503
        pipeline = redis_client.redis.pipeline

        def failing_pipeline(*args, **kwargs):
            pipe = pipeline(*args, **kwargs)
            pipe.execute = AsyncMock(side_effect=RedisError("session extension failed"))
            return pipe

        monkeypatch.setattr(redis_client.redis, "pipeline", failing_pipeline)
        assert (await _refresh(client, tokens["refresh_token"])).status_code == 503


@pytest.mark.asyncio
async def test_blacklist_lookup_failure_denies_access(credentials, monkeypatch):
    async with auth_client() as client:
        tokens = await _register_and_login(client, credentials)
        jti = decode_token(tokens["access_token"])["jti"]
        exists = redis_client.redis.exists
        failed_lookup = AsyncMock(side_effect=RedisError("blacklist lookup failed"))

        async def fail_blacklist_lookup(key):
            if key == f"blacklist:jti:{jti}":
                return await failed_lookup(key)
            return await exists(key)

        monkeypatch.setattr(redis_client.redis, "exists", fail_blacklist_lookup)
        response = await client.get("/api/v1/auth/me", headers=_headers(tokens))
        failed_lookup.assert_awaited_once_with(f"blacklist:jti:{jti}")
        assert response.status_code == 503, response.text


@pytest.mark.asyncio
async def test_refresh_claim_failure_rejected_as_replay(credentials, monkeypatch):
    async with auth_client() as client:
        token = (await _register_and_login(client, credentials))["refresh_token"]
        jti = decode_token(token)["jti"]
        failed_claim = AsyncMock(side_effect=RedisError("refresh claim failed"))
        monkeypatch.setattr(redis_client.redis, "set", failed_claim)

        response = await _refresh(client, token)
        failed_claim.assert_awaited_once()
        assert failed_claim.await_args.args[0] == f"blacklist:jti:{jti}"
        assert failed_claim.await_args.kwargs["nx"] is True
        assert response.status_code == 401, response.text
        assert response.json()["detail"] == "이미 사용되었거나 유효하지 않은 Refresh Token입니다"


@pytest.mark.asyncio
async def test_password_reset_cooldown_failure_still_sends_email(credentials, monkeypatch):
    async with auth_client() as client:
        await _register_and_login(client, credentials)
        email = credentials["email"]
        redis_set = redis_client.redis.set
        failed_claim = AsyncMock(side_effect=RedisError("cooldown claim failed"))

        async def fail_cooldown(key, *args, **kwargs):
            if key == f"pwreset_cooldown:{email}":
                return await failed_claim(key, *args, **kwargs)
            return await redis_set(key, *args, **kwargs)

        monkeypatch.setattr(redis_client.redis, "set", fail_cooldown)
        with patch("app.api.v1.endpoints.auth.send_email", new_callable=AsyncMock) as send_email:
            response = await client.post("/api/v1/auth/password-reset/request", json={"email": email})

        failed_claim.assert_awaited_once()
        assert failed_claim.await_args.kwargs["nx"] is True
        assert response.status_code == 200, response.text
        send_email.assert_awaited_once()
        assert send_email.await_args.args[0] == email
        assert "/reset-password?token=" in send_email.await_args.args[2]


@pytest.mark.asyncio
async def test_session_ttl_only_extends():
    key = f"session:active:0:{uuid4()}"
    try:
        assert await redis_client.start_session(key, 60)
        assert not await redis_client.start_session(key, 10)
        assert await redis_client.session_active(key, 30)
        assert 30 < await redis_client.redis.ttl(key) <= 60
        assert await redis_client.session_active(key, 120)
        assert 60 < await redis_client.redis.ttl(key) <= 120
    finally:
        await redis_client.redis.delete(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["login", "refresh", "logout"])
@pytest.mark.parametrize("header,value", [
    ("X-CSRF-Guard", None), ("X-CSRF-Guard", "0"),
    ("Origin", None), ("Origin", "https://untrusted.example"),
])
async def test_csrf_guard(endpoint, header, value):
    async with auth_client() as client:
        if value is None:
            del client.headers[header]
        else:
            client.headers[header] = value
        response = await client.post(f"/api/v1/auth/{endpoint}")
        assert response.status_code == 403
        assert response.json()["detail"] == "CSRF check failed"
        assert "set-cookie" not in response.headers
        assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["https://app.example.com", "https://other-app.example.net"])
async def test_csrf_guard_accepts_any_origin_when_wildcard_configured(monkeypatch, origin):
    # Regression test: a literal "*" in BACKEND_CORS_ORIGINS must be treated the
    # same way CORSMiddleware already treats it (match any origin), not as a
    # literal allowed-origin string. The hardcoded origins above are deliberately
    # NOT derived from settings.BACKEND_CORS_ORIGINS - auth_client() normally sets
    # Origin to settings.BACKEND_CORS_ORIGINS[0], which would trivially self-match
    # a wildcard config and hide this exact bug.
    monkeypatch.setattr(settings, "BACKEND_CORS_ORIGINS", ["*"])
    async with auth_client() as client:
        client.headers["Origin"] = origin
        response = await client.post("/api/v1/auth/refresh")
        assert response.status_code == 401  # CSRF passed; rejected for lack of a valid cookie instead
        assert response.json()["detail"] != "CSRF check failed"


@pytest.mark.asyncio
async def test_preflight_and_missing_cookie():
    async with auth_client() as client:
        del client.headers["X-CSRF-Guard"]
        response = await client.options("/api/v1/auth/refresh", headers={
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-CSRF-Guard, Authorization, Content-Type",
        })
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == client.headers["Origin"]
        client.headers["X-CSRF-Guard"] = "1"
        response = await client.post("/api/v1/auth/refresh")
        assert response.status_code == 401
        _assert_cookie(response, deleted=True)
        assert (await _refresh(client, "invalid")).status_code == 401


@pytest.mark.asyncio
async def test_auth_version_cutover(credentials):
    async with auth_client() as client:
        pair = await _register_and_login(client, credentials)
        for version in (None, AUTH_VERSION - 1):
            for name, token in pair.items():
                if name == "token_type":
                    continue
                claims = decode_token(token)
                if version is None:
                    del claims["auth_version"]
                else:
                    claims["auth_version"] = version
                stale = jwt.encode(claims, settings.SECRET_KEY, algorithm=ALGORITHM)
                if name == "access_token":
                    response = await client.get("/api/v1/auth/me", headers=_headers({name: stale}))
                else:
                    response = await _refresh(client, stale)
                    _assert_cookie(response, deleted=True)
                assert response.status_code == 401
        assert (await _refresh(client, pair["refresh_token"])).status_code == 200


@pytest.mark.asyncio
async def test_request_logs_omit_cookie_headers(credentials):
    async with auth_client() as client:
        pair = await _register_and_login(client, credentials)
        with patch("app.middleware.request_logging.logger") as logger:
            response = await client.post("/api/v1/auth/refresh")
            assert response.status_code == 200
            assert logger.info.called or logger.warning.called
            logs = repr(logger.mock_calls)
            assert pair["refresh_token"] not in logs
            assert response.cookies[COOKIE] not in logs
