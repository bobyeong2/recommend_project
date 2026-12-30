from unittest.mock import AsyncMock, call

import pytest
from httpx import ASGITransport, AsyncClient
from redis import asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import settings
from app.core.redis_client import RedisClient, redis_client
from app.main import app


@pytest.mark.asyncio
async def test_startup_retries_until_redis_recovers(monkeypatch):
    client = RedisClient()
    ping = AsyncMock(side_effect=[RedisError("down"), RedisError("down"), True])
    sleep = AsyncMock()
    monkeypatch.setattr(aioredis.Redis, "ping", ping)
    monkeypatch.setattr("asyncio.sleep", sleep)
    try:
        assert await client.connect(settings.REDIS_URL)
        assert sleep.await_args_list == [call(0.25), call(0.5)]
        assert ping.await_count == 3
    finally:
        await client.disconnect()


@pytest.mark.asyncio
async def test_recovery_after_startup_retries_exhausted(monkeypatch):
    client = RedisClient()
    ping = AsyncMock(side_effect=[RedisError("down")] * 5 + [True])
    monkeypatch.setattr(aioredis.Redis, "ping", ping)
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    try:
        assert not await client.connect(settings.REDIS_URL)
        assert await client.is_connected()
    finally:
        await client.disconnect()


@pytest.mark.asyncio
async def test_cache_recovers_after_runtime_outage(monkeypatch):
    get = AsyncMock(side_effect=[RedisError("down"), "7"])
    monkeypatch.setattr(redis_client.redis, "get", get)
    assert await redis_client.get_recommendation_version(42) == 0
    assert await redis_client.get_recommendation_version(42) == 7


@pytest.mark.asyncio
async def test_ready_requires_live_redis(monkeypatch):
    ping = AsyncMock(side_effect=[True, RedisError("down"), True])
    monkeypatch.setattr(redis_client.redis, "ping", ping)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/ready")).status_code == 200
        response = await client.get("/ready")
        assert response.status_code == 503
        assert response.json()["checks"]["redis"] == "error"
        assert (await client.get("/ready")).status_code == 200
        monkeypatch.setattr(redis_client, "redis", None)
        assert (await client.get("/ready")).status_code == 503
