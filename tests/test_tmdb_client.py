import asyncio
import logging
from functools import partial
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.v1.endpoints import trending

pytestmark = pytest.mark.asyncio
API_KEY = "sentinel-tmdb-key"


@pytest.fixture
def tmdb(monkeypatch):
    client = trending.tmdb_client
    monkeypatch.setattr(client, "api_key", API_KEY)
    handler = Mock()
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return client, handler, sleep


async def test_trending_500_hides_api_key(tmdb, monkeypatch, caplog):
    _, handler, _ = tmdb
    handler.return_value = httpx.Response(500)
    monkeypatch.setattr(trending.redis_client, "redis", None)
    caplog.set_level(logging.INFO, logger="app")
    app = FastAPI()
    app.include_router(trending.router, prefix="/trending")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        response = await api.get("/trending")

    assert handler.call_args.args[0].url.params["api_key"] == API_KEY
    assert response.status_code == 502
    assert response.json() == {"detail": "TMDB 트렌딩 조회에 실패했습니다"}
    logs = "\n".join(
        logging.Formatter().format(record)
        for record in caplog.records if record.name.startswith("app.")
    )
    assert API_KEY not in logs
    assert "HTTPStatusError" in logs and "500" in logs


def rate_limited(delay):
    return httpx.Response(429, headers={"Retry-After": delay})


@pytest.mark.parametrize("header, expected", [("0.5", 0.5), ("bad", 2.0), ("-1", 2.0), ("NaN", 2.0)])
async def test_retry_after_then_success(tmdb, header, expected):
    client, handler, sleep = tmdb
    handler.side_effect = [rate_limited(header), httpx.Response(200, json={"ok": True})]
    assert await client._get("/test") == {"ok": True}
    assert handler.call_count == 2
    sleep.assert_awaited_once_with(expected)


@pytest.mark.parametrize("header, calls", [("1", 4), ("86400", 1)])
async def test_retry_limits_preserve_429(tmdb, header, calls):
    client, handler, sleep = tmdb
    handler.side_effect = lambda request: rate_limited(header)
    with pytest.raises(httpx.HTTPStatusError) as error:
        await client._get("/test")
    assert error.value.response.status_code == 429
    assert handler.call_count == calls
    assert sleep.call_count == sleep.await_count == calls - 1
