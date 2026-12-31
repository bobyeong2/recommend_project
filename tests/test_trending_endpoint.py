from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from fastapi import HTTPException

from app.api.v1.endpoints import trending

pytestmark = pytest.mark.asyncio


@pytest.fixture
def services(monkeypatch):
    redis = AsyncMock()
    redis.get.return_value = None
    fetch = AsyncMock()
    sessions = MagicMock()
    monkeypatch.setattr(trending, "redis_client", Mock(redis=redis))
    monkeypatch.setattr(trending, "tmdb_client", Mock(get_trending=fetch))
    monkeypatch.setattr(trending, "AsyncSessionLocal", sessions)
    return redis, fetch, sessions


@pytest.mark.parametrize("window,ttl", [("day", 7200), ("week", 28800)])
async def test_trending_miss_then_hit(services, window, ttl):
    redis, fetch, sessions = services
    fetch.return_value = [{"id": 42, "title": "Local"}, {"id": None}, {"id": 7, "release_date": ""}]
    result = Mock()
    result.all.return_value = [("42", 123)]
    sessions.return_value.__aenter__.return_value.execute = AsyncMock(return_value=result)

    fresh = await trending.get_trending(window)
    assert fresh.time_window == window
    assert [(i.tmdb_id, i.movie_id) for i in fresh.items] == [(42, 123), (7, None)]
    assert fresh.items[1].release_date is None
    key = f"tmdb_trending:{window}"
    redis.get.assert_awaited_once_with(key)
    redis.setex.assert_awaited_once_with(key, ttl, fresh.model_dump_json())

    redis.get.return_value = redis.setex.await_args.args[2]
    assert await trending.get_trending(window) == fresh
    fetch.assert_awaited_once_with(window)
    sessions.assert_called_once_with()
    redis.setex.assert_awaited_once()


async def test_trending_cache_errors(services):
    redis, fetch, sessions = services
    redis.get.return_value = "broken JSON"
    redis.setex.side_effect = ConnectionError()
    fetch.return_value = []
    response = await trending.get_trending("day")
    assert response.items == []
    fetch.assert_awaited_once_with("day")
    sessions.assert_not_called()
    redis.setex.assert_awaited_once()


@pytest.mark.parametrize("error,status", [
    (httpx.ReadTimeout("private upstream details"), 502),
    (RuntimeError("TMDB key missing"), 503),
])
async def test_trending_upstream_failure(services, error, status):
    redis, fetch, sessions = services
    fetch.side_effect = error
    with pytest.raises(HTTPException) as caught:
        await trending.get_trending("week")
    assert caught.value.status_code == status
    if status == 502:
        assert str(error) not in caught.value.detail
    else:
        assert caught.value.detail == str(error)
    sessions.assert_not_called()
    redis.setex.assert_not_awaited()
