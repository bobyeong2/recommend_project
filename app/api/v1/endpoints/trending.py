import json
import logging

import httpx
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.core.database import AsyncSessionLocal
from app.core.redis_client import redis_client
from app.models.movie_external_id import MovieExternalId
from app.schemas.trending import TrendingItem, TrendingResponse
from app.services.tmdb_client import tmdb_client

logger = logging.getLogger(__name__)

router = APIRouter()

# day: 짧은 주기로 갱신해도 TMDB 호출량이 크지 않음 / week: 더 길게 캐싱
CACHE_TTL_SECONDS = {
    "day": 2 * 60 * 60,
    "week": 8 * 60 * 60,
}


@router.get("", response_model=TrendingResponse)
async def get_trending(
    time_window: str = Query("day", pattern="^(day|week)$", description="day 또는 week"),
):
    """
    TMDB 공식 Trending API 기반 "지금 뜨는 콘텐츠".

    주의: 이건 "글로벌 인기"지 "한국에서 인기"가 아님 - TMDB Trending API는
    지역별 집계를 제공하지 않음.
    """
    cache_key = f"tmdb_trending:{time_window}"

    if redis_client.redis is not None:
        try:
            cached = await redis_client.redis.get(cache_key)
            if cached:
                return TrendingResponse(**json.loads(cached))
        except Exception as e:
            logger.warning(f"트렌딩 캐시 조회 실패 (캐시 없이 진행): {e}")

    try:
        raw_items = await tmdb_client.get_trending(time_window)
    except RuntimeError as e:
        # TMDB_API_KEY 미설정
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
        logger.error("TMDB trending 조회 실패 (%s, status=%s)", type(e).__name__, status)
        raise HTTPException(status_code=502, detail="TMDB 트렌딩 조회에 실패했습니다")

    tmdb_ids = [item["id"] for item in raw_items if item.get("id") is not None]
    movie_id_map: dict[int, int] = {}
    if tmdb_ids:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(MovieExternalId.external_id, MovieExternalId.movie_id)
                .where(
                    MovieExternalId.provider == "tmdb",
                    MovieExternalId.external_id.in_([str(tid) for tid in tmdb_ids]),
                )
            )
            movie_id_map = {int(ext_id): movie_id for ext_id, movie_id in result.all()}

    items = [
        TrendingItem(
            tmdb_id=raw["id"],
            title=raw.get("title", ""),
            original_title=raw.get("original_title"),
            overview=raw.get("overview"),
            poster_path=raw.get("poster_path"),
            release_date=raw.get("release_date") or None,
            vote_average=raw.get("vote_average"),
            popularity=raw.get("popularity"),
            movie_id=movie_id_map.get(raw["id"]),
        )
        for raw in raw_items
        if raw.get("id") is not None
    ]

    response = TrendingResponse(time_window=time_window, items=items)

    if redis_client.redis is not None:
        try:
            await redis_client.redis.setex(
                cache_key, CACHE_TTL_SECONDS[time_window], response.model_dump_json()
            )
        except Exception as e:
            logger.warning(f"트렌딩 캐시 저장 실패 (응답은 정상 반환): {e}")

    return response
