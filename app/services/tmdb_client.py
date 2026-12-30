# app/services/tmdb_client.py

import asyncio
import logging
import math

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class TMDBClient:
    BASE_URL = "https://api.themoviedb.org/3"
    MAX_RETRIES = 3
    MAX_RETRY_DELAY_SECONDS = 10.0

    def __init__(self):
        self.api_key = settings.TMDB_API_KEY.strip()

    async def _get(self, path: str, **params) -> dict:
        if not self.api_key:
            logger.error("TMDB_API_KEY가 설정되지 않았습니다")
            raise RuntimeError("TMDB_API_KEY가 설정되지 않았습니다")

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                for attempt in range(self.MAX_RETRIES + 1):
                    logger.info("TMDB GET %s", path)
                    response = await client.get(
                        self.BASE_URL + path, params={"api_key": self.api_key, **params}
                    )
                    if response.status_code != 429 or attempt == self.MAX_RETRIES:
                        response.raise_for_status()
                        return response.json()

                    try:
                        delay = float(response.headers.get("Retry-After", "2"))
                    except ValueError:
                        delay = 2.0
                    if not math.isfinite(delay) or delay < 0:
                        delay = 2.0
                    if delay > self.MAX_RETRY_DELAY_SECONDS:
                        response.raise_for_status()
                    logger.warning("TMDB 429 %s, %s초 후 재시도 (%d/3)", path, delay, attempt + 1)
                    await asyncio.sleep(delay)
        except httpx.HTTPStatusError as exc:
            logger.error(
                "TMDB GET %s 실패 (%s, HTTP %d)", path, type(exc).__name__, exc.response.status_code
            )
            raise
        except (httpx.RequestError, ValueError) as exc:
            logger.error("TMDB GET %s 실패 (%s)", path, type(exc).__name__)
            raise

    async def get_trending(self, time_window: str = "day") -> list[dict]:
        if time_window not in ("day", "week"):
            logger.error("잘못된 TMDB 트렌딩 기간: %s", time_window)
            raise ValueError("time_window는 day 또는 week만 허용됩니다")
        data = await self._get(f"/trending/movie/{time_window}", language="ko-KR")
        return data["results"]

    async def discover_movies(
        self,
        start_date: str,
        end_date: str,
        page: int = 1,
        region: str | None = None,
        min_vote_count: int = 10,
    ) -> dict:
        # min_vote_count 없이 호출하면 아무도 평가 안 한 무명작까지 전부 쏟아져 나와서
        # (실측: 1주일 범위에서만 1,033건, 그중 99%가 줄거리도 없는 수준) DB가 사실상
        # 쓸모없는 항목으로 뒤덮임. 추천 서비스에 의미 있는 "신작"만 들어오게 최소
        # 투표수 기준을 둠.
        params = {
            "primary_release_date.gte": start_date,
            "primary_release_date.lte": end_date,
            "language": "ko-KR",
            "sort_by": "popularity.desc",
            "vote_count.gte": min_vote_count,
            "page": page,
        }
        if region is not None:
            params["region"] = region
        return await self._get("/discover/movie", **params)

    async def get_movie_details(self, tmdb_id: int) -> dict:
        return await self._get(f"/movie/{tmdb_id}", language="ko-KR")

    async def get_movie_reviews(self, tmdb_id: int, page: int = 1) -> dict:
        return await self._get(f"/movie/{tmdb_id}/reviews", language="ko-KR", page=page)

    async def find_by_imdb_id(self, imdb_id: str) -> dict:
        return await self._get(f"/find/{imdb_id}", external_source="imdb_id")

    async def search_movie(self, query: str, year: int | None = None) -> list[dict]:
        params = {"query": query, "language": "ko-KR"}
        if year is not None:
            params["primary_release_year"] = year
        data = await self._get("/search/movie", **params)
        return data["results"]


tmdb_client = TMDBClient()
