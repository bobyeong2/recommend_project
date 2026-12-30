# app/scripts/collect_tmdb_reviews.py
"""TMDB 리뷰 첫 페이지 수집: python -m app.scripts.collect_tmdb_reviews"""

import asyncio
import logging
import math
import os

from sqlalchemy import select
from sqlalchemy.dialects.mysql import insert

from app.core.database import AsyncSessionLocal, engine
from app.models.movie import Movie
from app.models.movie_external_id import MovieExternalId
from app.models.movie_review import MovieReview
from app.services.tmdb_client import tmdb_client

logger = logging.getLogger(__name__)
SLEEP_SECONDS = float(os.getenv("TMDB_COLLECT_SLEEP_SECONDS", "1.0"))


async def collect_reviews(movie_id: int, tmdb_id: int):
    data = await tmdb_client.get_movie_reviews(tmdb_id)
    reviews = [
        {
            "movie_id": movie_id,
            "source": "tmdb",
            "external_review_id": review["id"],
            "author": review.get("author"),
            "content": review.get("content"),
            "rating": (review.get("author_details") or {}).get("rating"),
            "language": "ko-KR",
        }
        for review in data["results"]
    ]
    if not reviews:
        return

    # 중복 리뷰는 기존 행의 값을 그대로 유지한다.
    stmt = insert(MovieReview).values(reviews)
    async with AsyncSessionLocal() as session:
        await session.execute(stmt.on_duplicate_key_update(id=MovieReview.id))
        await session.commit()


async def main():
    if not math.isfinite(SLEEP_SECONDS) or SLEEP_SECONDS <= 0:
        raise ValueError("TMDB_COLLECT_SLEEP_SECONDS는 양수여야 합니다")
    if not tmdb_client.api_key:
        raise RuntimeError("TMDB_API_KEY가 설정되지 않았습니다")

    try:
        async with AsyncSessionLocal() as session:
            stmt = (
                select(Movie.id, MovieExternalId.external_id)
                .join(MovieExternalId, Movie.id == MovieExternalId.movie_id)
                .where(MovieExternalId.provider == "tmdb")
                .order_by(Movie.id)
            )
            movies = (await session.execute(stmt)).all()

        total = len(movies)
        failed = 0
        print(f"TMDB 매칭 영화: {total:,}건")
        for index, (movie_id, external_id) in enumerate(movies, 1):
            try:
                await collect_reviews(movie_id, int(external_id))
            except Exception as exc:
                failed += 1
                logger.error(
                    "리뷰 수집 실패 (movie_id=%s, tmdb_id=%s): %s",
                    movie_id, external_id, type(exc).__name__,
                )
            finally:
                await asyncio.sleep(SLEEP_SECONDS)

            if index % 50 == 0:
                print(f"  진행: {index:,}/{total:,}건 (실패: {failed:,}건)")
        print(f"TMDB 리뷰 수집 완료! 영화 {total:,}건 중 실패 {failed:,}건")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
