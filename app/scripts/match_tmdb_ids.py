# app/scripts/match_tmdb_ids.py
"""
기존 movies 테이블의 영화를 TMDB 영화와 매칭해 movie_external_ids에 기록함.

movie_code에 TMDB ID를 직접 섞지 않는 이유는 app/models/movie_external_id.py 참고.

매칭 방식: 원제/연도/러닝타임/한국어 제목을 비교한 신뢰도 점수(100점 만점) 기반.
  - 원제(original_title) 완전 일치: 40점
  - 개봉연도 일치: 30점
  - 러닝타임 ±3분 이내: 15점
  - 한국어 제목(title) 완전 일치: 15점
자동 매칭 임계값은 70점. 70점 미만은 매칭하지 않고 건너뜀 (매칭률보다 정확도 우선).

TMDB 검색 결과 중 가장 점수가 높은 후보만 사용하고, 그 점수가 임계값 미만이면 포기함.
"""
import asyncio
import logging

from sqlalchemy import select

from app.core.database import AsyncSessionLocal
from app.models.movie import Movie
from app.models.movie_external_id import MovieExternalId
from app.services.tmdb_client import tmdb_client

logger = logging.getLogger(__name__)

AUTO_MATCH_THRESHOLD = 70.0


def _score_candidate(movie: Movie, candidate: dict) -> float:
    score = 0.0

    original_title = (movie.original_title or "").strip().lower()
    candidate_original_title = (candidate.get("original_title") or "").strip().lower()
    if original_title and original_title == candidate_original_title:
        score += 40.0

    if movie.release_date and candidate.get("release_date"):
        movie_year = movie.release_date.year
        try:
            candidate_year = int(candidate["release_date"][:4])
        except (ValueError, TypeError):
            candidate_year = None
        if candidate_year is not None and movie_year == candidate_year:
            score += 30.0

    # runtime은 /search/movie 응답에 없고 상세 조회(get_movie_details)가 필요해서
    # 여기서는 생략함 - 90점 미만 후보만 상세 조회해서 재확인하는 쪽이 API 호출을 아낌
    # (아래 match_movie에서 처리)

    title = (movie.title or "").strip().lower()
    candidate_title = (candidate.get("title") or "").strip().lower()
    if title and title == candidate_title:
        score += 15.0

    return score


async def match_movie(movie: Movie) -> tuple[int, float] | None:
    """영화 1건에 대해 TMDB 후보를 검색하고, 임계값을 넘으면 (tmdb_id, score)를 반환함"""
    query = movie.original_title or movie.title
    if not query:
        return None

    year = movie.release_date.year if movie.release_date else None

    try:
        results = await tmdb_client.search_movie(query, year=year)
    except Exception as e:
        logger.warning(f"TMDB 검색 실패: movie_id={movie.id}, title={query}, error={e}")
        return None

    if not results:
        return None

    scored = [(_score_candidate(movie, c), c) for c in results]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_candidate = scored[0]

    # 1,2위 점수 차이가 거의 없으면 모호한 매칭이므로 건너뜀
    if len(scored) > 1 and (best_score - scored[1][0]) < 10.0 and best_score < 90.0:
        logger.info(f"매칭 모호함 (상위 후보 점수 근접) - 건너뜀: movie_id={movie.id}, title={query}")
        return None

    # 러닝타임 비교는 상세 조회가 필요하니, 자동매칭 경계선(70~89점)에서만 추가로 확인해
    # API 호출을 아낌
    if AUTO_MATCH_THRESHOLD <= best_score < 90.0 and movie.runtime:
        try:
            details = await tmdb_client.get_movie_details(best_candidate["id"])
            tmdb_runtime = details.get("runtime")
            if tmdb_runtime and abs(tmdb_runtime - movie.runtime) <= 3:
                best_score += 15.0
        except Exception as e:
            logger.warning(f"TMDB 상세 조회 실패 (러닝타임 재확인 생략): tmdb_id={best_candidate['id']}, error={e}")

    if best_score < AUTO_MATCH_THRESHOLD:
        return None

    return best_candidate["id"], min(best_score, 100.0)


async def main(limit: int | None = None):
    matched_count = 0
    skipped_count = 0

    async with AsyncSessionLocal() as session:
        existing_tmdb_ids = await session.execute(
            select(MovieExternalId.movie_id).where(MovieExternalId.provider == "tmdb")
        )
        already_matched = {row[0] for row in existing_tmdb_ids}

        query = select(Movie)
        if limit:
            query = query.limit(limit)
        result = await session.execute(query)
        movies = result.scalars().all()

    print(f"매칭 대상: {len(movies):,}건 (이미 매칭됨: {len(already_matched):,}건 제외)")

    for i, movie in enumerate(movies, start=1):
        if movie.id in already_matched:
            continue

        match = await match_movie(movie)
        if match is None:
            skipped_count += 1
        else:
            tmdb_id, score = match
            async with AsyncSessionLocal() as session:
                try:
                    session.add(
                        MovieExternalId(
                            movie_id=movie.id,
                            provider="tmdb",
                            external_id=str(tmdb_id),
                            match_method="title_year_runtime",
                            match_confidence=score,
                        )
                    )
                    await session.commit()
                    matched_count += 1
                except Exception as e:
                    await session.rollback()
                    logger.warning(f"movie_external_ids 저장 실패 (중복 등): movie_id={movie.id}, error={e}")
                    skipped_count += 1

        # 연구용 매칭 작업 - TMDB 서버에 부담 안 가게 호출 사이마다 쉬어감
        await asyncio.sleep(0.3)

        if i % 50 == 0:
            print(f"  진행: {i:,}/{len(movies):,} (매칭: {matched_count:,}, 스킵: {skipped_count:,})")

    print(f"\n매칭 완료! 매칭: {matched_count:,}건, 스킵: {skipped_count:,}건")


if __name__ == "__main__":
    import sys

    limit_arg = int(sys.argv[1]) if len(sys.argv) > 1 else None
    asyncio.run(main(limit=limit_arg))
