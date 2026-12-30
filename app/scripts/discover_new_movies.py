# app/scripts/discover_new_movies.py
"""
기존 크롤링 데이터(movies_info_super_final.csv)가 2021년 상반기까지만 있어서,
그 이후(기본값: 2021-01-01 ~ 오늘)에 나온 신작을 TMDB에서 가져와 movies에 채워 넣음.

주의: 신작은 평점 이력이 없어 NCF 모델이 바로 추천할 수는 없음 (콜드스타트).
당장은 메타데이터만 채워서 장르 기반(CBF) 추천이나 트렌딩 노출의 대상이 되게 하는 게
목적이고, 평점이 쌓인 뒤 재학습(retrain_with_service_users.py)에서 자연스럽게 반영됨.

실행: python -m app.scripts.discover_new_movies [시작일(YYYY-MM-DD)] [종료일(YYYY-MM-DD)]
  기본 시작일: 2021-01-01, 기본 종료일: 오늘
"""
import asyncio
import logging
import sys
from datetime import date, datetime

from sqlalchemy import select

from app.core.database import AsyncSessionLocal
from app.models.movie import Movie
from app.models.movie_external_id import MovieExternalId
from app.services.tmdb_client import tmdb_client

logger = logging.getLogger(__name__)

# movies.poster_path는 기존 CSV 임포트 데이터가 전부 "바로 쓸 수 있는 완전한 URL"로 저장돼
# 있어서, TMDB에서 받은 상대 경로("/abc123.jpg")도 똑같이 완전한 URL로 바꿔 저장해야 프론트엔드가
# (TMDB 전용 트렌딩 카드와 달리) 추가 처리 없이 movie.poster_path를 그대로 쓸 수 있음
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

# 한 달 단위로 끊어서 탐색 (한 번에 너무 넓은 기간을 조회하면 결과가 너무 많아져
# 페이지네이션이 과도해짐 - Codex와의 토론에서 나온 권장 방식)
import calendar


def _month_ranges(start: date, end: date):
    cur = date(start.year, start.month, 1)
    while cur <= end:
        last_day = calendar.monthrange(cur.year, cur.month)[1]
        month_end = min(date(cur.year, cur.month, last_day), end)
        yield cur, month_end
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)


async def _already_known_tmdb_ids() -> set[str]:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(MovieExternalId.external_id).where(MovieExternalId.provider == "tmdb")
        )
        return {row[0] for row in result.all()}


async def main(start_date: date, end_date: date):
    known_tmdb_ids = await _already_known_tmdb_ids()
    added_count = 0
    skipped_count = 0

    for month_start, month_end in _month_ranges(start_date, end_date):
        page = 1
        total_pages = 1

        while page <= total_pages:
            try:
                data = await tmdb_client.discover_movies(
                    start_date=month_start.isoformat(),
                    end_date=month_end.isoformat(),
                    page=page,
                )
            except Exception as e:
                logger.error(f"TMDB discover 실패: {month_start}~{month_end} page={page}, error={e}")
                break

            total_pages = min(data.get("total_pages", 1), 500)  # TMDB 자체 상한
            results = data.get("results", [])

            for item in results:
                tmdb_id = item.get("id")
                if tmdb_id is None or str(tmdb_id) in known_tmdb_ids:
                    skipped_count += 1
                    continue

                async with AsyncSessionLocal() as session:
                    try:
                        movie = Movie(
                            title=item.get("title") or item.get("original_title") or "제목 없음",
                            original_title=item.get("original_title"),
                            overview=item.get("overview") or None,
                            release_date=item.get("release_date") or None,
                            poster_path=(
                                f"{TMDB_IMAGE_BASE_URL}{item['poster_path']}"
                                if item.get("poster_path") else None
                            ),
                            popularity=item.get("popularity") or 0.0,
                        )
                        session.add(movie)
                        await session.flush()

                        session.add(
                            MovieExternalId(
                                movie_id=movie.id,
                                provider="tmdb",
                                external_id=str(tmdb_id),
                                match_method="discover_new_release",
                                match_confidence=100.0,  # TMDB에서 직접 가져온 신작이라 매칭 불확실성 없음
                            )
                        )
                        await session.commit()
                        known_tmdb_ids.add(str(tmdb_id))
                        added_count += 1
                    except Exception as e:
                        await session.rollback()
                        logger.warning(f"신작 저장 실패: tmdb_id={tmdb_id}, error={e}")
                        skipped_count += 1

            print(
                f"  {month_start} ~ {month_end} | page {page}/{total_pages} "
                f"| 누적 추가: {added_count:,}, 스킵: {skipped_count:,}"
            )
            page += 1
            # 월 단위 탐색 + 페이지마다 쉬어감 (연구용 - 서버 부담 최소화)
            await asyncio.sleep(0.5)

    print(f"\n신작 수집 완료! 추가: {added_count:,}건, 스킵(이미 있음/실패): {skipped_count:,}건")


if __name__ == "__main__":
    default_start = date(2021, 1, 1)
    default_end = date.today()

    start_arg = datetime.strptime(sys.argv[1], "%Y-%m-%d").date() if len(sys.argv) > 1 else default_start
    end_arg = datetime.strptime(sys.argv[2], "%Y-%m-%d").date() if len(sys.argv) > 2 else default_end

    asyncio.run(main(start_arg, end_arg))
