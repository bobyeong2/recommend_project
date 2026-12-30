import json
import logging
from datetime import date
from heapq import nsmallest

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, or_, func, case
from typing import List, Literal, Optional
from app.core.database import get_db
from app.genres import jaccard_similarity, parse_genres
from app.core.redis_client import redis_client
from app.models.movie import Movie
from app.schemas.movie import MovieResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# 콜드스타트 온보딩에서 한 장르당 하나씩 뽑을 대표 장르들 (취향 폭을 넓게 보여주기 위해
# 서로 겹치지 않는 주요 장르 위주로 고름). 전체 장르 목록은 /movies/genres 참고
ONBOARDING_GENRES = [
    "액션", "드라마", "코미디", "로맨틱", "SF", "스릴러",
    "애니메이션", "판타지", "범죄", "공포", "다큐멘터리", "모험",
]

ONBOARDING_CACHE_KEY = "movie:onboarding_ids"
ONBOARDING_CACHE_TTL = 6 * 60 * 60  # 인기도 기반 선정이라 자주 바뀌지 않음

GENRES_CACHE_KEY = "movie:genres"
GENRES_CACHE_TTL = 24 * 60 * 60  # 장르 종류는 거의 바뀌지 않으므로 하루 캐싱

SortBy = Literal["popularity", "release_date", "rating", "title"]

_SORT_COLUMNS = {
    "popularity": Movie.popularity,
    "release_date": Movie.release_date,
    "rating": Movie.mean_rating,
    "title": Movie.title,
}


def _apply_filters(
    stmt,
    genre: Optional[str],
    year_from: Optional[int],
    year_to: Optional[int],
):
    if genre:
        # genres는 "액션|드라마" 형태의 파이프 구분 문자열. 앞뒤에 구분자를 붙여
        # 비교해서 "액션"이 "SF액션" 같은 다른 장르의 부분 문자열로 잘못 매칭되지
        # 않게 함 (단순 LIKE %genre% 는 부분일치 오탐이 가능했음)
        padded_genres = func.concat("|", Movie.genres, "|")
        stmt = stmt.where(padded_genres.contains(f"|{genre}|", autoescape=True))
    if year_from is not None:
        # func.year(release_date)로 비교하면 release_date의 인덱스를 못 쓰게 되므로
        # (현재는 인덱스가 없어 당장 영향은 없지만) 나중에 인덱스를 추가해도 그대로
        # 활용되도록 날짜 범위 비교로 작성함. NULL인 release_date는 비교 결과가
        # unknown(= false)이 되어 자연스럽게 제외됨
        stmt = stmt.where(Movie.release_date >= date(year_from, 1, 1))
    if year_to is not None:
        stmt = stmt.where(Movie.release_date <= date(year_to, 12, 31))
    return stmt


def _sort_column(sort_by: SortBy, order: Literal["asc", "desc"]):
    column = _SORT_COLUMNS[sort_by]
    return column.desc() if order == "desc" else column.asc()


@router.get("",response_model=List[MovieResponse])
async def get_movies(
    skip: int = Query(0, ge=0),
    limit: int = Query(20,ge=1,le=100),
    genre: Optional[str] = Query(None, description="장르 부분 일치 필터 (예: 액션)"),
    year_from: Optional[int] = Query(None, ge=1, le=9999, description="개봉연도 하한"),
    year_to: Optional[int] = Query(None, ge=1, le=9999, description="개봉연도 상한"),
    sort_by: SortBy = Query("popularity", description="정렬 기준"),
    order: Literal["asc", "desc"] = Query("desc", description="정렬 방향"),
    db: AsyncSession = Depends(get_db)
):

    """영화 목록 조회 (장르/연도 필터 + 정렬 지원)"""
    stmt = _apply_filters(select(Movie), genre, year_from, year_to)
    # 정렬 기준 값이 같은 행끼리는 DB가 순서를 보장하지 않으므로, id를 2차 정렬
    # 기준으로 추가해서 skip/limit 페이지네이션 중 항목이 중복/누락되지 않게 함
    stmt = stmt.order_by(_sort_column(sort_by, order), Movie.id.asc())
    result = await db.execute(stmt.offset(skip).limit(limit))
    return result.scalars().all()

@router.get("/search",response_model=List[MovieResponse])
async def search_movies(
    q: str = Query(...,min_length=1),
    skip: int = Query(0, ge=0),
    limit: int = Query(20,ge=1,le=100),
    genre: Optional[str] = Query(None, description="장르 부분 일치 필터 (예: 액션)"),
    year_from: Optional[int] = Query(None, ge=1, le=9999, description="개봉연도 하한"),
    year_to: Optional[int] = Query(None, ge=1, le=9999, description="개봉연도 상한"),
    sort_by: SortBy = Query("popularity", description="정렬 기준"),
    order: Literal["asc", "desc"] = Query("desc", description="정렬 방향"),
    db: AsyncSession = Depends(get_db)
):
    """
    영화 검색 (부분 일치 + 정렬 지원)

    제목 어디에든 포함되면 매칭함(접두사만으로 제한하면, 한국어 제목은 보통
    띄어쓰기로 구성된 단어 일부만 기억하는 경우가 많아 원하는 영화를 못 찾게 됨).
    다만 그 안에서도 검색어로 "시작하는" 제목을 먼저 보여주도록 정렬함.
    autoescape=True로 q에 포함된 %, _ 같은 LIKE 와일드카드 문자를 리터럴로 처리함.
    """
    stmt = select(Movie).where(
        or_(
            Movie.title.contains(q, autoescape=True),
            Movie.original_title.contains(q, autoescape=True)
        )
    )
    stmt = _apply_filters(stmt, genre, year_from, year_to)

    starts_with_query = case(
        (Movie.title.startswith(q, autoescape=True), 0),
        else_=1,
    )
    stmt = stmt.order_by(starts_with_query, _sort_column(sort_by, order), Movie.id.asc())

    result = await db.execute(stmt.offset(skip).limit(limit))
    return result.scalars().all()

async def _select_onboarding_movies(db: AsyncSession) -> List[Movie]:
    seen_ids: set[int] = set()
    picks: List[Movie] = []

    # genres는 "액션|드라마" 파이프 구분 문자열이라, 다른 장르의 부분 문자열로
    # 잘못 매칭되지 않도록 앞뒤에 구분자를 붙여서 비교함 (movies.py의 다른 필터와 동일)
    padded_genres = func.concat("|", Movie.genres, "|")

    for genre in ONBOARDING_GENRES:
        stmt = select(Movie).where(padded_genres.like(f"%|{genre}|%"))
        if seen_ids:
            # 이미 다른 장르에서 뽑힌 영화는 제외하고 "그 다음으로 인기 있는" 영화를
            # 찾음 (앞 5개만 보고 파이썬에서 거르면, 5개가 전부 이미 뽑힌 경우 해당
            # 장르를 통째로 건너뛰게 되는 문제가 있었음)
            stmt = stmt.where(Movie.id.notin_(seen_ids))
        stmt = stmt.order_by(Movie.popularity.desc(), Movie.id.asc()).limit(1)

        movie = (await db.execute(stmt)).scalar_one_or_none()
        if movie:
            seen_ids.add(movie.id)
            picks.append(movie)

    return picks


@router.get("/onboarding", response_model=List[MovieResponse])
async def get_onboarding_movies(db: AsyncSession = Depends(get_db)):
    """
    신규 가입자 콜드스타트 온보딩용 추천 평가 대상.

    장르별로 가장 인기 있는 영화를 하나씩 뽑아 최대 len(ONBOARDING_GENRES)개를
    반환함 - 누구나 알 법한 영화 위주로, 장르가 겹치지 않게 보여줘서 몇 편만
    평가해도 다양한 취향 신호가 모이게 함. 모든 사용자에게 결과가 동일하고
    인기도는 자주 바뀌지 않으므로 Redis에 id 목록만 캐싱함(영화 정보 자체가 아니라
    id만 캐싱해서, poster_path 등이 갱신돼도 캐시된 값이 오래된 정보를 들고 있지 않음)
    """
    movie_ids: Optional[List[int]] = None

    if redis_client.redis:
        try:
            cached = await redis_client.redis.get(ONBOARDING_CACHE_KEY)
            if cached:
                movie_ids = json.loads(cached)
        except Exception as e:
            logger.warning(f"온보딩 캐시 조회 오류 (fail-open, DB로 폴백): {e}")

    if movie_ids is None:
        picks = await _select_onboarding_movies(db)
        if redis_client.redis:
            try:
                await redis_client.redis.setex(
                    ONBOARDING_CACHE_KEY, ONBOARDING_CACHE_TTL, json.dumps([m.id for m in picks])
                )
            except Exception as e:
                logger.warning(f"온보딩 캐시 저장 오류 (무시): {e}")
        return picks

    result = await db.execute(select(Movie).where(Movie.id.in_(movie_ids)))
    movies_by_id = {m.id: m for m in result.scalars().all()}
    # 캐시에 저장된 순서(장르 순서)를 유지함
    return [movies_by_id[i] for i in movie_ids if i in movies_by_id]


@router.get("/genres", response_model=List[str])
async def get_genres(db: AsyncSession = Depends(get_db)):
    """필터 드롭다운에 쓸 전체 장르 목록 (DB에 실제로 존재하는 값만)"""
    if redis_client.redis:
        try:
            cached = await redis_client.redis.get(GENRES_CACHE_KEY)
            if cached:
                return json.loads(cached)
        except Exception as e:
            logger.warning(f"장르 캐시 조회 오류 (fail-open, DB로 폴백): {e}")

    result = await db.execute(select(Movie.genres).where(Movie.genres.isnot(None)).distinct())
    genres = set()
    for (raw,) in result.all():
        for part in raw.split("|"):
            if part.strip():
                genres.add(part.strip())
    sorted_genres = sorted(genres)

    if redis_client.redis:
        try:
            await redis_client.redis.setex(GENRES_CACHE_KEY, GENRES_CACHE_TTL, json.dumps(sorted_genres, ensure_ascii=False))
        except Exception as e:
            logger.warning(f"장르 캐시 저장 오류 (무시): {e}")

    return sorted_genres

@router.get("/{movie_id}",response_model=MovieResponse)
async def get_movie(
    movie_id: int,
    db: AsyncSession = Depends(get_db)
):
    
    """
        영화 상세 조회
    """
    
    result = await db.execute(
        select(Movie).where(Movie.id == movie_id)
    )
    
    movie = result.scalars().first()
    
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")
    
    return movie


@router.get("/{movie_id}/similar", response_model=List[MovieResponse])
async def get_similar_movies(
    movie_id: int,
    limit: int = Query(10, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    target = await get_movie(movie_id, db)
    genres = parse_genres(target.genres)
    # Without shared genres there is no similarity signal. Return fewer results
    # instead of filling the list with unrelated popular titles.
    if not genres:
        return []

    # Stream only ranking fields so a popularity cutoff cannot hide exact matches.
    rows = await db.stream(
        select(Movie.id, Movie.genres, Movie.popularity)
        .where(Movie.movie_code.isnot(None), Movie.id != movie_id, Movie.genres.isnot(None))
        .execution_options(yield_per=1000)
    )
    best = []
    async for batch in rows.partitions():
        for row in batch:
            score = jaccard_similarity(genres, parse_genres(row.genres))
            if score:
                best.append((-score, -(row.popularity or 0), row.id))
        best = nsmallest(limit, best)

    if not best:
        return []
    ids = [movie_id for _, _, movie_id in best]
    movies = await db.scalars(select(Movie).where(Movie.id.in_(ids)))
    by_id = {movie.id: movie for movie in movies}
    return [by_id[mid] for mid in ids]
