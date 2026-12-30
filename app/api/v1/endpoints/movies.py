import json
import logging

from fastapi import APIRouter, Depends, HTTPException,Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, or_, func
from typing import List, Optional
from app.core.database import get_db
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

@router.get("",response_model=List[MovieResponse])
async def get_movies(
    skip: int = Query(0, ge=0),
    limit: int = Query(20,ge=1,le=100),
    db: AsyncSession = Depends(get_db)
):
    
    """영화 목록 조회"""
    result = await db.execute(
        select(Movie)
        .offset(skip)
        .limit(limit)
    )
    return result.scalars().all()

@router.get("/search",response_model=List[MovieResponse])
async def search_movies(
    q: str = Query(...,min_length=1),
    limit: int = Query(20,ge=1,le=100),
    db: AsyncSession = Depends(get_db)
):
    """영화 검색"""
    result = await db.execute(
        select(Movie)
        .where(
            or_(
                Movie.title.like(f"%{q}%"),
                Movie.original_title.like(f"%{q}%")
            )
        )
        .limit(limit)
    )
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