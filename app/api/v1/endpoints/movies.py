from fastapi import APIRouter, Depends, HTTPException,Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, or_, func
from typing import List, Optional
from app.core.database import get_db
from app.models.movie import Movie
from app.schemas.movie import MovieResponse

router = APIRouter()

# 콜드스타트 온보딩에서 한 장르당 하나씩 뽑을 대표 장르들 (취향 폭을 넓게 보여주기 위해
# 서로 겹치지 않는 주요 장르 위주로 고름). 전체 장르 목록은 /movies/genres 참고
ONBOARDING_GENRES = [
    "액션", "드라마", "코미디", "로맨틱", "SF", "스릴러",
    "애니메이션", "판타지", "범죄", "공포", "다큐멘터리", "모험",
]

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

@router.get("/onboarding", response_model=List[MovieResponse])
async def get_onboarding_movies(db: AsyncSession = Depends(get_db)):
    """
    신규 가입자 콜드스타트 온보딩용 추천 평가 대상.

    장르별로 가장 인기 있는 영화를 하나씩 뽑아 최대 len(ONBOARDING_GENRES)개를
    반환함 - 누구나 알 법한 영화 위주로, 장르가 겹치지 않게 보여줘서 몇 편만
    평가해도 다양한 취향 신호가 모이게 함.
    """
    seen_ids: set[int] = set()
    picks: list[Movie] = []

    # genres는 "액션|드라마" 파이프 구분 문자열이라, 다른 장르의 부분 문자열로
    # 잘못 매칭되지 않도록 앞뒤에 구분자를 붙여서 비교함 (movies.py의 다른 필터와 동일)
    padded_genres = func.concat("|", Movie.genres, "|")

    for genre in ONBOARDING_GENRES:
        result = await db.execute(
            select(Movie)
            .where(padded_genres.like(f"%|{genre}|%"))
            .order_by(Movie.popularity.desc(), Movie.id.asc())
            .limit(5)
        )
        for movie in result.scalars().all():
            if movie.id not in seen_ids:
                seen_ids.add(movie.id)
                picks.append(movie)
                break

    return picks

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