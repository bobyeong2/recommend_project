from heapq import nsmallest
from fastapi import APIRouter, Depends, HTTPException,Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, or_
from typing import List, Optional
from app.core.database import get_db
from app.genres import jaccard_similarity, parse_genres
from app.models.movie import Movie
from app.schemas.movie import MovieResponse

router = APIRouter()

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
