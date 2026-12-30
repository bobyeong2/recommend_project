from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_
from typing import List

from app.core.database import get_db
from app.models.user import User
from app.models.movie import Movie
from app.models.watchlist import Watchlist
from app.schemas.watchlist import WatchlistItem
from app.api.dependencies import get_current_user

router = APIRouter()


@router.post("/{movie_id}", response_model=WatchlistItem)
async def add_to_watchlist(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """영화를 찜 목록에 추가 (이미 있으면 그대로 반환 - 멱등)"""

    movie = (await db.execute(select(Movie).where(Movie.id == movie_id))).scalar_one_or_none()
    if not movie:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="영화를 찾을 수 없습니다")

    existing = (
        await db.execute(
            select(Watchlist).where(
                and_(Watchlist.user_id == current_user.id, Watchlist.movie_id == movie_id)
            )
        )
    ).scalar_one_or_none()

    if not existing:
        existing = Watchlist(user_id=current_user.id, movie_id=movie_id)
        db.add(existing)
        await db.commit()
        await db.refresh(existing)

    return WatchlistItem(
        movie_id=movie.id,
        title=movie.title,
        poster_path=movie.poster_path,
        genres=movie.genres,
        added_at=existing.created_at,
    )


@router.delete("/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_from_watchlist(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """영화를 찜 목록에서 제거 (없어도 에러 없이 성공 - 멱등)"""

    existing = (
        await db.execute(
            select(Watchlist).where(
                and_(Watchlist.user_id == current_user.id, Watchlist.movie_id == movie_id)
            )
        )
    ).scalar_one_or_none()

    if existing:
        await db.delete(existing)
        await db.commit()


@router.get("/ids", response_model=List[int])
async def get_watchlist_ids(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    현재 사용자가 찜한 영화 id 목록만 가볍게 조회 (영화 목록 화면에서 하트 표시용 -
    매 카드마다 별도로 찜 여부를 조회하지 않도록 한 번에 가져옴)
    """
    result = await db.execute(select(Watchlist.movie_id).where(Watchlist.user_id == current_user.id))
    return [row[0] for row in result.all()]


@router.get("", response_model=List[WatchlistItem])
async def get_watchlist(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """내 찜 목록 조회 (최근에 찜한 순)"""
    result = await db.execute(
        select(Watchlist, Movie)
        .join(Movie, Watchlist.movie_id == Movie.id)
        .where(Watchlist.user_id == current_user.id)
        .order_by(Watchlist.created_at.desc(), Watchlist.id.desc())
        .offset(skip)
        .limit(limit)
    )

    return [
        WatchlistItem(
            movie_id=movie.id,
            title=movie.title,
            poster_path=movie.poster_path,
            genres=movie.genres,
            added_at=watchlist.created_at,
        )
        for watchlist, movie in result.all()
    ]
