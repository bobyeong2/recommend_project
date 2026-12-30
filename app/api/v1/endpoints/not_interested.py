from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import delete, select
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.core.database import get_db
from app.core.redis_client import redis_client
from app.models.movie import Movie
from app.models.not_interested import NotInterested
from app.models.user import User

router = APIRouter()


async def get_not_interested_ids(db: AsyncSession, user_id: int) -> set[int]:
    ids = await db.scalars(select(NotInterested.movie_id).where(NotInterested.user_id == user_id))
    return set(ids)


@router.get("/ids", response_model=list[int])
async def list_ids(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return sorted(await get_not_interested_ids(db, current_user.id))


@router.post("/{movie_id}")
async def dismiss_movie(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if await db.get(Movie, movie_id) is None:
        raise HTTPException(status_code=404, detail="Movie not found")

    user_id = current_user.id
    stmt = insert(NotInterested).values(user_id=user_id, movie_id=movie_id)
    await db.execute(stmt.on_duplicate_key_update(id=NotInterested.id))
    await db.commit()
    await redis_client.invalidate_user_cache(user_id)
    return {"movie_id": movie_id}


@router.delete("/{movie_id}", status_code=204)
async def restore_movie(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    user_id = current_user.id
    await db.execute(delete(NotInterested).where(
        NotInterested.user_id == user_id, NotInterested.movie_id == movie_id
    ))
    await db.commit()
    await redis_client.invalidate_user_cache(user_id)
