from fastapi import APIRouter, Depends, HTTPException, status, Query,BackgroundTasks #260323추가
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import IntegrityError
from sqlalchemy import select, and_, func
from typing import List

from app.core.database import get_db
from app.models.user import User
from app.models.user_rating import UserRating
from app.models.movie import Movie
from app.schemas.rating import RatingCreate, RatingUpdate, RatingResponse, RatingWithMovie
from app.api.dependencies import get_current_user
from app.core.redis_client import redis_client # 260320 추가
from app.services.movie_stats_updater import update_movie_stats #260323추가
import logging # 260320 추가
from app.core.metrics import metrics
logger = logging.getLogger(__name__)

router = APIRouter()


def _duplicate_rating_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="이미 평점을 등록한 영화입니다. 수정하려면 PUT 요청을 사용하세요"
    )


@router.post("", response_model=RatingResponse, status_code=status.HTTP_201_CREATED)
async def create_rating(
    rating_data: RatingCreate,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    평점 등록
    
    - 1.0 ~ 10.0 범위, 0.5 단위
    - 한 영화당 하나의 평점만 가능
    """
    
    # 영화 존재 확인
    result = await db.execute(
        select(Movie).where(Movie.id == rating_data.movie_id)
    )
    movie = result.scalar_one_or_none()
    
    if not movie:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="영화를 찾을 수 없습니다"
        )
    
    # 이미 평점을 등록했는지 확인
    result = await db.execute(
        select(UserRating).where(
            and_(
                UserRating.user_id == current_user.id,
                UserRating.movie_id == rating_data.movie_id
            )
        )
    )
    existing_rating = result.scalar_one_or_none()
    
    if existing_rating:
        raise _duplicate_rating_error()
    
    # 평점 생성
    new_rating = UserRating(
        user_id=current_user.id,
        movie_id=rating_data.movie_id,
        rating=rating_data.rating
    )
    
    try:
        db.add(new_rating)
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        args = exc.orig.args
        if args and args[0] == 1062 and "unique_user_movie_rating" in str(exc.orig):
            raise _duplicate_rating_error() from exc
        raise
    await db.refresh(new_rating)
    
    # 평점 등록 후 캐시 무효화
    await redis_client.invalidate_user_cache(current_user.id)
    logger.info(f" 캐시 무효화: user_id={current_user.id}")
    
    metrics.rating_operations.labels(operation="create").inc()

    # 이 영화가 최근 이 사용자에게 추천으로 노출된 적 있다면, 참여도(전환)로 집계함.
    # consume(조회와 동시에 삭제)해서, 평가 -> 삭제 -> 재평가를 반복해도 같은
    # 노출 기록으로 전환이 중복 집계되지 않게 함
    shown_strategy = await redis_client.consume_shown_recommendation(
        current_user.id, rating_data.movie_id
    )
    if shown_strategy:
        metrics.recommendation_conversions.labels(strategy=shown_strategy).inc()

    # movie_stats 갱신 (BackgroundTask)
    background_tasks.add_task(update_movie_stats, rating_data.movie_id)
    return RatingResponse.model_validate(new_rating)


@router.get("", response_model=List[RatingWithMovie])
async def get_my_ratings(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    내 평점 목록 조회
    
    - 최신순 정렬
    - 페이지네이션 지원
    """
    
    result = await db.execute(
        select(UserRating, Movie.title)
        .join(Movie, UserRating.movie_id == Movie.id)
        .where(UserRating.user_id == current_user.id)
        .order_by(UserRating.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    
    ratings = []
    for rating, movie_title in result.all():
        ratings.append(
            RatingWithMovie(
                id=rating.id,
                movie_id=rating.movie_id,
                movie_title=movie_title,
                rating=rating.rating,
                created_at=rating.created_at,
                updated_at=rating.updated_at
            )
        )
    
    return ratings


@router.get("/movie/{movie_id}", response_model=RatingResponse)
async def get_my_rating_for_movie(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """특정 영화에 대한 내 평점 조회"""
    
    result = await db.execute(
        select(UserRating).where(
            and_(
                UserRating.user_id == current_user.id,
                UserRating.movie_id == movie_id
            )
        )
    )
    rating = result.scalar_one_or_none()
    
    if not rating:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="평점을 찾을 수 없습니다"
        )
    
    return rating


@router.put("/{rating_id}", response_model=RatingResponse)
async def update_rating(
    rating_id: int,
    rating_data: RatingUpdate,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """평점 수정"""
    
    # 평점 조회 (본인 것만)
    result = await db.execute(
        select(UserRating).where(
            and_(
                UserRating.id == rating_id,
                UserRating.user_id == current_user.id
            )
        )
    )
    rating = result.scalar_one_or_none()
    
    if not rating:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="평점을 찾을 수 없습니다"
        )
    
    # 평점 수정
    movie_id = rating.movie_id
    rating.rating = rating_data.rating
    await db.commit()
    await db.refresh(rating)
    
    # 평점 수정 후 캐시 무효화 추가
    await redis_client.invalidate_user_cache(current_user.id)
    logger.info(f"🗑️ 캐시 무효화: user_id={current_user.id}")
    
    metrics.rating_operations.labels(operation="update").inc()
    
    # movie_stats 갱신(BackgroundTask)
    background_tasks.add_task(update_movie_stats, movie_id)
    
    return RatingResponse.model_validate(rating)


@router.delete("/{rating_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_rating(
    rating_id: int,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """평점 삭제"""
    
    # 평점 조회 (본인 것만)
    result = await db.execute(
        select(UserRating).where(
            and_(
                UserRating.id == rating_id,
                UserRating.user_id == current_user.id
            )
        )
    )
    rating = result.scalar_one_or_none()
    
    if not rating:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="평점을 찾을 수 없습니다"
        )
    
    # 평점 삭제
    movie_id = rating.movie_id
    await db.delete(rating)
    await db.commit()

    # 평점 삭제 후 캐시 무효화 추가
    await redis_client.invalidate_user_cache(current_user.id)
    logger.info(f"🗑️ 캐시 무효화: user_id={current_user.id}")
    
    metrics.rating_operations.labels(operation="delete").inc()
    # movie_stats 갱신(BackgroundTask)
    background_tasks.add_task(update_movie_stats, movie_id)
    


@router.get("/stats/summary")
async def get_my_rating_stats(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """내 평점 통계"""
    
    result = await db.execute(
        select(
            func.count(UserRating.id).label('total_count'),
            func.avg(UserRating.rating).label('avg_rating'),
            func.max(UserRating.rating).label('max_rating'),
            func.min(UserRating.rating).label('min_rating')
        )
        .where(UserRating.user_id == current_user.id)
    )
    stats = result.one()
    
    return {
        "total_ratings": stats.total_count or 0,
        "average_rating": round(float(stats.avg_rating), 2) if stats.avg_rating else 0,
        "highest_rating": float(stats.max_rating) if stats.max_rating else 0,
        "lowest_rating": float(stats.min_rating) if stats.min_rating else 0
    }
    