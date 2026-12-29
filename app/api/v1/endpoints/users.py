from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.models.user import User
from app.schemas.user import UserResponse, UserUpdate
from app.api.dependencies import get_current_user

router = APIRouter()

@router.get("/me", response_model=UserResponse)
async def get_my_info(
    current_user: User = Depends(get_current_user)
):
    """내 정보 조회"""
    return current_user

@router.put("/me", response_model=UserResponse)
async def update_my_info(
    user_update: UserUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """내 정보 수정"""
    if user_update.username:
        current_user.username = user_update.username

    try:
        await db.commit()
    except IntegrityError:
        # username에 UNIQUE 제약이 있어, 이미 다른 사용자가 쓰는 이름으로
        # 바꾸려 하면 여기서 걸림 - 처리하지 않으면 500으로 노출됨
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="이미 사용 중인 사용자명입니다"
        )

    await db.refresh(current_user)
    return current_user