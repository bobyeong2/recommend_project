import logging

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from datetime import date

from app.core.database import get_db
from app.core.rate_limit import rate_limit_by_ip
from app.core.redis_client import redis_client
from app.core.security import (
    get_password_hash,
    verify_password,
    create_access_token,
    create_refresh_token,
    decode_token
)
from app.models.user import User
from app.schemas.user import UserCreate, UserLogin, LogoutRequest, Token, TokenRefresh, UserResponse
from app.api.dependencies import get_current_user, security

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_by_ip("register", limit=5, window_seconds=60))],
)
async def register(
    user_data: UserCreate,
    db: AsyncSession = Depends(get_db)
):
    """
    회원가입
    
    - 이메일 중복 확인
    - 사용자명 중복 확인
    - 비밀번호 정책 검증 (8-128자/UTF-8 72바이트 이하, 영문+숫자+특수문자)
    """
    
    # 이메일 중복 확인
    result = await db.execute(
        select(User).where(User.email == user_data.email)
    )
    if result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="이미 사용 중인 이메일입니다"
        )
    
    # 사용자명 중복 확인
    result = await db.execute(
        select(User).where(User.username == user_data.username)
    )
    if result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="이미 사용 중인 사용자명입니다"
        )
    
    # 사용자 생성
    new_user = User(
        email=user_data.email,
        username=user_data.username,
        full_name=user_data.full_name,
        hashed_password=get_password_hash(user_data.password),
        role='user'
    )
    
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)
    
    return new_user


@router.post(
    "/login",
    response_model=Token,
    dependencies=[Depends(rate_limit_by_ip("login", limit=10, window_seconds=60))],
)
async def login(
    user_data: UserLogin,
    db: AsyncSession = Depends(get_db)
):
    """
    로그인
    
    - 성공 시 Access Token (15분) + Refresh Token (7일) 발급
    """
    
    # 사용자 조회
    result = await db.execute(
        select(User).where(User.email == user_data.email)
    )
    user = result.scalar_one_or_none()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="이메일 또는 비밀번호가 올바르지 않습니다"
        )
    
    # 비밀번호 검증
    if not verify_password(user_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="이메일 또는 비밀번호가 올바르지 않습니다"
        )
    
    # 활성화된 계정인지 확인
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="비활성화된 계정입니다"
        )
    
    # 로그인 성공
    user.last_login_at = date.today()
    await db.commit()
    
    # 토큰 생성
    access_token = create_access_token(data={"sub": str(user.id)})
    refresh_token = create_refresh_token(data={"sub": str(user.id)})
    
    return Token(
        access_token=access_token,
        refresh_token=refresh_token
    )


@router.post(
    "/refresh",
    response_model=Token,
    dependencies=[Depends(rate_limit_by_ip("refresh", limit=20, window_seconds=60))],
)
async def refresh_token(
    token_data: TokenRefresh,
    db: AsyncSession = Depends(get_db)
):
    """
    토큰 갱신
    
    - Refresh Token으로 새 Access Token 발급
    """
    
    payload = decode_token(token_data.refresh_token)

    if payload is None or payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 Refresh Token입니다"
        )

    user_id = payload.get("sub")
    jti = payload.get("jti")
    if user_id is None or payload.get("exp") is None or not jti:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 Refresh Token입니다"
        )

    try:
        user_id_int = int(user_id)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 Refresh Token입니다"
        )

    # 이 refresh token(jti)을 원자적으로 "1회 소비" 처리.
    # 이미 소비된 적이 있다면(재사용 시도) 또는 Redis 장애로 확인이 불가하다면 거부함(fail-closed).
    if not await redis_client.claim_jti_once(jti, payload["exp"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="이미 사용되었거나 유효하지 않은 Refresh Token입니다"
        )

    # 사용자 확인
    result = await db.execute(
        select(User).where(User.id == user_id_int)
    )
    user = result.scalar_one_or_none()

    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="사용자를 찾을 수 없거나 비활성화되었습니다"
        )

    # 새 토큰 발급
    access_token = create_access_token(data={"sub": str(user.id)})
    refresh_token = create_refresh_token(data={"sub": str(user.id)})

    return Token(
        access_token=access_token,
        refresh_token=refresh_token
    )


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user)
):
    """현재 로그인한 사용자 정보"""
    return current_user


@router.post("/logout")
async def logout(
    logout_data: LogoutRequest = LogoutRequest(),
    current_user: User = Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    """
    로그아웃 시 Access Token(및 선택적으로 제공된 Refresh Token)을 무효화.

    실제로 무효화에 실패한 경우(Redis 장애 등) 성공했다고 거짓 응답하지 않고 503을 반환함.
    """
    token = credentials.credentials
    payload = decode_token(token)
    jti = payload.get("jti") if payload else None
    if payload is None or payload.get("exp") is None or not jti:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 토큰입니다"
        )

    if not await redis_client.blacklist_token(jti, payload["exp"]):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="로그아웃 처리에 실패했습니다. 잠시 후 다시 시도해주세요"
        )

    # Refresh token도 함께 받았다면 같이 무효화 (세션 완전 종료). Access token과
    # 마찬가지로 무효화 실패를 성공으로 포장하지 않음 - 그렇지 않으면 사용자는
    # 로그아웃됐다고 믿지만 탈취된 refresh token이 계속 유효한 상태가 됨.
    if logout_data.refresh_token:
        refresh_payload = decode_token(logout_data.refresh_token)
        refresh_jti = refresh_payload.get("jti") if refresh_payload else None
        if refresh_payload and refresh_payload.get("exp") and refresh_jti:
            if not await redis_client.blacklist_token(refresh_jti, refresh_payload["exp"]):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="로그아웃 처리에 실패했습니다. 잠시 후 다시 시도해주세요"
                )
        else:
            logger.warning("로그아웃: 제공된 refresh_token이 유효하지 않아 무효화를 건너뜀")

    return {"message": "로그아웃 되었습니다"}
