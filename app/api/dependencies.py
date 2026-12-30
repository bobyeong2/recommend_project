from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db
from app.core.redis_client import redis_client, RedisUnavailableError
from app.core.security import decode_token
from app.models.user import User

security = HTTPBearer()


def session_key(user_id: int, sid: str) -> str:
    return f"session:active:{user_id}:{sid}"


def require_sid(payload: dict) -> str:
    sid = payload.get("sid")
    if isinstance(sid, str):
        try:
            parsed = UUID(sid)
        except ValueError:
            pass
        else:
            if parsed.version == 4 and str(parsed) == sid:
                return sid
    raise HTTPException(status_code=401, detail="Invalid session ID")


async def require_session(user_id: int, sid: str, extend_ttl: int | None = None) -> None:
    try:
        active = await redis_client.session_active(session_key(user_id, sid), extend_ttl)
    except RedisUnavailableError as exc:
        raise HTTPException(status_code=503, detail="Session check unavailable") from exc
    if not active:
        raise HTTPException(status_code=401, detail="Inactive session")


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: AsyncSession = Depends(get_db)
) -> User:
    """현재 인증된 사용자 가져오기"""
    
    token = credentials.credentials

    # 토큰 디코딩
    payload = decode_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 토큰입니다"
        )

    jti = payload.get("jti")
    if jti:
        try:
            blacklisted = await redis_client.is_token_blacklisted(jti)
        except RedisUnavailableError:
            # fail-closed: 이미 로그아웃/무효화된 토큰이 Redis 장애 동안 다시
            # 통과하는 것을 막기 위해, 확인 자체가 안 되면 인증을 거부함
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="인증 상태를 확인할 수 없습니다. 잠시 후 다시 시도해주세요"
            )
        if blacklisted:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="유효하지 않은 토큰입니다"
            )

    # 토큰 타입 확인
    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access Token이 필요합니다"
        )

    # 사용자 조회
    user_id = payload.get("sub")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 토큰입니다"
        )

    try:
        user_id_int = int(user_id)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 토큰입니다"
        )

    await require_session(user_id_int, require_sid(payload))

    result = await db.execute(
        select(User).where(User.id == user_id_int)
    )
    user = result.scalar_one_or_none()
    
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="사용자를 찾을 수 없습니다"
        )

    # 비밀번호 재설정 시 token_version이 증가함 - 토큰에 박힌 값과 다르면 그
    # 재설정 이전에 발급된 토큰이라는 뜻이므로 거부함 (탈취된 토큰이 비밀번호를
    # 바꿔도 만료 시한까지 계속 쓰이는 것을 막기 위함). 이 필드가 생기기 전에
    # 발급된 토큰에는 claim 자체가 없으므로, 없으면 0으로 간주해 기존 세션이
    # 전부 즉시 로그아웃되지 않게 함
    if payload.get("token_version", 0) != user.token_version:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 토큰입니다"
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="비활성화된 계정입니다"
        )
    
    return user