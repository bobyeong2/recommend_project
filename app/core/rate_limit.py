"""
Redis 기반 간단한 fixed-window rate limiter.

로그인/회원가입 같은 무인증 엔드포인트(무차별 대입/가입 어뷰징 방지)와,
predict/recommendations 같은 연산 비용이 큰 인증 엔드포인트에 적용함.

Redis 장애 시에는 fail-open(요청 통과)함 - rate limiting은 어뷰징 완화용
방어 계층이지, 핵심 인증/인가 로직이 아니므로 Redis 장애가 전체 서비스
장애로 번지지 않도록 함 (캐시와 동일한 트레이드오프).
"""
import logging

from fastapi import HTTPException, Request, status

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger(__name__)


def _client_ip(request: Request) -> str:
    # 리버스 프록시 뒤에 있는 배포 환경을 고려해 X-Forwarded-For를 우선 사용
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit_by_ip(key_prefix: str, limit: int, window_seconds: int):
    """IP 기준 rate limit 의존성을 생성함 (로그인/회원가입/리프레시 등 무인증 엔드포인트용)"""

    async def _dependency(request: Request):
        await _check_rate_limit(f"ratelimit:{key_prefix}:ip:{_client_ip(request)}", limit, window_seconds)

    return _dependency


def rate_limit_by_user(key_prefix: str, limit: int, window_seconds: int):
    """
    인증된 사용자 기준 rate limit 의존성을 생성함.

    FastAPI는 Depends 결과를 캐싱하므로, get_current_user가 이미 다른 Depends로
    호출된 상태라면 추가 DB 조회 없이 재사용됨.
    """
    from app.api.dependencies import get_current_user
    from app.models.user import User
    from fastapi import Depends

    async def _dependency(current_user: User = Depends(get_current_user)):
        await _check_rate_limit(f"ratelimit:{key_prefix}:user:{current_user.id}", limit, window_seconds)
        return current_user

    return _dependency


async def _check_rate_limit(key: str, limit: int, window_seconds: int) -> None:
    if settings.TESTING:
        return

    if not redis_client.redis:
        # Redis 미연결: fail-open
        return

    try:
        current = await redis_client.redis.incr(key)
        if current == 1:
            await redis_client.redis.expire(key, window_seconds)
    except Exception as e:
        logger.warning(f"Rate limit 확인 오류 (fail-open): key={key}, error={e}")
        return

    if current > limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="요청이 너무 많습니다. 잠시 후 다시 시도해주세요",
        )
