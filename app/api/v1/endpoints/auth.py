import logging
import secrets
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Cookie, Depends, HTTPException, Request, Response, status
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from datetime import date

from app.core.config import settings
from app.core.database import get_db
from app.core.rate_limit import rate_limit_by_ip
from app.core.redis_client import redis_client
from app.core.security import (
    REFRESH_TOKEN_EXPIRE_DAYS,
    get_password_hash,
    verify_password,
    create_access_token,
    create_refresh_token,
    decode_token
)
from app.models.user import User
from app.schemas.user import (
    UserCreate,
    UserLogin,
    Token,
    UserResponse,
    PasswordResetRequest,
    PasswordResetConfirm,
    EmailVerifyConfirm,
)
from app.api.dependencies import get_current_user, require_session, require_sid, security, session_key
from app.services.email_service import send_email

logger = logging.getLogger(__name__)
SESSION_TTL_SECONDS = REFRESH_TOKEN_EXPIRE_DAYS * 86400 + 60

router = APIRouter()

REFRESH_COOKIE = "__Secure-refresh"
COOKIE_OPTIONS = {
    "path": "/api/v1/auth",
    "secure": True,
    "httponly": True,
    "samesite": "Strict",
}


def _token_response(response: Response, access_token: str, refresh_token: str) -> Token:
    response.set_cookie(
        REFRESH_COOKIE, refresh_token, max_age=REFRESH_TOKEN_EXPIRE_DAYS * 86400, **COOKIE_OPTIONS
    )
    return Token(access_token=access_token)


def _clear_refresh_cookie(response: Response) -> None:
    response.set_cookie(
        REFRESH_COOKIE, "", max_age=0, expires="Thu, 01 Jan 1970 00:00:00 GMT", **COOKIE_OPTIONS
    )


class CookieAuthRoute(APIRoute):
    """Check browser headers before body parsing, rate limits or authentication."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            try:
                origins = request.headers.getlist("origin")
                if (
                    request.headers.getlist("x-csrf-guard") != ["1"]
                    or len(origins) != 1
                    or (
                        "*" not in settings.BACKEND_CORS_ORIGINS
                        and origins[0] not in settings.BACKEND_CORS_ORIGINS
                    )
                ):
                    raise HTTPException(status_code=403, detail="CSRF check failed")
                response = await handle(request)
            except HTTPException as exc:
                response = await http_exception_handler(request, exc)
                if self.endpoint is refresh_token and exc.status_code == 401:
                    _clear_refresh_cookie(response)
            except RequestValidationError as exc:
                response = await request_validation_exception_handler(request, exc)

            response.headers["Cache-Control"] = "no-store"
            return response

        return guarded


cookie_router = APIRouter(route_class=CookieAuthRoute)

PASSWORD_RESET_TTL_SECONDS = 30 * 60  # 30분
EMAIL_VERIFY_TTL_SECONDS = 24 * 60 * 60  # 24시간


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


@cookie_router.post(
    "/login",
    response_model=Token,
    dependencies=[Depends(rate_limit_by_ip("login", limit=10, window_seconds=60))],
)
async def login(
    response: Response,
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
    sid = str(uuid4())
    claims = {"sub": str(user.id), "token_version": user.token_version, "sid": sid}
    access_token = create_access_token(data=claims)
    refresh_token = create_refresh_token(data=claims)
    if not await redis_client.start_session(session_key(user.id, sid), SESSION_TTL_SECONDS):
        raise HTTPException(status_code=503, detail="Session creation failed")

    return _token_response(response, access_token, refresh_token)


@cookie_router.post(
    "/refresh",
    response_model=Token,
    dependencies=[Depends(rate_limit_by_ip("refresh", limit=20, window_seconds=60))],
)
async def refresh_token(
    response: Response,
    cookie: str | None = Cookie(None, alias=REFRESH_COOKIE),
    db: AsyncSession = Depends(get_db)
):
    """
    토큰 갱신
    
    - Refresh Token으로 새 Access Token 발급
    """
    
    payload = decode_token(cookie) if cookie else None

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
    sid = require_sid(payload)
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

    # 비밀번호 재설정 이후 발급된 refresh token이 아니면 거부함 (claim 자체가
    # 없는 과거 토큰은 0으로 간주 - get_current_user와 동일한 하위호환 처리)
    if payload.get("token_version", 0) != user.token_version:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 Refresh Token입니다"
        )

    # 새 토큰 발급
    claims = {"sub": str(user.id), "token_version": user.token_version, "sid": sid}
    access_token = create_access_token(data=claims)
    refresh_token = create_refresh_token(data=claims)
    await require_session(user.id, sid, SESSION_TTL_SECONDS)

    return _token_response(response, access_token, refresh_token)


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user)
):
    """현재 로그인한 사용자 정보"""
    return current_user


@cookie_router.post("/logout")
async def logout(
    response: Response,
    cookie: str | None = Cookie(None, alias=REFRESH_COOKIE),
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

    tokens = [(jti, payload["exp"])]
    if cookie:
        refresh_payload = decode_token(cookie)
        refresh_jti = refresh_payload.get("jti") if refresh_payload else None
        if (
            refresh_payload
            and refresh_payload.get("type") == "refresh"
            and refresh_payload.get("sub") == payload["sub"]
            and refresh_payload.get("sid") == payload["sid"]
            and refresh_payload.get("exp")
            and refresh_jti
        ):
            tokens.append((refresh_jti, refresh_payload["exp"]))
        else:
            logger.warning("로그아웃: 제공된 refresh_token이 유효하지 않아 무효화를 건너뜀")

    if not await redis_client.blacklist_tokens(
        tokens, session_key=session_key(current_user.id, payload["sid"])
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="로그아웃 처리에 실패했습니다. 잠시 후 다시 시도해주세요"
        )

    _clear_refresh_cookie(response)
    return {"message": "로그아웃 되었습니다"}


router.include_router(cookie_router)

PASSWORD_RESET_COOLDOWN_SECONDS = 60
EMAIL_VERIFY_COOLDOWN_SECONDS = 60


async def _dispatch_password_reset_email(user_id: int, email: str, token_version: int) -> None:
    """
    실제 토큰 생성 + 메일 발송을 요청/응답 사이클 '뒤'에서 수행함 (BackgroundTasks).

    가입된 이메일이면 Redis 기록 + 메일 발송까지 하고, 아니면 아무 일도 안 하는데
    -  이 작업 전체를 응답 "전"에 동기로 했다면, 가입 여부에 따라 응답 시간이
    눈에 띄게 달라져서(존재하는 이메일은 토큰 생성+메일 발송 비용이 더 듦)
    응답 지연 시간만으로 이메일 가입 여부를 추측할 수 있었음(타이밍 사이드채널).
    응답은 항상 즉시 나가고, 이 함수는 그 이후에 실행됨.
    """
    token = secrets.token_urlsafe(32)
    # token_version을 같이 묶어서 저장 - 이 링크가 발급된 "이후"에 다른 재설정이
    # 먼저 일어나면(token_version 증가) 이 링크는 더 이상 유효하지 않게 됨
    created = await redis_client.create_one_time_token(
        "pwreset", token, f"{user_id}:{token_version}", PASSWORD_RESET_TTL_SECONDS
    )
    if not created:
        logger.error(f"비밀번호 재설정 토큰 생성 실패: user_id={user_id}")
        return

    reset_link = f"{settings.FRONTEND_BASE_URL}/reset-password?token={token}"
    await send_email(
        email,
        "[BOB MOVIE] 비밀번호 재설정",
        f"아래 링크에서 비밀번호를 재설정해주세요 (30분간 유효):\n{reset_link}\n\n"
        "본인이 요청하지 않았다면 이 메일을 무시해도 됩니다.",
    )


@router.post(
    "/password-reset/request",
    dependencies=[Depends(rate_limit_by_ip("password_reset_request", limit=5, window_seconds=60))],
)
async def request_password_reset(
    data: PasswordResetRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
):
    """
    비밀번호 재설정 메일 요청.

    가입된 이메일인지 여부와 무관하게 항상 같은 메시지를 반환함 - 응답 내용은
    물론 응답 시간으로도 "이 이메일이 가입되어 있는지"를 외부에 노출하지 않기
    위함 (실제 토큰 생성/메일 발송은 BackgroundTasks로 응답 이후에 수행함).

    IP당 제한(위 rate_limit)과는 별개로, 같은 수신자 이메일로는 짧은 시간 안에
    반복 발송되지 않도록 함 (여러 IP를 돌아가며 특정 피해자 메일함을 스팸으로
    채우는 것을 막기 위함)
    """
    normalized_email = data.email.strip().lower()
    allowed = await redis_client.claim_cooldown(
        f"pwreset_cooldown:{normalized_email}", PASSWORD_RESET_COOLDOWN_SECONDS
    )

    if allowed:
        result = await db.execute(select(User).where(User.email == data.email))
        user = result.scalar_one_or_none()
        if user:
            background_tasks.add_task(
                _dispatch_password_reset_email, user.id, user.email, user.token_version
            )

    return {"message": "해당 이메일로 가입된 계정이 있다면 재설정 링크를 보냈습니다"}


@router.post(
    "/password-reset/confirm",
    dependencies=[Depends(rate_limit_by_ip("password_reset_confirm", limit=10, window_seconds=60))],
)
async def confirm_password_reset(
    data: PasswordResetConfirm,
    db: AsyncSession = Depends(get_db)
):
    """토큰으로 새 비밀번호를 설정함 (토큰은 1회용)"""
    value = await redis_client.consume_one_time_token("pwreset", data.token)
    user_id, issued_token_version = _parse_user_token_version(value)
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="유효하지 않거나 만료된 토큰입니다"
        )

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()

    # 토큰 발급 이후 이미 다른 재설정이 일어났다면(token_version 변경) 이 토큰은
    # 더 이상 유효하지 않음 - 같은 계정에 대해 발급된 여러 재설정 링크 중 하나가
    # 쓰이고 나면 나머지는 전부 무효화됨
    if not user or user.token_version != issued_token_version:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="유효하지 않거나 만료된 토큰입니다"
        )

    user.hashed_password = get_password_hash(data.new_password)
    # 재설정 이전에 발급된 모든 access/refresh 토큰을 즉시 무효화함 (탈취된
    # 토큰이 있었다면, 비밀번호를 바꿔도 만료 시한까지 계속 쓰일 수 있었음)
    user.token_version += 1
    await db.commit()

    return {"message": "비밀번호가 변경되었습니다"}


def _parse_user_token_version(value):
    """Redis에 "{user_id}:{token_version}" 형태로 저장해둔 값을 파싱함"""
    if not value:
        return None, None
    try:
        user_id_str, token_version_str = value.split(":")
        return int(user_id_str), int(token_version_str)
    except (ValueError, AttributeError):
        return None, None


async def _dispatch_verification_email(user_id: int, email: str) -> None:
    """request_password_reset과 동일한 이유로 BackgroundTasks에서 수행함"""
    token = secrets.token_urlsafe(32)
    created = await redis_client.create_one_time_token(
        "emailverify", token, str(user_id), EMAIL_VERIFY_TTL_SECONDS
    )
    if not created:
        logger.error(f"이메일 인증 토큰 생성 실패: user_id={user_id}")
        return

    verify_link = f"{settings.FRONTEND_BASE_URL}/verify-email?token={token}"
    await send_email(
        email,
        "[BOB MOVIE] 이메일 인증",
        f"아래 링크에서 이메일을 인증해주세요 (24시간 동안 유효):\n{verify_link}",
    )


@router.post("/email-verify/request")
async def request_email_verification(
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user)
):
    """로그인한 사용자 본인에게 이메일 인증 메일을 보냄"""
    if current_user.is_verified:
        return {"message": "이미 인증된 이메일입니다"}

    allowed = await redis_client.claim_cooldown(
        f"emailverify_cooldown:{current_user.id}", EMAIL_VERIFY_COOLDOWN_SECONDS
    )
    if allowed:
        background_tasks.add_task(_dispatch_verification_email, current_user.id, current_user.email)

    return {"message": "인증 메일을 보냈습니다"}


@router.post("/email-verify/confirm")
async def confirm_email_verification(
    data: EmailVerifyConfirm,
    db: AsyncSession = Depends(get_db)
):
    """토큰으로 이메일 인증을 완료함 (토큰은 1회용)"""
    value = await redis_client.consume_one_time_token("emailverify", data.token)
    if value is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="유효하지 않거나 만료된 토큰입니다"
        )

    try:
        user_id = int(value)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="유효하지 않거나 만료된 토큰입니다"
        )

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="유효하지 않거나 만료된 토큰입니다"
        )

    user.is_verified = True
    await db.commit()

    return {"message": "이메일이 인증되었습니다"}
