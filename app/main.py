import logging #260324 추가
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.logging_config import setup_logging  #260324 추가
from app.api.v1.api import api_router
from app.ml.inference.predictor import MovieRecommender
from app.core.database import engine
from app.core.redis_client import redis_client
from app.middleware.request_logging import RequestLoggingMiddleware  #260324 추가

from prometheus_client import generate_latest, CONTENT_TYPE_LATEST #260325 추가
from sqlalchemy import text
from starlette.responses import JSONResponse, Response
setup_logging(log_level="DEBUG" if settings.DEBUG else "INFO")
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    앱 시작/종료 시 실행
    """
    # 시작: 모델 로드
    logger.info("=" * 70)
    logger.info(f"{settings.PROJECT_NAME} 시작 중...")
    logger.info("=" * 70)
    
    # 모델 pre-load (첫 요청 시 느린 것 방지)
    MovieRecommender()
    
    logger.info("=" * 70)
    logger.info("서비스 준비 완료!")
    logger.info("=" * 70)
    
    # Redis 연결
    logger.info("Redis 연결 중...")
    try:
        await redis_client.connect(settings.REDIS_URL)
        logger.info("Redis connected")
    except Exception as e:
        logger.warning(f"Redis connection failed: {e} (service will run without cache)")
        
    logger.info("=" * 70)
    logger.info(" 서비스 준비 완료!")
    logger.info("=" * 70)
    
    yield
    
    # ==================== 종료 ====================
    logger.info("=" * 70)
    logger.info("서비스 종료 중...")
    logger.info("=" * 70)
    
    # Redis 연결 종료
    logger.info("🔌 Redis 연결 종료 중...")
    await redis_client.disconnect()
    
    logger.info("✅ 서비스 종료 완료")


# FastAPI 앱 생성
app = FastAPI(
    title=settings.PROJECT_NAME,
    version="2.2.0",
    description="Neural Collaborative Filtering 기반 영화 추천 서비스",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan
)

"""
요청 → [CORS (바깥)] → [로깅 (안쪽)] → 핸들러
응답 ← [CORS (바깥)] ← [로깅 (안쪽)] ← 핸들러
"""
# 미들웨어 등록 (순서 중요 : 먼저 등록된 것이 안쪽)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 라우터 등록
app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/")
async def root():
    """헬스 체크"""
    return {
        "service": settings.PROJECT_NAME,
        "status": "healthy",
        "version": "2.2.0"
    }


@app.get("/health")
async def health_check():
    """
    Liveness probe: 프로세스가 요청에 응답할 수 있는지만 확인.
    DB/Redis 등 의존성 상태는 /ready를 사용할 것.
    """
    return {"status": "healthy", "color": os.getenv("CONTAINER_NAME", "unknown")}


@app.get("/ready")
async def readiness_check():
    """
    Readiness probe: 실제 의존성(DB, Redis, 모델)을 점검해 트래픽을
    받을 준비가 됐는지 확인. 하나라도 실패하면 503을 반환함.
    """
    checks = {}

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as e:
        # 원본 예외 메시지(접속 정보, 쿼리 등)는 로그에만 남기고, 외부에는
        # 일반화된 상태만 노출함 - /ready는 인증 없이 호출 가능하므로, DB/Redis
        # 내부 구성 정보가 그대로 노출되는 걸 막기 위함
        logger.exception("readiness check: database 연결 실패")
        checks["database"] = "error"

    if redis_client.redis is not None:
        try:
            await redis_client.redis.ping()
            checks["redis"] = "ok"
        except Exception as e:
            logger.exception("readiness check: redis 연결 실패")
            checks["redis"] = "error"
    else:
        # Redis는 캐시 전용으로 설계되어 있어 미연결 상태도 "저하된 상태"로 취급,
        # 서비스 자체를 unready로 만들지는 않음 (app/core/redis_client.py 참고)
        checks["redis"] = "disconnected (degraded, non-blocking)"

    recommender = MovieRecommender()
    checks["model"] = "loaded" if (recommender._skip_model or hasattr(recommender, "model")) else "not loaded"

    required_ok = checks["database"] == "ok" and checks["model"] == "loaded"

    status_code = 200 if required_ok else 503
    return JSONResponse(
        status_code=status_code,
        content={"status": "ready" if required_ok else "not_ready", "checks": checks},
    )


@app.get("/metrics")
async def prometheus_metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )