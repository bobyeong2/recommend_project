import pytest
import pytest_asyncio
from datetime import date
from sqlalchemy import event
from app.core.config import settings
from app.core.database import engine
from app.core.redis_client import redis_client
from app.models.user import User
from app.models.user_rating import UserRating

# created_at, updated_at 자동 설정
@event.listens_for(User, 'before_insert')
def set_user_timestamps(mapper, connection, target):
    if target.created_at is None:
        target.created_at = date.today()
    if target.updated_at is None:
        target.updated_at = date.today()

@event.listens_for(UserRating, 'before_insert')
def set_rating_timestamps(mapper, connection, target):
    if target.created_at is None:
        target.created_at = date.today()
    if target.updated_at is None:
        target.updated_at = date.today()

@pytest_asyncio.fixture(scope="function", autouse=True)
async def redis_connection():
    """
    각 테스트마다 Redis에 연결.

    httpx AsyncClient + ASGITransport는 FastAPI의 lifespan을 실행하지 않으므로,
    app/main.py의 startup 훅에서 하던 redis_client.connect()가 테스트에서는
    호출되지 않음. 토큰 블랙리스트/캐시 관련 테스트가 실제 Redis 동작을
    검증할 수 있도록 직접 연결/해제함.

    scope="session"이 아닌 "function"인 이유: pytest-asyncio가 기본적으로
    테스트 함수마다 새 이벤트 루프를 쓰기 때문에, 세션 스코프로 한 번만 연결하면
    이후 테스트에서 "Future attached to a different loop" 오류가 발생함.
    """
    await redis_client.connect(settings.REDIS_URL)
    yield
    await redis_client.disconnect()


@pytest_asyncio.fixture(scope="function", autouse=True)
async def cleanup_engine():
    """각 테스트 후 싱글톤 리셋 및 DB engine dispose"""
    from app.ml.inference.predictor import MovieRecommender
    MovieRecommender._instance = None
    MovieRecommender._initialized = False
    
    yield
    
    await engine.dispose()
