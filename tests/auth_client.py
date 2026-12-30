from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.main import app


def auth_client() -> AsyncClient:
    return AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://test.example",
        headers={"Origin": settings.BACKEND_CORS_ORIGINS[0], "X-CSRF-Guard": "1"},
    )
