import pytest
from httpx import ASGITransport, AsyncClient

from app.api.v1.endpoints.movies import ONBOARDING_GENRES
from app.main import app


@pytest.mark.asyncio
async def test_onboarding_movies_are_diverse_and_unique():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/movies/onboarding")
        assert response.status_code == 200

        movies = response.json()
        assert 1 <= len(movies) <= 12

        ids = [m["id"] for m in movies]
        assert len(ids) == len(set(ids))  # 중복 없음

        for movie in movies:
            assert movie["title"]


@pytest.mark.asyncio
async def test_onboarding_covers_every_configured_genre():
    """
    ONBOARDING_GENRES의 각 장르 문자열이 실제 DB의 genres 값과 정확히 일치하지
    않으면(오타, 장르 체계 변경 등) 그 장르는 조용히 통째로 빠지게 됨 - 설정된
    장르 수만큼 결과가 나오는지로 그걸 감지함 (데이터가 그만큼 다양하다는 전제하에)
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/movies/onboarding")
        movies = response.json()
        assert len(movies) == len(ONBOARDING_GENRES), (
            f"설정된 장르 {len(ONBOARDING_GENRES)}개 중 일부가 매칭되지 않음 - "
            f"ONBOARDING_GENRES의 오타나 DB 장르 표기 변경 여부를 확인할 것"
        )

        all_genres = {g for movie in movies for g in (movie["genres"] or [])}
        missing = set(ONBOARDING_GENRES) - all_genres
        assert not missing, f"다음 설정된 장르에 매칭되는 영화가 없음: {missing}"


@pytest.mark.asyncio
async def test_onboarding_is_cached():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        first = await client.get("/api/v1/movies/onboarding")
        second = await client.get("/api/v1/movies/onboarding")
        assert first.json() == second.json()  # 캐시 히트든 미스든 결과가 안정적이어야 함


@pytest.mark.asyncio
async def test_onboarding_is_public():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/movies/onboarding")
        assert response.status_code == 200  # 인증 없이도 접근 가능
