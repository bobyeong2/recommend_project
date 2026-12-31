import asyncio
from datetime import date
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from tests.auth_client import auth_client
from sqlalchemy import select

from app.core.database import AsyncSessionLocal, get_db
from app.core.security import decode_token
from app.main import app
from app.ml.inference.predictor import MovieRecommender
from app.models.movie import Movie
from app.models.user_rating import UserRating


async def _register_and_login(client, username):
    credentials = {"email": f"{username}@test.com", "username": username, "password": "Test1234!"}
    register_response = await client.post("/api/v1/auth/register", json=credentials)
    assert register_response.status_code == 201, register_response.text

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": credentials["email"], "password": credentials["password"]},
    )
    assert login_response.status_code == 200, login_response.text
    return login_response.json()


async def _a_movie_id() -> int:
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Movie.id).limit(1))
        return result.scalar_one()


BASE = "/api/v1/recommendations/not-interested"


@pytest_asyncio.fixture
async def client():
    async with auth_client() as session:
        yield session


@pytest.fixture(params=["/api/v1/movies", "/api/v1/movies/search"])
def fetch_movies(request, client):
    async def fetch(**params):
        if request.param.endswith("/search"):
            params["q"] = "boundary"
        return await client.get(request.param, params=params)

    return fetch


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["year_from", "year_to"])
@pytest.mark.parametrize("year", [0, 10000])
async def test_invalid_movie_year(fetch_movies, field, year):
    response = await fetch_movies(**{field: year})
    assert response.status_code == 422, response.text
    assert ["query", field] in [error["loc"] for error in response.json()["detail"]]


@pytest_asyncio.fixture
async def movie_db(monkeypatch):
    async with AsyncSessionLocal() as db:
        monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
        yield db


@pytest.mark.asyncio
@pytest.mark.parametrize("fragment", ["' OR '1'='1", "'; SELECT 1; -- "])
async def test_search_sql_text_is_literal(client, movie_db, fragment):
    query = fragment + uuid4().hex
    target = Movie(title=query)
    movie_db.add_all([target, Movie(title="unrelated")])
    await movie_db.flush()
    response = await client.get("/api/v1/movies/search", params={"q": query})
    assert response.status_code == 200, response.text
    assert [row["id"] for row in response.json()] == [target.id]


@pytest.mark.asyncio
async def test_concurrent_duplicate_ratings(client):
    tokens = await _register_and_login(client, f"race{uuid4().hex[:12]}")
    token = tokens["access_token"]
    user_id = int(decode_token(token)["sub"])
    movie_id = await _a_movie_id()
    # Keep each request's real get_db session and collect even failed responses.
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as concurrent:
        responses = await asyncio.gather(*(
            concurrent.post(
                "/api/v1/ratings",
                headers={"Authorization": f"Bearer {token}"},
                json={"movie_id": movie_id, "rating": 7.5},
            )
            for _ in range(4)
        ))

    async with AsyncSessionLocal() as db:
        rows = (await db.scalars(select(UserRating).where(
            UserRating.user_id == user_id, UserRating.movie_id == movie_id
        ))).all()
    assert len(rows) == 1
    assert rows[0].rating == 7.5
    assert [r.status_code for r in responses].count(201) == 1
    for response in responses:
        if response.status_code == 201:
            assert response.json()["id"] == rows[0].id
        else:
            assert response.status_code in (400, 409), response.text
            assert response.json()["detail"]


@pytest.mark.asyncio
async def test_movie_year_upper_bound(fetch_movies, movie_db):
    genre = uuid4().hex
    target = Movie(title="boundary", genres=genre, release_date=date.max)
    movie_db.add_all([target, Movie(title="boundary unknown", genres=genre)])
    await movie_db.flush()
    response = await fetch_movies(genre=genre, year_to=9999)
    assert response.status_code == 200, response.text
    assert [row["id"] for row in response.json()] == [target.id]


@pytest.mark.asyncio
@pytest.mark.parametrize("wildcard", ["_", "%"])
async def test_movie_genre_literal(fetch_movies, movie_db, wildcard):
    prefix = uuid4().hex
    genre = f"{prefix}{wildcard}end"
    target = Movie(title="boundary", genres=f"A|{genre}|B")
    movie_db.add_all([
        target,
        Movie(title="boundary near", genres=f"{prefix}Xend"),
        Movie(title="boundary suffix", genres=f"extra{genre}"),
    ])
    await movie_db.flush()
    response = await fetch_movies(genre=genre)
    assert response.status_code == 200, response.text
    assert [row["id"] for row in response.json()] == [target.id]


async def _headers(client):
    tokens = await _register_and_login(client, f"ni{uuid4().hex[:10]}")
    return {"Authorization": f"Bearer {tokens['access_token']}"}


@pytest.mark.asyncio
async def test_similar_movies(client, monkeypatch):
    async with AsyncSessionLocal() as db:
        # Keep fixture movies uncommitted and visible only to this request session.
        monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
        genre = uuid4().hex
        pair = f"{genre}|{genre}B"
        code = -(uuid4().int % 1000000000 + 1)
        movies = [
            Movie(title="target", genres=pair, movie_code=code),
            Movie(title="partial", genres=genre, popularity=100, movie_code=code-1),
            Movie(title="exact", genres=pair, popularity=1, movie_code=code-2),
            Movie(title="tie A", genres=pair, popularity=2, movie_code=code-3),
            Movie(title="tie B", genres=pair, popularity=2, movie_code=code-4),
            Movie(title="empty", genres="", movie_code=code-5),
            Movie(title="TMDB", genres=pair, popularity=999),
        ]
        db.add_all(movies)
        await db.flush()
        url = f"/api/v1/movies/{movies[0].id}/similar"
        response = await client.get(url)
        assert response.status_code == 200, response.text
        assert [m["id"] for m in response.json()] == [movies[i].id for i in (3, 4, 2, 1)]
        assert (await client.get(url, params={"limit": 1})).json() == response.json()[:1]
        assert (await client.get(f"/api/v1/movies/{movies[5].id}/similar")).json() == []
        assert (await client.get("/api/v1/movies/-1/similar")).status_code == 404


@pytest.mark.asyncio
async def test_dismissal_permissions(client):
    for method, path in [("GET", "ids"), ("POST", "1"), ("DELETE", "1")]:
        response = await client.request(method, f"{BASE}/{path}")
        assert response.status_code in (401, 403)
    response = await client.post(f"{BASE}/-1", headers=await _headers(client))
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_dismissal_idempotence_and_isolation(client):
    movie_id = await _a_movie_id()
    path = f"{BASE}/{movie_id}"
    owner = await _headers(client)
    other = await _headers(client)
    for _ in range(2):
        assert (await client.post(path, headers=owner)).status_code == 200
    assert (await client.get(f"{BASE}/ids", headers=other)).json() == []
    assert (await client.delete(path, headers=other)).status_code == 204
    assert (await client.get(f"{BASE}/ids", headers=owner)).json() == [movie_id]
    for _ in range(2):
        assert (await client.delete(path, headers=owner)).status_code == 204
    assert (await client.get(f"{BASE}/ids", headers=owner)).json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy, count", [("popular", 0), ("content_based", 1), ("hybrid", 5)])
async def test_dismiss_cached_recommendation(client, monkeypatch, strategy, count):
    headers = await _headers(client)
    if strategy == "hybrid":
        # A newly registered user has no trained embedding. Force the branch
        # and use neutral NCF scores while keeping the real candidate selection.
        monkeypatch.setattr(MovieRecommender, "has_user_embedding", lambda self, uid: True)
        monkeypatch.setattr(MovieRecommender, "predict", lambda self, uid, ids: {})

    if count:
        async with AsyncSessionLocal() as db:
            ids = (await db.scalars(
                select(Movie.id)
                .where(Movie.movie_code.isnot(None), Movie.genres != "")
                .order_by(Movie.popularity.desc())
                .limit(count)
            )).all()
        assert len(ids) == count
        for movie_id in ids:
            rating = await client.post(
                "/api/v1/ratings", headers=headers, json={"movie_id": movie_id, "rating": 9.0}
            )
            assert rating.status_code == 201, rating.text

    async def recommended_ids():
        response = await client.get("/api/v1/recommendations", headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["strategy"] == strategy
        return [row["movie_id"] for row in response.json()["recommendations"]]

    before = await recommended_ids()
    dismissed = before[0]
    assert (await client.post(f"{BASE}/{dismissed}", headers=headers)).status_code == 200
    after = await recommended_ids()
    assert after and dismissed not in after


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["asc", "desc"])
@pytest.mark.parametrize("sort_by,ascending", [
    ("title", [0, 1, 2]),
    ("release_date", [1, 2, 0]),
    ("rating", [2, 0, 1]),
    ("popularity", [0, 2, 1]),
])
async def test_filtered_movie_order(fetch_movies, movie_db, sort_by, ascending, order):
    genre = uuid4().hex
    rows = [
        Movie(title=f"boundary {name}", genres=f"A|{genre}", release_date=released,
              mean_rating=rating, popularity=popularity)
        for name, released, rating, popularity in [
            ("A", date(2021, 12, 31), 6, 1),
            ("B", date(2020, 1, 1), 9, 3),
            ("C", date(2020, 6, 1), 3, 2),
        ]
    ]
    movie_db.add_all(rows + [
        Movie(title="boundary early", genres=genre, release_date=date(2019, 12, 31)),
        Movie(title="boundary late", genres=genre, release_date=date(2022, 1, 1)),
        Movie(title="boundary other", genres=genre+"X", release_date=date(2021, 1, 1)),
        Movie(title="boundary unknown", genres=genre),
    ])
    await movie_db.flush()
    response = await fetch_movies(genre=genre, year_from=2020, year_to=2021,
                                  sort_by=sort_by, order=order)
    assert response.status_code == 200, response.text
    expected = ascending if order == "asc" else ascending[::-1]
    assert [item["id"] for item in response.json()] == [rows[i].id for i in expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_genre", [False, True])
async def test_similar_without_signal(client, movie_db, has_genre):
    target = Movie(title="alone", genres=uuid4().hex if has_genre else None)
    movie_db.add(target)
    await movie_db.flush()
    response = await client.get(f"/api/v1/movies/{target.id}/similar")
    assert response.status_code == 200
    assert response.json() == []
