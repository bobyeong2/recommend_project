import asyncio
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.core.database import engine


async def seed_test_db():
    async with engine.begin() as conn:
        movies_data = [
            (1, 1, '테스트 영화 1', 'Test Movie 1', '첫 번째 테스트 영화', '액션|드라마', 120, '2020-01-01', '/poster1.jpg', 7.5, 100.0),
            (2, 2, '테스트 영화 2', 'Test Movie 2', '두 번째 테스트 영화', '코미디', 90, '2020-02-01', '/poster2.jpg', 6.8, 80.0),
            (3, 3, '테스트 영화 3', 'Test Movie 3', '세 번째 테스트 영화', '스릴러|미스터리', 110, '2020-03-01', '/poster3.jpg', 8.0, 120.0),
            (4, 4, '테스트 영화 4', 'Test Movie 4', '네 번째 테스트 영화', '로맨틱', 95, '2020-04-01', '/poster4.jpg', 7.2, 90.0),
            (5, 5, '테스트 영화 5', 'Test Movie 5', '다섯 번째 테스트 영화', 'SF|액션', 130, '2020-05-01', '/poster5.jpg', 8.5, 150.0),
            (6, 6, '테스트 영화 6', 'Test Movie 6', '여섯 번째 테스트 영화', '드라마', 105, '2020-06-01', '/poster6.jpg', 7.8, 110.0),
            (7, 7, '테스트 영화 7', 'Test Movie 7', '일곱 번째 테스트 영화', '액션|코미디', 100, '2020-07-01', '/poster7.jpg', 7.0, 95.0),
            (8, 8, '테스트 영화 8', 'Test Movie 8', '여덟 번째 테스트 영화', '공포', 85, '2020-08-01', '/poster8.jpg', 6.5, 75.0),
            (9, 9, '테스트 영화 9', 'Test Movie 9', '아홉 번째 테스트 영화', '다큐멘터리', 120, '2020-09-01', '/poster9.jpg', 8.2, 130.0),
            (10, 10, '테스트 영화 10', 'Test Movie 10', '열 번째 테스트 영화', '애니메이션', 95, '2020-10-01', '/poster10.jpg', 7.9, 115.0),
            (11, 11, '테스트 영화 11', 'Test Movie 11', '11번 영화', '판타지', 100, '2020-11-01', '/poster11.jpg', 7.3, 100.0),
            (12, 12, '테스트 영화 12', 'Test Movie 12', '12번 영화', '모험', 110, '2020-12-01', '/poster12.jpg', 7.6, 105.0),
            (13, 13, '테스트 영화 13', 'Test Movie 13', '13번 영화', '코미디', 90, '2021-01-01', '/poster13.jpg', 7.1, 85.0),
            (14, 14, '테스트 영화 14', 'Test Movie 14', '14번 영화', '범죄', 115, '2021-02-01', '/poster14.jpg', 7.7, 110.0),
            (15, 15, '테스트 영화 15', 'Test Movie 15', '15번 영화', '로맨스', 95, '2021-03-01', '/poster15.jpg', 7.4, 90.0),
            (16, 16, '테스트 영화 16', 'Test Movie 16', '16번 영화', 'SF', 120, '2021-04-01', '/poster16.jpg', 8.0, 125.0),
            (17, 17, '테스트 영화 17', 'Test Movie 17', '17번 영화', '액션|드라마', 105, '2021-05-01', '/poster17.jpg', 7.5, 95.0),
            (18, 18, '테스트 영화 18', 'Test Movie 18', '18번 영화', '코미디', 88, '2021-06-01', '/poster18.jpg', 6.9, 80.0),
            (19, 19, '테스트 영화 19', 'Test Movie 19', '19번 영화', '공포', 92, '2021-07-01', '/poster19.jpg', 7.2, 88.0),
            (20, 20, '테스트 영화 20', 'Test Movie 20', '20번 영화', '드라마', 108, '2021-08-01', '/poster20.jpg', 7.8, 112.0),
        ]
        
        for movie in movies_data:
            await conn.execute(text("""
                INSERT INTO movies (id, movie_code, title, original_title, overview, genres, runtime, release_date, poster_path, mean_rating, popularity, created_at, updated_at)
                VALUES (:id, :code, :title, :orig, :overview, :genres, :runtime, :release, :poster, :rating, :pop, CURDATE(), CURDATE())
            """), {
                'id': movie[0], 'code': movie[1], 'title': movie[2], 'orig': movie[3],
                'overview': movie[4], 'genres': movie[5], 'runtime': movie[6],
                'release': movie[7], 'poster': movie[8], 'rating': movie[9], 'pop': movie[10]
            })
        
        stats_data = [
            (1, 7.5, 100), (2, 6.8, 80), (3, 8.0, 120), (4, 7.2, 90), (5, 8.5, 150),
            (6, 7.8, 110), (7, 7.0, 95), (8, 6.5, 75), (9, 8.2, 130), (10, 7.9, 115),
            (11, 7.3, 100), (12, 7.6, 105), (13, 7.1, 85), (14, 7.7, 110), (15, 7.4, 90),
            (16, 8.0, 125), (17, 7.5, 95), (18, 6.9, 80), (19, 7.2, 88), (20, 7.8, 112),
        ]
        
        for stat in stats_data:
            await conn.execute(text("""
                INSERT INTO movie_stats (movie_id, avg_rating, rating_count, updated_at)
                VALUES (:movie_id, :avg, :count, NOW())
            """), {'movie_id': stat[0], 'avg': stat[1], 'count': stat[2]})


def init_test_db():
    if not settings.TESTING or not (engine.url.database or "").endswith("_test"):
        raise RuntimeError("Set TESTING=true and DATABASE_URL to a database ending in _test")

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    # Feature branches may add independent migrations from the same parent.
    command.upgrade(config, "heads")
    asyncio.run(seed_test_db())
    print("Test DB initialized successfully")


if __name__ == "__main__":
    init_test_db()
