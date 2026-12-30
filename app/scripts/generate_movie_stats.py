"""
movie_stats 테이블 초기 데이터 생성

training_ratings(79M)에서 영화별 avg_rating, rating_count를 집계
movie_stats table에 저장함.

1회성 실행, 이후 갱신은 BackGroundTask에서 처리됨

사용법:
    python scripts/generate_movie_stats.py
    
"""
import asyncio
from datetime import datetime
from sqlalchemy import text

from app.core.database import AsyncSessionLocal, engine

async def main():
    print(f"시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print("movie_stats 테이블 데이터 생성 중...")
    print("training_ratings 79M행 집계 (수 분 소요)")
    print("=" * 70)
    
    async with AsyncSessionLocal() as session:
        async with session.begin():
            # Stage only one row per movie before taking any snapshot write locks.
            result = await session.execute(text("""
                SELECT movie_id, AVG(rating) AS avg_rating, COUNT(*) AS rating_count
                FROM training_ratings
                GROUP BY movie_id
            """))
            rows = [dict(row) for row in result.mappings()]

            await session.execute(text("DELETE FROM movie_stats"))
            insert = text("""
                INSERT INTO movie_stats (movie_id, avg_rating, rating_count, updated_at)
                VALUES (:movie_id, :avg_rating, :rating_count, NOW())
            """)
            for offset in range(0, len(rows), 1000):
                await session.execute(insert, rows[offset:offset + 1000])

        count_result = await session.execute(text(
            """select count(*)
                from movie_stats
            """
        ))
        total = count_result.scalar()
        
        sample_result = await session.execute(text(
            """
            select movie_id, avg_rating, rating_count
                from movie_stats
                order by rating_count DESC
                limit 5
            """
        ))
        top_movies = sample_result.fetchall()
        
        print(f"\nmovie_stats 생성 완료: {total:,}건")
        print("\n인기 영화 TOP 5:")
        for movie_id, avg_rating, rating_count in top_movies:
            print(f"  movie_id={movie_id}, avg={avg_rating:.2f}, count={rating_count:,}")
 
    print(f"\n종료: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    
if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        loop = asyncio.new_event_loop()
        loop.run_until_complete(engine.dispose())
        loop.close()
 