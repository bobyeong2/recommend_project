# app/scripts/resume_ratings_import.py
"""
docker compose restart로 중간에 끊긴 training_ratings 임포트를 이어서 마저 넣는
일회성 스크립트. app/scripts/import_training_data.py의 import_training_ratings()와
동일한 로직이지만, CSV의 특정 행(skip_rows)부터 다시 시작함.
"""
import asyncio
import sys

import pandas as pd
from sqlalchemy import select

from app.core.database import AsyncSessionLocal, engine
from app.models.movie import Movie
from app.models.training import TrainingUser, TrainingRating


async def import_training_ratings_batch(session, batch_df, movie_map, user_map, batch_num):
    ratings_data = []
    skipped = 0

    for _, row in batch_df.iterrows():
        movie_id = movie_map.get(int(row["movie_code"]))
        if not movie_id:
            skipped += 1
            continue

        training_user_id = user_map.get(str(row['user_id']))
        if not training_user_id:
            skipped += 1
            continue

        ratings_data.append({
            "training_user_id": training_user_id,
            "movie_id": movie_id,
            "rating": int(row["score"]),
            "source": "crawled"
        })

    if ratings_data:
        await session.run_sync(
            lambda sync_session: sync_session.bulk_insert_mappings(
                TrainingRating, ratings_data
            )
        )
        await session.commit()

    print(f"  배치 {batch_num} 완료: {len(ratings_data):,}건 (스킵: {skipped:,})")
    return len(ratings_data), skipped


async def main(skip_rows: int):
    try:
        df = pd.read_csv("data/users_super_final.csv", encoding="utf8")
        print(f"전체 평점 데이터: {len(df):,}건 / {skip_rows:,}건부터 이어서 임포트")
        df = df.iloc[skip_rows:]
        print(f"이어서 처리할 데이터: {len(df):,}건")

        async with AsyncSessionLocal() as map_session:
            movie_result = await map_session.execute(select(Movie.movie_code, Movie.id))
            movie_map = {code: id for code, id in movie_result}

            user_result = await map_session.execute(
                select(TrainingUser.original_user_id, TrainingUser.id)
            )
            user_map = {uid: id for uid, id in user_result}

        print(f"영화 매핑: {len(movie_map):,}개")
        print(f"사용자 매핑: {len(user_map):,}명")

        batch_size = 20000
        total_batches = (len(df) + batch_size - 1) // batch_size
        print(f"총 {total_batches}개 배치로 처리")

        total_imported = 0
        total_skipped = 0

        for i in range(0, len(df), batch_size):
            batch_df = df.iloc[i:i + batch_size]
            batch_num = (i // batch_size) + 1

            async with AsyncSessionLocal() as batch_session:
                try:
                    imported, skipped = await import_training_ratings_batch(
                        batch_session, batch_df, movie_map, user_map, batch_num
                    )
                    total_imported += imported
                    total_skipped += skipped
                except Exception as e:
                    print(f"  배치 {batch_num} 에러: {e}")
                    await batch_session.rollback()
                    raise

        print(f"\n재개 임포트 완료! 임포트: {total_imported:,}건, 스킵: {total_skipped:,}건")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    skip = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    asyncio.run(main(skip))
