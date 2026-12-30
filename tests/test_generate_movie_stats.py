import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import engine
from app.scripts import generate_movie_stats


@pytest.mark.asyncio
async def test_interrupted_rebuild_preserves_snapshot(monkeypatch):
    # Connection-local tables shadow both real tables, even for the old
    # implementation that committed its DELETE before attempting the INSERT.
    async with engine.connect() as conn:
        try:
            await conn.execute(text("""
                CREATE TEMPORARY TABLE movie_stats (
                    movie_id INT PRIMARY KEY, avg_rating FLOAT,
                    rating_count INT, updated_at DATETIME
                ) ENGINE=InnoDB
            """))
            await conn.execute(text("""
                CREATE TEMPORARY TABLE training_ratings (movie_id INT, rating FLOAT)
            """))
            await conn.execute(text("INSERT INTO training_ratings VALUES (3, 5)"))
            await conn.execute(text("""
                INSERT INTO movie_stats VALUES (1, 4, 10, NOW()), (2, 3, 20, NOW())
            """))
            await conn.commit()
            monkeypatch.setattr(
                generate_movie_stats, "AsyncSessionLocal", lambda: AsyncSession(bind=conn)
            )

            def interrupt(connection, cursor, statement, parameters, context, many):
                if statement.strip().lower().startswith("insert into movie_stats"):
                    raise RuntimeError("interrupted before commit")

            event.listen(conn.sync_connection, "after_cursor_execute", interrupt)
            with pytest.raises(RuntimeError, match="interrupted before commit"):
                await generate_movie_stats.main()

            result = await conn.execute(text("""
                SELECT movie_id, avg_rating, rating_count FROM movie_stats ORDER BY movie_id
            """))
            assert result.all() == [(1, 4, 10), (2, 3, 20)]
        finally:
            await conn.execute(text("DROP TEMPORARY TABLE IF EXISTS training_ratings, movie_stats"))
