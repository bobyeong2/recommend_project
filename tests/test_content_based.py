from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from app.api.v1.endpoints import recommendations as api
from app.genres import parse_genres
from app.ml.inference.predictor import MovieRecommender, build_genre_preferences


class ContentBasedTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.rec = object.__new__(MovieRecommender)

    def test_missing_genres_never_match(self):
        rated = [{"movie_id": 1, "rating": 10, "genres": ""}]
        self.assertEqual(build_genre_preferences(rated), {})
        self.assertEqual(self.rec.recommend_content_based(rated, [{"movie_id": 2, "genres": ""}]), [])
        self.assertEqual(parse_genres("액션|"), {"액션"})
        rated[0]["genres"] = "액션|"
        candidates = [{"movie_id": 2, "genres": "|"}, {"movie_id": 3, "genres": "액션|"}]
        self.assertEqual(self.rec.recommend_content_based(rated, candidates),
                         [{"movie_id": 3, "predicted_rating": 10.0}])

    async def test_strategy_and_reason_on_ten_point_scale(self):
        popular = "많은 사용자가 높게 평가한 인기영화"
        for rating, genres, strategy, reason, score in [
            (1, "액션", "popular", popular, 8.0),
            (5, "액션", "popular", popular, 8.0),
            (7, "액션", "content_based", "좋아하는 영화와 유사한 장르", 10.0),
            (9, "", "popular", popular, 8.0),
        ]:
            with self.subTest(rating=rating):
                db = AsyncMock()
                db.scalar.return_value = 1
                ratings, movies = MagicMock(), MagicMock()
                ratings.scalars.return_value.all.return_value = [SimpleNamespace(movie_id=1, rating=rating)]
                movies.scalars.return_value.all.return_value = [
                    SimpleNamespace(id=i, genres="액션", title=str(i)) for i in (1, 2, 3)
                ]
                db.execute.side_effect = [ratings, movies]
                rated = [{"movie_id": 1, "rating": rating, "genres": genres}]
                candidates = [{"movie_id": 3, "genres": "액션"}]
                stats = [{"movie_id": i, "avg_rating": avg, "rating_count": 100}
                         for i, avg in [(1, 10), (2, 9), (3, 8)]]
                if strategy == "popular":
                    self.assertEqual(self.rec.recommend_content_based(rated, candidates), [])
                with patch.multiple(
                    api,
                    get_recommender=lambda: self.rec,
                    get_not_interested_ids=AsyncMock(return_value={2}),
                    get_movie_stats=AsyncMock(return_value=stats),
                    get_user_rated_movies_with_genres=AsyncMock(return_value=rated),
                    get_candidate_movies_with_genres=AsyncMock(return_value=candidates),
                ):
                    result = await api._generate_recommendations(db, 42, 1, False)
                self.assertEqual(result["strategy"], strategy)
                item, = result["recommendations"]
                self.assertEqual(item["movie_id"], 3)
                self.assertEqual(item["strategy"], strategy)
                self.assertEqual(item["reason"], reason)
                self.assertEqual(item["predicted_rating"], score)
