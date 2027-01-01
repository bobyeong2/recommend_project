from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from starlette.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func #260322추가
from typing import List, Dict #260322추가

from app.core.database import get_db
from app.core.metrics import metrics # 260325 추가

from app.api.v1.endpoints.not_interested import get_not_interested_ids
from app.models.movie import Movie
from app.models.user_rating import UserRating # 260320추가
# from app.models.training import TrainingRating #260322추가
from app.models.movie_stats import MovieStats #260323추가
from app.models.user import User # 260320추가
from app.api.dependencies import get_current_user
from app.ml.inference.predictor import MovieRecommender, build_genre_preferences, is_valid_rating
from app.schemas.recommendation import (
    PredictionRequest,
    PredictionResponse,
    PredictionItem,
    RecommendationResponse,
    RecommendationItem
)

from app.core.rate_limit import rate_limit_by_user
from app.core.redis_client import redis_client # 260320추가
import logging # 260320추가
import time



logger = logging.getLogger(__name__)

router = APIRouter()

# 전역 recommender (싱글톤)
recommender = None


def get_recommender() -> MovieRecommender:
    """Recommender 인스턴스 가져오기"""
    global recommender
    if recommender is None:
        recommender = MovieRecommender()
    return recommender

async def get_movie_stats(db : AsyncSession) -> List[Dict]:
    """
    모든 영화의 통계 정보 조회 (인기 추천용)
    
    기존: training_ratings 79M row Group by (7Min)
    개선: movie_stats 약 2만행 select (밀리초)
    """
    result = await db.execute(
        select(
            MovieStats.movie_id,
            MovieStats.avg_rating,
            MovieStats.rating_count
        )
        .where(MovieStats.rating_count >= 10)
    )
    
    return [
        {
            "movie_id": row.movie_id,
            "avg_rating": float(row.avg_rating),
            "rating_count": int(row.rating_count)
        }
        for row in result.fetchall()
    ]
    
async def get_user_rated_movies_with_genres(
    db: AsyncSession,
    user_id: int
) -> List[Dict]:
    """
    사용자가 평가한 영화와 장르정보 (CBF용)
    """
    result = await db.execute(
        select(UserRating, Movie.genres)
        .join(Movie, UserRating.movie_id == Movie.id)
        .where(UserRating.user_id == user_id)
    )
    
    return [
        {
            "movie_id": rating.movie_id,
            "rating": float(rating.rating),
            "genres": movie_genres or ""
        }
        for rating, movie_genres in result.fetchall()
    ]

async def get_candidate_movies_with_genres(
    db: AsyncSession,
    exclude_movie_ids: List[int]
) -> List[Dict]:
    """
    추천 후보 영화 + 장르 정보
    """
    # movie_code가 없는 영화(TMDB 신작 수집분)는 장르 정보가 비어 있고 평점 이력도
    # 없어 콘텐츠 기반 추천에 기여를 못 하면서, 전체 후보 수만 키워 연산 비용을
    # 늘림 (35,387개로 늘어난 뒤 CBF 추천 응답시간이 0.5초 -> 4초 이상으로 저하된 것을
    # 실측으로 확인함). 개인화 추천 후보 풀은 장르 데이터가 갖춰진 기존 큐레이션
    # 데이터셋으로 한정함 - 신작은 트렌딩/찾아보기에서는 그대로 노출됨
    result = await db.execute(
        select(Movie.id, Movie.genres)
        .where(Movie.movie_code.isnot(None))
        .where(Movie.id.notin_(exclude_movie_ids) if exclude_movie_ids else True)
    )
    
    return [
        {
            "movie_id": movie_id,
            "genres": genres or ""
        }
        for movie_id, genres in result.fetchall()
    ]


async def get_hybrid_candidates(
    db: AsyncSession,
    rated_movie_ids: set[int],
) -> tuple[list[int], dict[int, float]]:
    """
    하이브리드 추천 후보 영화 id와 평균 평점을 한 번의 쿼리로 함께 조회함.

    movie_stats에 LEFT JOIN하여 평점 통계가 없는 영화도 candidate_movie_ids에는
    포함하되(NCF 점수만으로 랭킹), avg_scores에는 통계가 있는 영화만 담음.
    기존에는 전체 2만여 개 movie_code 영화를 먼저 조회해 Python에서 평가한
    영화를 제외한 뒤, 그 2만개를 다시 IN절로 movie_stats에서 조회했음
    (candidate 조회 ~98ms + 평균 평점 조회 ~105ms, 전체 응답의 ~90%).
    사용자가 평가한 영화 수는 적으므로 NOT IN으로 한 번에 제외/조인하면
    동일한 결과를 훨씬 빠르게 얻을 수 있음.
    """
    result = await db.execute(
        select(Movie.id, MovieStats.avg_rating)
        .outerjoin(MovieStats, Movie.id == MovieStats.movie_id)
        .where(Movie.movie_code.isnot(None), Movie.id.notin_(rated_movie_ids))
    )
    candidate_movie_ids = []
    avg_scores = {}
    for movie_id, avg_rating in result:
        candidate_movie_ids.append(movie_id)
        if avg_rating is not None:
            avg_scores[movie_id] = float(avg_rating)
    return candidate_movie_ids, avg_scores


async def _generate_recommendations(
    db: AsyncSession,
    user_id: int,
    top_k: int,
    apply_mmr: bool,
) -> dict:
    """
    사용자에게 맞는 추천 전략을 선택해 실제 추천 결과를 생성함.

    GET /recommendations (본인) 와 GET /recommendations/{user_id} (관리자/본인)
    양쪽 엔드포인트가 동일한 전략 선택/랭킹/캐싱 로직을 공유하도록 추출한 함수.
    """
    rec = get_recommender()

    # 사용자 평점 개수 확인
    result = await db.execute(
        select(UserRating).where(UserRating.user_id == user_id)
    )
    user_ratings = result.scalars().all()
    rating_count = len(user_ratings)

    curated_id = await db.scalar(
        select(Movie.id).where(Movie.movie_code.isnot(None)).limit(1)
    )
    if curated_id is None:
        raise HTTPException(status_code=404, detail="영화 데이터가 없습니다.")

    # 전략 선택: 평점 개수뿐 아니라 실제 NCF 임베딩 보유 여부도 함께 고려함.
    # (그렇지 않으면 평점 5개를 채우는 순간, 아직 재학습 전이라 임베딩이 없는
    # 사용자가 "하이브리드"로 분류되어 사실상 비개인화 평균 평점 순위로
    # 전락하면서 콘텐츠 기반 개인화를 오히려 잃어버리게 됨)
    strategy = ""
    reason_template = ""
    dismissed = await get_not_interested_ids(db, user_id)
    excluded = {r.movie_id for r in user_ratings} | dismissed
    use_hybrid = rating_count > 4 and rec.has_user_embedding(user_id)
    user_rated_movies = []
    if rating_count and not use_hybrid:
        if rating_count > 4:
            metrics.embedding_fallback_total.inc()
        user_rated_movies = await get_user_rated_movies_with_genres(db, user_id)

    if not use_hybrid and not build_genre_preferences(user_rated_movies):
        logger.info(f"인기 영화 추천: user_id={user_id}")
        strategy = "popular"
        reason_template = "많은 사용자가 높게 평가한 인기영화"

        movie_stats = [row for row in await get_movie_stats(db) if row["movie_id"] not in excluded]
        recommendations = await run_in_threadpool(rec.recommend_popular, movie_stats, top_k * 2)

    elif not use_hybrid:
        logger.info(f"CBF recommendations: user_id={user_id}, rating_count={rating_count}")
        strategy = "content_based"
        reason_template = "좋아하는 영화와 유사한 장르"

        candidate_movies = await get_candidate_movies_with_genres(db, list(excluded))
        recommendations = await run_in_threadpool(
            rec.recommend_content_based, user_rated_movies, candidate_movies, top_k * 2
        )

    else:
        # 평점도 충분하고 NCF 임베딩도 있는 사용자
        logger.info(f"하이브리드 추천: user_id={user_id}, rating_count={rating_count}")
        strategy = "hybrid"
        reason_template = "당신의 평점 패턴 기반 개인화 추천"
        candidate_movie_ids, avg_scores = await get_hybrid_candidates(db, excluded)

        # 하이브리드 추천
        recommendations = await run_in_threadpool(
            rec.recommend_hybrid,
            user_id,
            candidate_movie_ids,
            avg_scores,
            top_k * 2,
            ncf_weight=0.7
        )

    if apply_mmr and len(recommendations) > top_k:
        # 장르 정보를 추가
        movie_ids_for_genres = [r["movie_id"] for r in recommendations]
        result = await db.execute(
            select(Movie.id, Movie.genres)
            .where(Movie.id.in_(movie_ids_for_genres))
        )
        genres_map = {movie_id: genres for movie_id, genres in result.fetchall()}

        for rec_item in recommendations:
            rec_item["genres"] = genres_map.get(rec_item["movie_id"], "")

        # MMR 적용
        recommendations = await run_in_threadpool(
            rec.apply_mmr_diversity, recommendations, top_k, lambda_param=0.7
        )
    else:
        recommendations = recommendations[:top_k]

    # 영화 정보 조회
    movie_ids = [r['movie_id'] for r in recommendations]
    result = await db.execute(
        select(Movie).where(Movie.id.in_(movie_ids))
    )

    movies = {m.id: m for m in result.scalars().all()}

    # 결과 조합
    response_items = []
    for rec_item in recommendations:
        movie_id = rec_item['movie_id']
        if movie_id in movies:
            movie = movies[movie_id]
            response_items.append(
                RecommendationItem(
                    movie_id=movie_id,
                    title=movie.title,
                    predicted_rating=round(rec_item["predicted_rating"], 2),
                    reason=reason_template,
                    strategy=strategy,
                    genres=movie.genres
                )
            )

    return {
        "user_id": user_id,
        "strategy": strategy,
        "recommendations": [item.model_dump() for item in response_items]
    }


async def _record_shown(user_id: int, response_data: dict) -> None:
    """응답에 담긴 추천 영화들을 '방금 이 사용자에게 노출됨'으로 기록함 (참여도 측정용)"""
    strategy = response_data["strategy"]
    movie_strategy_map = {item["movie_id"]: strategy for item in response_data["recommendations"]}
    await redis_client.record_recommendations_shown(user_id, movie_strategy_map)
    metrics.recommendation_impressions.labels(strategy=strategy).inc(len(movie_strategy_map))


async def _cache_is_fresh(db: AsyncSession, user_id: int, cached_data: dict) -> bool:
    cached_on = cached_data.get("_cached_on")
    if not cached_on:
        return False  # Entries written before the rating check was introduced.

    candidate_ids = [item["movie_id"] for item in cached_data["recommendations"]]
    if not (await get_not_interested_ids(db, user_id)).isdisjoint(candidate_ids):
        return False
    if not candidate_ids:
        return True

    # Rating timestamps are DATEs. Include same-day changes because generation
    # already excludes every movie rated at the time of the snapshot.
    since = date.fromisoformat(cached_on)
    overlap = select(UserRating.id).where(
        UserRating.user_id == user_id,
        UserRating.movie_id.in_(candidate_ids),
        (UserRating.updated_at >= since) | (UserRating.created_at >= since),
    ).exists()
    return not await db.scalar(select(overlap))


async def _get_or_generate_recommendations(
    db: AsyncSession,
    user_id: int,
    top_k: int,
    apply_mmr: bool,
    track_impressions: bool = True,
) -> RecommendationResponse:
    """
    캐시 조회 → 없으면 생성 → 캐싱까지 포함한 공통 경로

    track_impressions: 관리자가 /recommendations/{user_id}로 다른 사용자의 추천을
    조회하는 경우처럼, "응답을 받는 사람"과 "실제로 화면에서 보는 사람"이 다를 때는
    False로 넘겨서 노출 기록을 남기지 않음 (안 그러면 그 사용자는 본 적도 없는
    추천이 노출된 것으로 잘못 집계됨)
    """
    # 계산 시작 "전" 시점의 캐시 세대를 캡처해둠. 계산 도중 평점이 바뀌어 세대가
    # 올라가도, 이 응답은 "계산 시작 시점 기준"의 결과이므로 그 이전 세대로
    # 저장해야 함 (최신 세대로 저장하면 오히려 최신인 척하는 stale 캐시가 됨).
    version = await redis_client.get_recommendation_version(user_id)
    model_version = get_recommender().model_version

    cached_data = await redis_client.get_recommendation_cache(user_id, version, top_k, apply_mmr, model_version)
    if cached_data and await _cache_is_fresh(db, user_id, cached_data):
        cached_data.pop("_cached_on")
        logger.info(f"캐시에서 추천 결과 반환: user_id={user_id}")
        if track_impressions:
            await _record_shown(user_id, cached_data)
        return RecommendationResponse(**cached_data)

    logger.info(f" 새로운 추천 생성 중 : user_id={user_id}")
    start_time = time.perf_counter()

    # Use the rating database's clock and cover changes during generation.
    cached_on = await db.scalar(select(func.current_date()))
    response_data = await _generate_recommendations(db, user_id, top_k, apply_mmr)

    await redis_client.set_recommendation_cache(
        user_id, {**response_data, "_cached_on": cached_on.isoformat()},
        version, top_k, apply_mmr, model_version, ttl=3600,
    )
    if track_impressions:
        await _record_shown(user_id, response_data)

    elapsed = time.perf_counter() - start_time
    strategy = response_data["strategy"]
    metrics.recommendation_latency.labels(strategy=strategy).observe(elapsed)
    metrics.recommendation_requests.labels(strategy=strategy).inc()
    logger.info(f"추천 생성 소요 시간: {elapsed * 1000: .1f}ms, strategy={strategy}")
    logger.info(
        f"추천 완료 및 캐싱 : user_id={user_id}, "
        f"count={len(response_data['recommendations'])}, strategy={strategy}"
    )

    return RecommendationResponse(**response_data)


@router.get("",response_model=RecommendationResponse)
async def get_my_recommendations(
    top_k: int = Query(10, ge=1, le=100, description="추천 영화 개수"),
    apply_mmr: bool = Query(True, description="MMR 다양성 보장 적용 여부"),
    current_user: User = Depends(rate_limit_by_user("recommendations", limit=60, window_seconds=60)),
    db: AsyncSession = Depends(get_db)
):
    """
    로그인한 사용자 맞춤 추천 (Redis 캐싱)

    - top_k : 추천할 영화 개수 (기본 10개)
    - apply_mmr : MMR 다양성 보정 적용 여부 (default True)
    """
    return await _get_or_generate_recommendations(db, current_user.id, top_k, apply_mmr)


@router.get("/embedding-coverage")
async def get_embedding_coverage(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    (관리자 전용) 하이브리드 자격(평점 5개 이상)이 있는 사용자 중 실제 NCF
    임베딩을 보유한 비율.

    이 값이 낮게 유지되면, 평점 5개를 채운 사용자들이 계속 콘텐츠 기반으로만
    서빙되고 있다는 뜻 - 재학습(retrain) 주기가 신규 사용자 증가를 못 따라가고
    있을 가능성이 큼. 조회할 때마다 ncf_embedding_coverage_ratio 게이지를 갱신함
    (상시 계산되는 값이 아니라 조회 시점 스냅샷).
    """
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="관리자만 조회할 수 있습니다")

    rec = get_recommender()

    result = await db.execute(
        select(UserRating.user_id)
        .group_by(UserRating.user_id)
        .having(func.count(UserRating.id) >= 5)
    )
    eligible_user_ids = [row[0] for row in result.all()]

    eligible_count = len(eligible_user_ids)
    with_embedding_count = sum(1 for uid in eligible_user_ids if rec.has_user_embedding(uid))
    coverage_ratio = (with_embedding_count / eligible_count) if eligible_count else 0.0

    metrics.ncf_embedding_coverage_ratio.set(coverage_ratio)

    return {
        "eligible_users": eligible_count,
        "users_with_embedding": with_embedding_count,
        "coverage_ratio": round(coverage_ratio, 4),
    }


@router.get("/{user_id}", response_model=RecommendationResponse)
async def get_recommendations_by_user_id(
    user_id: int,
    top_k: int = Query(10, ge=1, le=100, description="추천 영화 개수"),
    apply_mmr: bool = Query(True, description="MMR 다양성 보장 적용 여부"),
    current_user: User = Depends(rate_limit_by_user("recommendations", limit=60, window_seconds=60)),
    db: AsyncSession = Depends(get_db)
):
    """
    특정 사용자의 맞춤 추천 조회 (관리자 전용 - 본인이 아닌 임의 user_id 조회 시)

    GET /recommendations와 동일한 전략 선택/캐싱 로직을 공유함 (같은 user_id라면
    누가 조회하든 동일한 결과를 반환함).

    - **user_id**: 서비스 사용자 ID
    - **top_k**: 추천할 영화 개수 (기본 10개)
    - **apply_mmr**: MMR 다양성 보정 적용 여부 (default True)
    """

    # 관리자만 임의의 user_id를 조회할 수 있음 (그 외에는 본인 것만 허용)
    if current_user.role != "admin" and current_user.id != user_id:
        raise HTTPException(status_code=403, detail="다른 사용자의 추천을 조회할 권한이 없습니다")

    # 관리자가 "다른" 사용자를 조회하는 경우, 그 사용자는 실제로 화면에서 본 적이
    # 없으므로 노출 기록을 남기지 않음 (본인이 이 엔드포인트로 자기 걸 보는 경우는
    # 정상적으로 기록함)
    return await _get_or_generate_recommendations(
        db, user_id, top_k, apply_mmr, track_impressions=(current_user.id == user_id)
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict_ratings(
    request: PredictionRequest,
    current_user: User = Depends(rate_limit_by_user("predict", limit=30, window_seconds=60))
):
    """
    특정 영화들에 대한 평점 예측 (관리자 전용 - 임의 user_id 조회)

    - **user_id**: 서비스 사용자 ID
    - **movie_ids**: 예측할 영화 ID 목록 (최대 100개)
    """

    # 관리자만 임의의 user_id를 조회할 수 있음 (그 외에는 본인 것만 허용)
    if current_user.role != "admin" and current_user.id != request.user_id:
        raise HTTPException(status_code=403, detail="다른 사용자의 예측 결과를 조회할 권한이 없습니다")

    rec = get_recommender()
    predictions = rec.predict(request.user_id, request.movie_ids)
    
    return PredictionResponse(
        user_id=request.user_id,
        predictions=[
            PredictionItem(
                movie_id=mid,
                predicted_rating=round(rating if is_valid_rating(rating) else rec.global_mean, 2)
            )
            for mid, rating in predictions.items()
        ]
    )
