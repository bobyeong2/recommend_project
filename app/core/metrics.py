"""
Prometheus 메트릭을 정의하는 공간

사용법: 
    from app.core.metrics import metrics
    
    metrics.recommendation_latency.observe(0.123)
    metrics.cache_hits.inc()
    
"""

from prometheus_client import Counter, Histogram, Gauge, Info

class AppMetrics:
    """
    앱 전체 메트릭을 관리하는 클래스
    """
    
    def __init__(self):
        self.ready = Gauge("bob_ready", "Whether /ready would return 200")
        self.http_requests = Counter(
            "bob_http_requests_total", "HTTP responses excluding probes and metrics",
            ["endpoint", "status"],
        )
        # Give burst errors a zero baseline before the first failed request.
        for endpoint in ("login", "other"):
            for status in ("500", "502", "503", "504", "401", "403"):
                self.http_requests.labels(endpoint, status)

        #추천 API
        self.recommendation_requests = Counter(
            "recommendation_requests_total",
            "TOtal recommedation API requests",
            ["strategy"] # popular, content based, hybrid
        )
        
        self.recommendation_latency = Histogram(
            "recommendation_latency_seconds",
            "Recommendation generation latency",
            ["strategy"],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
        )

        # 평점 5개 이상이라 하이브리드 자격은 되지만, 아직 재학습 전이라 실제
        # NCF 임베딩이 없어서 콘텐츠 기반으로 폴백한 횟수. rating_count<=4인
        # "정상적인" 콘텐츠 기반 추천과 구분하기 위해 별도로 셈 - 이 값이 꾸준히
        # 높으면 재학습 주기가 사용자 증가 속도를 못 따라가고 있다는 신호.
        # recommendation_requests_total과 마찬가지로 캐시 히트 시에는 전략을
        # 다시 계산하지 않으므로 "새로 생성된" 요청에 대해서만 집계됨
        self.embedding_fallback_total = Counter(
            "embedding_fallback_total",
            "Hybrid-eligible users served content_based because their NCF embedding is missing "
            "(needs retrain) - counted on generation only, not cache hits"
        )

        # 추천이 실제로 노출된 횟수(분모) - recommendation_conversions_total과
        # 함께 보면 strategy별 전환율(conversions/impressions)을 계산할 수 있음.
        # recommendation_requests_total과 달리 캐시 히트 시에도 매번 증가함
        # (사용자가 실제로 화면에서 "본" 횟수 기준)
        self.recommendation_impressions = Counter(
            "recommendation_impressions_total",
            "Individual movie recommendations actually served to a user (cache hits included)",
            ["strategy"]
        )

        # 추천으로 보여준 영화를 사용자가 실제로 평가했는지 (참여도/전환 측정).
        # 주의: 전략마다 서로 다른 사용자군에게 노출되므로(신규=popular,
        # 평점 5개 미만=content_based 등) 전략 간 단순 비교는 선택 편향이 있음 -
        # 같은 전략 내에서의 추세를 보거나, 동등 조건 실험으로 보완할 것
        self.recommendation_conversions = Counter(
            "recommendation_conversions_total",
            "Ratings submitted for a movie that was recently shown as a recommendation",
            ["strategy"]
        )

        # Redis 캐시
        self.cache_hits = Counter(
            "redis_cache_hits_total",
            "Total Redis cache hits"
        )
        
        self.cache_misses = Counter(
            "redis_cache_misses_total",
            "Total Redis cache misses"
        )
        
        # Model Predict
        self.model_inference_latency = Histogram(
            "model_inference_latency_seconds",
            "NCF model inference latency",
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
        )
        
        # 평점
        self.rating_operations = Counter(
            "rating_operations_total",
            "Total rating operations",
            ["operation"] # create, update, delete
        )
        
        # active user
        self.active_users = Gauge(
            "active_users_current",
            "Currently active users (approximate)"
        )

        # 하이브리드 자격(평점 5개 이상)이 있는 사용자 중 실제 NCF 임베딩을 보유한
        # 비율. GET /recommendations/embedding-coverage를 조회할 때마다 갱신됨
        # (상시 계산되는 값이 아니라 조회 시점 스냅샷)
        self.ncf_embedding_coverage_ratio = Gauge(
            "ncf_embedding_coverage_ratio",
            "Fraction of hybrid-eligible users (5+ ratings) who have a trained NCF embedding"
        )
        
        # 앱 정보
        self.app_info = Info(
            "Bob_movie_app",
            "Application infomation"
        )
        
        self.app_info.info({
            "version": "2.2.0",
            "model": "NCF",
            "framework": "FastAPI"
        })
        
        
metrics = AppMetrics()
