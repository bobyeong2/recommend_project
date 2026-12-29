# 📋 Updates & Changelog

Bob Movie Recommendation 프로젝트의 업데이트 내역입니다.
---

## v2.5.0 (2026-12-29)

코드 리뷰 보고서의 "개선하면 좋은 항목" 10개를 8개 작업 단위로 나누어 처리. Claude와 Codex(MCP 연동)가
분업하고, 매 단계 실제 MySQL/Redis 컨테이너 + 배포와 동일한 이미지로 검증함.

### 📦 의존성 관리를 pipenv/pip에서 uv로 전환
- `Pipfile`, `Pipfile.lock`, `requirements.txt` → `pyproject.toml` + `uv.lock`로 통합
- 두 파일이 서로 다른 버전을 요구하던 충돌 해결
  - `numpy<2` vs `numpy==2.1.3` → torch 2.1.0과의 ABI 호환성 때문에 `numpy<2`로 통일
  - `bcrypt==4.0.1` vs `bcrypt==4.2.1` → passlib 1.7.4 호환 문제로 `4.0.1`로 통일
- 미사용 의존성 제거 (`asyncmy`, `scikit-learn`, `torchaudio`, `python-multipart`), 누락 의존성 추가 (`tqdm`, `psutil`)
- GitHub Actions, Jenkinsfile, Dockerfile을 전부 uv 기반으로 전환
- **검증 중 발견한 버그**: `sqlalchemy==2.0.36` + `aiomysql` + `pymysql>=1.2` 조합에서 `pool_pre_ping`이
  모든 DB 쓰기 요청을 500으로 만드는 버그 발견 → `pymysql<1.2`로 고정해 해결

### 🤖 추천 모델 정확성 개선
- `predictor.py`가 RMSE(오차 지표)를 평균 평점처럼 fallback 값으로 쓰던 버그 수정
  - 실제 학습 데이터의 평균 평점(`rating_mean`)을 체크포인트에 저장/사용하도록 변경
- 배치 크기 1일 때 `squeeze()`가 스칼라로 축소되어 크래시 나던 버그 수정 (`squeeze(-1)`)
- 평점 5개를 채우는 순간, 아직 NCF 임베딩이 없는 사용자가 "하이브리드"로 분류되어
  오히려 개인화를 잃던 문제 수정 (평점 개수뿐 아니라 임베딩 보유 여부도 함께 확인)
- `GET /recommendations`(본인)와 `GET /recommendations/{user_id}`(관리자) 두 엔드포인트가
  서로 다른 로직을 쓰던 것을 공통 함수로 통합 (동일 결과 보장)
- "협업 필터링 점수"로 불리던 함수가 실제로는 비개인화 평균 평점이었음을 반영해 `get_movie_average_scores`로 개명

### 🔐 인증/세션 보안 강화
- JWT에 `jti`(토큰 고유 ID) 추가
- 로그아웃/토큰 리프레시가 Redis 블랙리스트를 실제로 호출하지 않아 무효화가 안 되던 문제 수정
- 리프레시 토큰 재사용(replay) 공격 방지: `SET NX` 기반 원자적 1회 소비 처리
- Redis 장애 시 "무효화에 실패했는데 성공했다고 응답"하지 않도록 로그아웃/리프레시는 fail-closed로 전환
  (추천 캐시 읽기 등 비핵심 경로는 기존처럼 fail-open 유지)

### ⚡ 성능 및 안정성 개선
- `movie_stats` 갱신 BackgroundTask가 매 호출마다 새 asyncio 이벤트 루프를 만들던 비효율 제거
- 추천 결과 캐시를 "버전 카운터" 방식으로 전환 (`rec_version:{user_id}`)
  - 평점 변경 시 캐시 키를 일일이 SCAN해서 지우던 방식 제거
  - 추천 계산 도중 평점이 바뀌어도 stale 결과가 최신인 척 캐싱되는 레이스 컨디션 해결
- Rate Limiting 도입 (Redis 기반, 장애 시 fail-open)
  - 로그인/회원가입/리프레시: IP 기준
  - 추천 조회/평점 예측: 인증된 사용자 기준

### 🏥 헬스체크 및 배포 안정성
- `/health`(liveness, 프로세스 생존만 확인)와 `/ready`(DB `SELECT 1` + Redis `PING` + 모델 로드 상태 확인,
  실패 시 503) 엔드포인트 분리
- Docker 컨테이너를 non-root 유저로 실행하도록 변경
- `.dockerignore` 추가 (없어서 `.git` 등 불필요한 파일이 빌드 컨텍스트로 수 GB 단위 전송되던 문제 해결)
- `docker-compose.yml`에 app/mysql/redis 헬스체크 추가

### 🧹 코드 품질 개선
- 비밀번호 정책을 bcrypt의 72바이트 제한에 맞게 재정비 (초과 시 조용히 잘리는 대신 명확한 에러 반환)
- Pydantic v1 스타일(`@validator`, `class Config`)을 v2 스타일(`@field_validator`, `ConfigDict`)로 전면 마이그레이션
- DATE 컬럼 기본값으로 `func.now()`(DATETIME 반환)를 쓰던 것을 `func.current_date()`로 수정
  (MySQL 8.0 기본 strict mode에서 테이블 생성 자체가 실패하던 문제)

### 🧪 테스트
- 기존 3개 → 16개 테스트로 확장: 토큰 로테이션/재사용 방지, 로그아웃, rate limit, movie_stats 갱신,
  predictor 엣지케이스(RMSE/squeeze 회귀 테스트), 추천 엔드포인트 통합 일관성 등

**신규 파일:**
- `pyproject.toml`, `uv.lock`, `.dockerignore`
- `app/core/rate_limit.py`
- `tests/test_predictor.py`, `tests/test_movie_stats.py`, `tests/test_auth_token_lifecycle.py`,
  `tests/test_rate_limit.py`, `tests/test_recommendations_consolidation.py`

**삭제된 파일:**
- `Pipfile`, `Pipfile.lock`, `requirements.txt`

**변경된 파일:**
- `app/ml/inference/predictor.py`, `app/ml/models/ncf.py`
- `app/scripts/train_final_model.py`, `app/scripts/retrain_with_service_users.py`
- `app/services/movie_stats_updater.py`, `app/api/v1/endpoints/ratings.py`
- `app/api/v1/endpoints/auth.py`, `app/api/dependencies.py`, `app/core/security.py`, `app/core/redis_client.py`
- `app/api/v1/endpoints/recommendations.py`, `app/schemas/recommendation.py`
- `app/main.py`, `docker-compose.yml`, `Dockerfile`
- `app/schemas/user.py`, `app/schemas/rating.py`, `app/schemas/movie.py`
- `app/models/user.py`, `app/models/movie.py`, `app/models/user_rating.py`, `app/models/training.py`
- `app/core/config.py`, `.github/workflows/ci.yml`, `Jenkinsfile`, `tests/conftest.py`

## v2.4.0 (2026-12-29)

코드 리뷰 보고서의 "긴급히 고쳐야 할 사항" 10개를 전부 수정. Claude와 Codex(MCP 연동)가 분업했고,
각 수정사항은 실제 MySQL/Redis 환경에서 재현 → 수정 → 검증하는 방식으로 진행함.

### 🔒 보안 취약점 긴급 수정
1. **인증 누락 엔드포인트 수정**
   - `GET /recommendations/{user_id}`, `POST /recommendations/predict`에 인증이 전혀 없어 누구나
     타인의 추천/평점 예측 결과를 조회할 수 있던 문제 수정
   - 관리자 또는 본인만 조회 가능하도록 권한 검사 추가
2. **SECRET_KEY 검증 강화**
   - 빈 값/공백 문자열로도 기동되던 문제 수정 (최소 32자 이상 필수화)
3. **docker-compose.yml 민감정보 제거**
   - MySQL/Redis/Grafana 비밀번호가 평문으로 커밋되어 있던 것을 필수 환경변수로 전환
   - `.env.example` 추가, MySQL/Redis 포트를 `127.0.0.1`에만 바인딩, Redis `requirepass` 적용

### 🐛 버그 수정
4. `movie_stats` 갱신 SQL의 컬럼명 오타 수정 (`movie`→`movie_id`, `update_at`→`updated_at`)
   - 평점이 바뀌어도 "인기 영화" 통계가 갱신되지 않던 버그. 평점이 전부 삭제된 영화의 edge case도 처리
5. 영화 데이터가 없을 때 404 대신 500 에러가 나던 버그 수정 (`return` → `raise HTTPException`)
6. Redis 추천 캐시가 `top_k`/`apply_mmr` 파라미터를 무시하고 이전 요청 결과를 그대로 반환하던 버그 수정

### 🛠 CI/CD 및 데이터베이스 인프라
7. Jenkins 배포 파이프라인의 테스트 단계가 실제로는 테스트를 실행하지 않던 문제 수정
8. Alembic에 베이스라인 마이그레이션이 없어 신규(빈) DB를 처음부터 구축할 수 없던 문제 수정
   - 기존 마이그레이션 2개가 동일한 ALTER 작업을 중복으로 포함하고 있던 문제도 함께 수정
   - alembic.ini에 하드코딩되어 있던 DB 접속정보 제거 (`.env`에서 읽도록 변경)

### 🤖 모델 정확성 수정
9. 로그아웃이 토큰을 실제로 무효화하지 않던 문제 수정 (Redis 블랙리스트 연동)
10. 신규 서비스 유저가 학습 데이터(training) 유저와 ID가 우연히 겹치면 그 유저의 임베딩을
    물려받아 엉뚱한 추천을 받던 문제 수정

**신규 파일:**
- `.env.example`
- `alembic/versions/6ec4388c092f_baseline_schema.py`

**변경된 파일:**
- `app/api/v1/endpoints/recommendations.py`, `app/schemas/recommendation.py`
- `app/core/config.py`, `app/core/redis_client.py`
- `docker-compose.yml`, `Jenkinsfile`, `alembic.ini`, `alembic/env.py`
- `alembic/versions/13eeb811d049_add_user_ratings_table.py`, `alembic/versions/cd41a7849b57_add_movie_stats_table.py`
- `app/api/v1/endpoints/auth.py`, `app/api/dependencies.py`
- `app/ml/inference/predictor.py`, `app/services/movie_stats_updater.py`

## v2.3.0 (2026-03-25)

### ✨ 새로운 기능

#### 1. 구조화된 로깅 및 요청 모니터링 (#29)
- **중앙 로깅 시스템 구축**
  - 콘솔: 가독성 텍스트 포맷
  - 파일: JSON 구조화 포맷 (`logs/app.log`, `logs/error.log`)
  - 로그 로테이션 (10MB, 5개 보관)
  - SQLAlchemy verbose 쿼리 로그 억제
- **요청/응답 자동 로깅 미들웨어**
  - 모든 API 호출의 메서드, 경로, 상태코드, 응답시간 자동 기록
  - 1초 이상 소요 요청 SLOW WARNING 자동 감지
  - health check 경로 자동 스킵

**신규 파일:**
- `app/core/logging_config.py`
- `app/middleware/request_logging.py`
- `app/middleware/__init__.py`

**변경된 파일:**
- `app/main.py` (print → logger, 미들웨어 등록)
- `app/ml/inference/predictor.py` (print → logger)

#### 2. Prometheus 메트릭 및 Grafana 모니터링 대시보드 (#31)
- **Prometheus 메트릭 엔드포인트** (`/metrics`)
  - 추천 전략별 요청 카운터 + latency 히스토그램
  - Redis 캐시 히트/미스 카운터
  - 평점 CRUD 오퍼레이션 카운터
  - NCF 모델 추론 latency 히스토그램
- **Grafana 대시보드 자동 provisioning**
  - 추천 API 요청 수 (전략별)
  - 추천 생성 응답 시간 (p50/p95/p99)
  - Redis 캐시 히트율 게이지
  - 평점 CRUD 오퍼레이션 현황
- **Docker Compose 모니터링 스택 추가**
  - Prometheus (포트 9090)
  - Grafana (포트 3000, admin/bobgrafana)

**신규 파일:**
- `app/core/metrics.py`
- `monitoring/prometheus.yml`
- `monitoring/grafana/provisioning/datasources/datasources.yml`
- `monitoring/grafana/provisioning/dashboards/dashboards_provision.yml`
- `monitoring/grafana/dashboards/bob_dashboard.json`

**변경된 파일:**
- `app/main.py` (`/metrics` 엔드포인트)
- `app/core/redis_client.py` (캐시 카운터)
- `app/api/v1/endpoints/recommendations.py` (전략 카운터, latency)
- `app/api/v1/endpoints/ratings.py` (CRUD 카운터)
- `docker-compose.yml` (prometheus, grafana 서비스 추가)
- `requirements.txt` (prometheus-client)

## v2.2.0 (2026-03-24)

### ✨ 새로운 기능

#### 1. 추천 다양성 및 설명성 개선 (#27)
- **MMR(Maximal Marginal Relevance) 다양성 보정**
  - Jaccard 유사도 기반 장르 다양성 알고리즘
  - lambda_param=0.7 (관련성 70%, 다양성 30%)
  - `apply_mmr` 파라미터로 On/Off 제어 가능
  
- **추천 이유 표시**
  - 전략별 추천 근거 메시지 제공
    - popular: "많은 사용자가 높게 평가한 인기 영화"
    - content_based: "좋아하신 영화와 유사한 장르"
    - hybrid: "개인의 평점 패턴 기반 개인화 추천"
  
- **API 스키마 확장**
  - `RecommendationResponse`: `strategy` 필드 추가
  - `RecommendationItem`: `reason`, `genres` 필드 추가

**변경된 파일:**
- `app/schemas/recommendation.py`
- `app/ml/inference/predictor.py` (apply_mmr_diversity 메서드)
- `app/api/v1/endpoints/recommendations.py`
- `tests/test_hybrid_recommendations.py`

#### 2. NCF Incremental Retraining + 추천 API 성능 최적화 (#24)

**2-1. Incremental Retraining 파이프라인**
- 서비스 유저를 NCF 모델에 포함하는 재학습 파이프라인 구축
- Warm start 방식: 기존 가중치 복사, 신규 유저만 초기화
- user_embedding 확장: [146,340, 64] → [146,345, 64]
- `service_user_mapping` 지원으로 서비스 유저 NCF 추론 가능
- **성과**: RMSE 1.3858 → 1.2771 개선

**신규 파일:**
- `scripts/retrain_with_service_users.py`
- `app/ml/inference/predictor.py` (service_user_mapping 지원)

**2-2. 추천 API 성능 최적화**
- `movie_stats` 사전 집계 테이블 도입 (Alembic 마이그레이션)
- training_ratings 79M행 실시간 GROUP BY 제거
- 평점 변경 시 BackgroundTask로 movie_stats 실시간 갱신
- **성과**: 추천 API 응답 시간 **~7분 → 밀리초** (약 42,000배 개선)

**신규 파일:**
- `app/models/movie_stats.py`
- `app/services/movie_stats_updater.py`
- `scripts/generate_movie_stats.py`
- Alembic migration: `add_movie_stats_table`

**변경된 파일:**
- `app/api/v1/endpoints/recommendations.py` (movie_stats 조회)
- `app/api/v1/endpoints/ratings.py` (BackgroundTask 추가)

### v2.1.0 (2026-03-22)

#### 🎯 하이브리드 추천 시스템 구현
- **지능형 전략 선택**: 사용자 평점 개수에 따라 최적 추천 방식 자동 선택
  - 평점 0개: 인기 영화 추천 (평균 평점 기반)
  - 평점 1~4개: 콘텐츠 기반 필터링 (장르 유사도)
  - 평점 5개+: 하이브리드 (NCF 70% + CF 30%)
- **협업 필터링 통합**: 코사인 유사도 기반 사용자-사용자 협업 필터링
- **성능 최적화**: Redis 캐싱으로 추천 결과 캐시 (TTL: 1시간)

#### 🧪 테스트 인프라 개선
- **pytest 환경 구축**: 추천 전략별 통합 테스트 3개 작성
- **비동기 격리 설정**: conftest.py로 SQLAlchemy async engine 격리
  - Event loop 충돌 문제 해결
  - `@pytest_asyncio.fixture(autouse=True)` 패턴 적용
  - `asyncio_mode=auto` 설정
- **테스트 커버리지**: 하이브리드 추천 시스템 전 전략 검증


### v2.0.0 (2025-03-20)

#### ⚡ 성능 개선
- **Redis 캐싱 시스템 도입**: 추천 API 응답 속도 **29배 향상**
  - 첫 요청: 321ms (모델 계산)
  - 캐시 히트: 11ms
- 평점 변경 시 자동 캐시 무효화
- JWT Refresh Token 블랙리스트 구현

#### 🎯 주요 기능 추가
- 영화 상세 조회 API (`GET /api/v1/movies/{id}`)
- Redis 기반 캐싱 시스템 (TTL: 1시간)

#### 📚 개발 환경 개선
- GitHub 템플릿 추가 (PR/Issue)
- CONTRIBUTING.md 가이드 작성
- docker-compose.yml 정리

### v1.5.0 (2025-02-25)

#### 🎯 주요 기능 추가
**1. 평점 시스템 완성**
- 평점 등록 (POST /api/v1/ratings)
- 평점 목록 조회 (GET /api/v1/ratings)
- 특정 영화 평점 조회 (GET /api/v1/ratings/movie/{id})
- 평점 수정 (PUT /api/v1/ratings/{id})
- 평점 삭제 (DELETE /api/v1/ratings/{id})
- 평점 통계 (GET /api/v1/ratings/stats/summary)

**2. 인증 시스템 구현**
- JWT 기반 인증 (Access Token + Refresh Token)
- 회원가입 (POST /api/v1/auth/register)
- 로그인 (POST /api/v1/auth/login)
- 토큰 갱신 (POST /api/v1/auth/refresh)
- 로그아웃 (POST /api/v1/auth/logout)

**3. 데이터베이스 설계**
- users 테이블 (서비스 사용자)
- user_ratings 테이블 (사용자 평점)
- movies 테이블 (영화 정보)
- training_users, training_ratings 테이블 (학습 데이터)

#### 🛠 인프라 구축
- Docker Compose 환경 구성
  - MySQL 8.0 (포트 13306)
  - Redis 7 (포트 6379)
- Alembic 마이그레이션 설정

### v1.0.0 (2025-01-23)

#### 🎯 ML 모델 개발
**1. NCF 모델 학습**
- Neural Collaborative Filtering 구현 (PyTorch)
- 하이퍼파라미터 최적화
  - Embedding Dimension: 32
  - Hidden Layers: [64, 32, 16]
  - Dropout: 0.1
  - Learning Rate: 0.001
- GPU 가속 학습 (Mixed Precision)
- 모델 저장 (best_ncf_model.pth)

**2. 데이터 임포트 파이프라인**
- 영화 데이터 임포트 (20,000+ 편)
- 학습용 사용자 데이터 임포트 (140,000+ 명)
- 평점 데이터 임포트 (79,000,000+ 건)
- 데이터 검증 스크립트

**3. 추천 로직 구현**
- app/ml/inference/predictor.py: MovieRecommender 클래스
- 기본 NCF 예측 로직
- 학습 데이터 기반 추천

### v0.1.0 (2025-01-22)

#### 🎯 프로젝트 초기 설정
**1. 프로젝트 구조 설계**
- FastAPI 프로젝트 구조 설계
- SQLAlchemy 비동기 ORM 설정
- Pydantic 스키마 정의

**2. 개발 환경 구축**
- Python 3.11 가상환경 설정
- requirements.txt 작성
- Git 저장소 초기화

**3. 학습 데이터 수집**
- 기존에 사용헀던 네이버, 다음, 왓챠 크롤링 데이터 확보
- CSV 파일 정제 및 저장
