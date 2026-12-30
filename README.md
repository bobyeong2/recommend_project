# 🎬 Bob Movie Recommendation

Neural Collaborative Filtering 기반 영화 추천 서비스

> 7,900만+ 평점 데이터로 학습된 딥러닝 모델을 활용한 개인화 추천 API

---

## 💡 프로젝트 소개

2019년 팀 프로젝트로 개발했던 영화 추천 시스템을 최신 기술 스택으로 완전히 재구성한 프로젝트입니다.

### 왜 만들었나?
- 과거 프로젝트를 최신 기술로 리뉴얼하는 경험
- 딥러닝 기반 추천 시스템 구현 학습
- FastAPI, Docker, Redis 등 현대적인 백엔드 기술 스택 적용

### 주요 개선사항
- **추천 알고리즘**: CBF + CF → **NCF (딥러닝) + 하이브리드**
- **백엔드**: Flask → **FastAPI** (비동기 처리)
- **인프라**: Docker 컨테이너 기반 환경
- **데이터베이스**: MySQL 8.0 + Redis 캐싱

---

## 🛠 기술 스택

**Backend**
- FastAPI (비동기 웹 프레임워크)
- MySQL 8.0 + Redis 7
- SQLAlchemy (Async ORM)
- JWT 인증

**Machine Learning**
- PyTorch (NCF 모델)
- 하이브리드 추천 (NCF + 협업 필터링 + 콘텐츠 기반)

**DevOps**
- Docker, Docker Compose
- Alembic (DB 마이그레이션)

**Testing**
- pytest + pytest-asyncio
- httpx (async HTTP client)

---

## 🚀 빠른 시작

### 1. 사전 준비
- Docker & Docker Compose
- (선택) 코드를 컨테이너 밖에서 직접 실행/디버깅하려면 Python 3.11+와 [uv](https://docs.astral.sh/uv/getting-started/installation/)

### 2. 프로젝트 클론
```bash
git clone https://github.com/bobyeong2/recommend_project.git
cd recommend_project
```

### 3. 환경 변수 설정
```bash
cp .env.example .env
```
`.env`를 열어 아래 값을 실제 값으로 채웁니다 (전부 필수 - 비어있으면 `docker compose up` 시점에 바로 에러 납니다):
```env
SECRET_KEY=              # 최소 32자 이상의 무작위 문자열
MYSQL_ROOT_PASSWORD=
MYSQL_DATABASE=bob_movie_db
MYSQL_USER=bob_user
MYSQL_PASSWORD=
REDIS_PASSWORD=
GRAFANA_ADMIN_PASSWORD=
```

### 4. 추천 모델 파일 (선택)
용량 문제로 학습된 모델 파일(`models/best_ncf_model.pth`)은 git 저장소에 포함되어 있지 않습니다.
- 모델 파일을 가지고 있다면 `models/best_ncf_model.pth` 경로에 두세요.
- 없다면 `.env`에 `SKIP_MODEL_LOAD=true`를 추가하세요. 추천(`/api/v1/recommendations`)을 제외한 나머지 API는 정상 동작합니다.

### 5. Docker로 실행
```bash
docker compose up -d --build
```
`app`(FastAPI, 코드 변경 시 자동 reload), `mysql`, `redis`, `prometheus`, `grafana`가 함께 기동됩니다.

최초 실행이거나 스키마가 바뀌었다면 마이그레이션을 적용하세요:
```bash
docker compose exec app alembic upgrade head
```

### 6. 정상 기동 확인
```bash
curl http://localhost:8000/health   # 프로세스 생존 여부
curl http://localhost:8000/ready    # DB/Redis 연결 + 모델 로드까지 확인
```

### 7. API 문서 확인
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 📚 주요 기능

### API 엔드포인트
```
인증:     POST /api/v1/auth/register, /login, /refresh, /logout
          POST /api/v1/auth/password-reset/request, /confirm
          POST /api/v1/auth/email-verify/request, /confirm
사용자:   GET/PUT /api/v1/users/me
영화:     GET /api/v1/movies, /movies/{id}, /movies/search (장르/연도 필터 + 정렬)
          GET /api/v1/movies/genres, /movies/onboarding, /movies/{id}/similar
평점:     POST/GET/PUT/DELETE /api/v1/ratings
추천:     GET /api/v1/recommendations, /recommendations/embedding-coverage
          POST/GET/DELETE /api/v1/recommendations/not-interested
트렌딩:   GET /api/v1/trending
```

### 지능형 추천 전략 🎯
사용자의 평점 개수에 따라 최적의 추천 전략을 자동 선택:

- **평점 0개**: 인기 영화 추천 (평균 평점 기반)
- **평점 1~4개**: 콘텐츠 기반 필터링 (장르 유사도)
- **평점 5개 이상**: 하이브리드 추천
  - NCF 딥러닝 예측 (70%)
  - 협업 필터링 (30%)
  - 최종 가중 평균으로 추천

---

## 📁 프로젝트 구조
```
recommend_project/
├── app/
│   ├── api/v1/endpoints/      # API 엔드포인트
│   ├── core/                  # 설정, DB, 인증, Redis
│   ├── ml/                    # NCF 모델, 추천 로직
│   ├── models/                # SQLAlchemy 모델
│   ├── schemas/               # Pydantic 스키마
│   └── main.py
├── tests/                     # pytest 테스트
│   ├── conftest.py           # pytest 설정 (async engine 격리)
│   └── test_hybrid_recommendations.py
├── data/                      # 학습 데이터
├── models/                    # 학습된 모델 (.pth)
├── alembic/                   # DB 마이그레이션
├── docker-compose.yml
├── pytest.ini                 # pytest 설정
├── pyproject.toml              # 의존성 정의 (uv)
└── uv.lock                     # 잠금 파일 (uv)
```

---

## 🧠 추천 알고리즘

**Neural Collaborative Filtering (NCF)**
- Embedding Dimension: 64
- Hidden Layers: [256, 128, 64]
- Dropout: 0.1
- Optimizer: Adam (LR: 0.001)
- RMSE: 1.2771 (서비스 유저 포함 재학습 후)

**하이브리드 전략**
```python
# 평점 5개 이상 사용자 (실제 NCF 임베딩을 보유한 경우)
final_score = (NCF_prediction × 0.7) + (avg_rating_score × 0.3)

# avg_rating_score: movie_stats에 사전 집계된 영화별 평균 평점
# (사용자마다 달라지는 협업 필터링이 아니라, 비개인화 보정 신호로 사용함)
```

---

## 🧪 테스트
```bash
# 전체 테스트 실행
pytest

# 특정 테스트 실행
pytest tests/test_hybrid_recommendations.py -v

# 커버리지 확인
pytest --cov=app tests/
```

**테스트 커버리지**
- 추천 전략별 통합 테스트 (인기/CBF/Hybrid)
- 비동기 DB 세션 격리 (conftest.py)
- Event loop 충돌 해결

---

## 🔧 개발 명령어
```bash
# 컨테이너 관리
docker compose up -d         # 시작
docker compose down          # 종료
docker compose logs -f app   # 로그 확인

# 마이그레이션 (컨테이너 안에서 실행 - app 컨테이너의 DATABASE_URL을 그대로 씀)
docker compose exec app alembic revision --autogenerate -m "description"
docker compose exec app alembic upgrade head

# 테스트
docker compose exec app pytest tests/ -v
```

---

## 📋 업데이트 내역

최신 업데이트 내역은 [UPDATE.md](./UPDATE.md)를 참고하세요.

**Current Version**: v2.6.0

## 📊 데이터셋

| 구분 | 개수 |
|------|------|
| 영화 | 20,228편 |
| 학습용 사용자 | 146,340명 |
| 평점 데이터 | 79,201,585건 |

**출처**: 네이버, 다음, 왓챠

---

## 📝 라이선스

MIT License

---

## 👨‍💻 개발자

**Bang Bobyeong**
- GitHub: [@bobyeong2](https://github.com/bobyeong2)
- Email: a01025494880@gmail.com

---

## 🙏 감사의 말

- 2019년 팀 프로젝트 팀원들
- 네이버, 다음, 왓챠 영화 데이터

---
