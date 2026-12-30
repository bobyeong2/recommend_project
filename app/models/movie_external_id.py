# app/models/movie_external_id.py

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, UniqueConstraint
from sqlalchemy.sql import func
from app.core.database import Base


class MovieExternalId(Base):
    """
    외부 영화 데이터 출처(TMDB, IMDb, KOBIS 등)와 movies.id를 연결하는 매핑 테이블.

    movie_code(기존 CSV 코드)에 TMDB ID를 직접 섞어 쓰지 않는 이유: 서로 다른 출처가
    발급한 숫자 ID가 우연히 같은 값일 수 있어, 둘을 같은 컬럼에 두면 출처를 구분할
    방법이 없어짐. provider별로 행을 따로 두면 영화 하나에 여러 출처 ID를 동시에
    연결할 수 있고, 나중에 KOBIS/KMDb 등을 추가해도 movies 테이블은 안 건드려도 됨.
    """

    __tablename__ = "movie_external_ids"

    id = Column(Integer, primary_key=True, autoincrement=True)
    movie_id = Column(Integer, ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True)

    provider = Column(String(20), nullable=False)  # 예: "tmdb", "imdb", "kobis"
    external_id = Column(String(50), nullable=False)

    # 제목/개봉연도/감독 등으로 자동 매칭한 경우의 근거 기록 (수동 매칭이면 NULL)
    match_method = Column(String(30), nullable=True)  # 예: "title_year_director", "manual"
    match_confidence = Column(Float, nullable=True)  # 0~100

    created_at = Column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("provider", "external_id", name="unique_provider_external_id"),
    )
