# app/models/movie_review.py

from sqlalchemy import Column, Integer, String, Text, Float, DateTime, ForeignKey, UniqueConstraint
from sqlalchemy.sql import func
from app.core.database import Base


class MovieReview(Base):
    """
    외부 출처(TMDB 등)에서 수집한 영화 리뷰. 자체 서비스 사용자 리뷰가 아님 - 제3자가
    작성한 콘텐츠이므로 source/external_review_id를 남겨 출처를 항상 추적 가능하게 함.
    """

    __tablename__ = "movie_reviews"

    id = Column(Integer, primary_key=True, autoincrement=True)
    movie_id = Column(Integer, ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True)

    source = Column(String(20), nullable=False)  # 예: "tmdb"
    external_review_id = Column(String(100), nullable=False)
    author = Column(String(200), nullable=True)
    content = Column(Text, nullable=True)
    rating = Column(Float, nullable=True)  # 리뷰 작성자가 매긴 평점 (있는 경우만)
    language = Column(String(10), nullable=True)  # 요청한 language 파라미터 값 그대로 저장 (실제 작성 언어 아님)

    created_at = Column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("source", "external_review_id", name="unique_source_external_review_id"),
    )
