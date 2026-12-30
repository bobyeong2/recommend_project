# app/models/watchlist.py

from sqlalchemy import Column, Integer, ForeignKey, Date, UniqueConstraint
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

from app.core.database import Base


class Watchlist(Base):
    """사용자가 찜(저장)한 영화"""
    __tablename__ = "watchlists"

    id = Column(Integer, primary_key=True, autoincrement=True)

    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    movie_id = Column(Integer, ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True)

    # DATE 컬럼은 func.now()(DATETIME)가 아닌 func.current_date()를 써야 MySQL strict
    # mode에서 안전함 (UserRating/Movie와 동일한 컨벤션)
    created_at = Column(Date, server_default=func.current_date())

    user = relationship("User", backref="watchlist_items")
    movie = relationship("Movie", backref="watchlisted_by")

    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", name="unique_user_movie_watchlist"),
    )
