from pydantic import BaseModel
from typing import Optional


class TrendingItem(BaseModel):
    """
    TMDB 트렌딩 영화 1건. TMDB 자체 데이터를 그대로 노출하되, 우리 DB에
    매칭된 영화가 있으면 movie_id를 함께 내려줘서 프론트엔드가 상세 페이지로
    연결할 수 있게 함 (매칭 안 되면 movie_id는 None - TMDB 카드만 보여줌).
    """

    tmdb_id: int
    title: str
    original_title: Optional[str] = None
    overview: Optional[str] = None
    poster_path: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None
    popularity: Optional[float] = None

    # 우리 DB와의 매칭 결과 (없으면 TMDB 전용 카드로만 노출)
    movie_id: Optional[int] = None


class TrendingResponse(BaseModel):
    time_window: str  # "day" | "week"
    items: list[TrendingItem]
    attribution: str = "This product uses the TMDB API but is not endorsed or certified by TMDB."
