from pydantic import BaseModel
from typing import Optional, List
from datetime import date


class WatchlistItem(BaseModel):
    movie_id: int
    title: str
    poster_path: Optional[str] = None
    genres: Optional[List[str]] = None
    added_at: Optional[date] = None


class WatchlistStatus(BaseModel):
    movie_id: int
    in_watchlist: bool
