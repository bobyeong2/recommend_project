from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List

class Settings(BaseSettings):

    API_V1_STR : str = "/api/v1"
    PROJECT_NAME : str = "Bob Movie Recommendation"

    DATABASE_URL: str
    SECRET_KEY: str = Field(..., min_length=32)
    DEBUG: bool = False
    # 테스트 스위트 전용: true면 IP 기반 rate limiting을 건너뜀 (많은 테스트가
    # 동일한 테스트-클라이언트 IP를 공유하므로, 그렇지 않으면 서로 다른 테스트의
    # 요청이 같은 버킷을 소진시켜버림). .github/workflows/ci.yml, Jenkinsfile에서 설정함.
    TESTING: bool = False

    @field_validator("SECRET_KEY")
    @classmethod
    def secret_key_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("SECRET_KEY는 비어있거나 공백일 수 없습니다")
        return v
    
    MODEL_PATH: str = "models/best_ncf_model.pth"
    
    BACKEND_CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ]
    REDIS_URL: str = "redis://localhost:6379/0"  # 기본값
    
    # Pydantic v2 방식
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )

    
settings = Settings()