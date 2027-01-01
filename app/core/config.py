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

    # TMDB(The Movie Database) 연동용. 비어있으면 TMDB 관련 기능은 비활성화됨
    # (https://www.themoviedb.org/settings/api 에서 무료 발급)
    TMDB_API_KEY: str = ""
    
    BACKEND_CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ]
    REDIS_URL: str = "redis://localhost:6379/0"  # 기본값

    # 이메일 발송용 SMTP 설정. SMTP_HOST가 비어있으면 실제로 발송하지 않고 로그만
    # 남김(개발 환경 기본값) - 운영 환경에서는 이 값들만 채워 넣으면 코드 변경 없이
    # 실제 발송으로 전환됨
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM_EMAIL: str = ""
    SMTP_USE_TLS: bool = True

    # 비밀번호 재설정/이메일 인증 링크를 만들 때 쓰는 프론트엔드 기본 주소
    FRONTEND_BASE_URL: str = "http://localhost:5173"

    @field_validator("BACKEND_CORS_ORIGINS")
    @classmethod
    def cors_origins_must_be_explicit(cls, v: List[str]) -> List[str]:
        if "*" in v:
            raise ValueError(
                "BACKEND_CORS_ORIGINS cannot contain a wildcard '*' because this API "
                "uses cookie-based credentials. List explicit trusted origins instead."
            )
        return v

    # Pydantic v2 방식
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # docker-compose.yml이 자체 변수 치환(${MYSQL_ROOT_PASSWORD} 등)에 쓰는
        # 변수들도 같은 .env 파일에 있고, 그 .env 파일 자체가 컨테이너에 바인드마운트
        # 되어 있어서 Settings가 그대로 읽어버림. 이 Settings 클래스가 선언하지 않은
        # 키라고 에러 내지 않도록 무시함 (compose 전용 변수와 앱 설정을 같은 파일에
        # 같이 두는 현재 구조에서는 필수).
        extra="ignore",
    )

    
settings = Settings()
