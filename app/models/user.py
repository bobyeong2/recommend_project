# app/models/user.py

from sqlalchemy import Column, Integer, String, Boolean, Date
from sqlalchemy.sql import func
from app.core.database import Base

class User(Base):
    """
    실제 서비스 사용자
    회원가입을 통해 생성된 사용자
    """
    __tablename__ = "users"
    
    # 기본 키
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # 인증 정보
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    
    # 프로필
    full_name = Column(String(100))
    
    # 상태
    is_active = Column(Boolean, default=True)
    is_verified = Column(Boolean, default=False)
    
    # 역할
    role = Column(String(20), default='user')  # 'user', 'admin'

    # 비밀번호 재설정 시 증가시킴. 발급된 모든 access/refresh 토큰에 발급 당시의
    # 값이 claim으로 박혀있어서, 재설정 이후에는 그 이전에 발급된 토큰이 전부
    # (아직 만료 전이라도) 즉시 무효화됨 - 그렇지 않으면 비밀번호를 바꿔도 이미
    # 탈취된 토큰은 만료 시한(최대 7일, refresh 기준)까지 계속 쓸 수 있었음
    token_version = Column(Integer, nullable=False, default=0, server_default="0")

    # 타임스탬프
    # 주의: DATE 컬럼의 server_default에는 func.now()(DATETIME 반환)가 아닌
    # func.current_date()를 써야 함. MySQL 8.0 기본 sql_mode(STRICT_TRANS_TABLES)에서는
    # now()를 DATE 컬럼 기본값으로 쓰면 "Invalid default value" 오류로 테이블 생성 자체가 실패함.
    created_at = Column(Date, server_default=func.current_date())
    updated_at = Column(Date, server_default=func.current_date(), onupdate=func.current_date())
    last_login_at = Column(Date)