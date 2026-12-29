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
    
    # 타임스탬프
    # 주의: DATE 컬럼의 server_default에는 func.now()(DATETIME 반환)가 아닌
    # func.current_date()를 써야 함. MySQL 8.0 기본 sql_mode(STRICT_TRANS_TABLES)에서는
    # now()를 DATE 컬럼 기본값으로 쓰면 "Invalid default value" 오류로 테이블 생성 자체가 실패함.
    created_at = Column(Date, server_default=func.current_date())
    updated_at = Column(Date, server_default=func.current_date(), onupdate=func.current_date())
    last_login_at = Column(Date)