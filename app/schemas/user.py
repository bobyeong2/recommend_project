from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from datetime import date
from typing import Optional
import re

# bcrypt는 72바이트를 초과하는 입력을 조용히 잘라서 해싱한다 (passlib 1.7.4는 이를
# 에러 없이 수행함). max_length만 늘리면 "72바이트 뒷부분이 비밀번호 검증에
# 영향을 주지 않는" 상태를 사용자 모르게 허용하게 되므로, 바이트 길이를 직접 검증한다.
PASSWORD_MAX_BYTES = 72


def validate_password_policy(v: str) -> str:
    """비밀번호 정책: 8-128자(UTF-8 기준 72바이트 이하), 영문+숫자+특수문자.
    UserCreate와 PasswordResetConfirm이 공유함 (회원가입이든 재설정이든 같은 규칙이어야 함)"""
    if len(v.encode('utf-8')) > PASSWORD_MAX_BYTES:
        raise ValueError(f'비밀번호는 UTF-8 기준 {PASSWORD_MAX_BYTES}바이트를 초과할 수 없습니다')
    if not re.search(r'[A-Za-z]', v):
        raise ValueError('비밀번호는 영문을 포함해야 합니다')
    if not re.search(r'\d', v):
        raise ValueError('비밀번호는 숫자를 포함해야 합니다')
    if not re.search(r'[!@#$%^&*(),.?":{}|<>]', v):
        raise ValueError('비밀번호는 특수문자를 포함해야 합니다')
    return v


class UserCreate(BaseModel):
    email: EmailStr
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: Optional[str] = Field(None, max_length=100)

    @field_validator('password')
    @classmethod
    def validate_password(cls, v):
        return validate_password_policy(v)

    @field_validator('username')
    @classmethod
    def validate_username(cls, v):
        """사용자명: 영문, 숫자, 언더스코어만"""
        if not re.match(r'^[a-zA-Z0-9_]+$', v):
            raise ValueError('사용자명은 영문, 숫자, 언더스코어만 가능합니다')
        return v


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class LogoutRequest(BaseModel):
    # 선택: 함께 보내면 refresh token도 같이 무효화함 (세션을 완전히 종료하려면 권장)
    refresh_token: Optional[str] = None


class Token(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class TokenRefresh(BaseModel):
    refresh_token: str


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    username: str
    full_name: Optional[str]
    role: str
    is_active: bool
    is_verified: bool
    created_at: date

class UserUpdate(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    username: Optional[str] = None


class PasswordResetRequest(BaseModel):
    email: EmailStr


class PasswordResetConfirm(BaseModel):
    token: str
    new_password: str = Field(..., min_length=8, max_length=128)

    @field_validator('new_password')
    @classmethod
    def validate_new_password(cls, v):
        return validate_password_policy(v)


class EmailVerifyConfirm(BaseModel):
    token: str