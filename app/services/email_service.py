# app/services/email_service.py
"""
이메일 발송 서비스.

SMTP_HOST가 설정되어 있으면 실제로 발송하고, 비어있으면(기본값) 로그에만
남김 - 이 프로젝트에는 현재 실제 SMTP 자격 증명이 없어서, 코드를 바꾸지 않고
운영 환경에서 .env에 SMTP_HOST 등을 채워 넣기만 하면 바로 실제 발송으로
전환되도록 설계함.
"""

import logging
import smtplib
from email.message import EmailMessage

from starlette.concurrency import run_in_threadpool

from app.core.config import settings

logger = logging.getLogger(__name__)


def _send_sync(to: str, subject: str, body: str) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings.SMTP_FROM_EMAIL or settings.SMTP_USER
    msg["To"] = to
    msg.set_content(body)

    with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=10) as server:
        if settings.SMTP_USE_TLS:
            server.starttls()
        if settings.SMTP_USER:
            server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
        server.send_message(msg)


async def send_email(to: str, subject: str, body: str) -> None:
    """
    이메일 발송. 실패해도 예외를 던지지 않음 - 비밀번호 재설정/이메일 인증
    요청 자체는 이메일 발송 성공 여부와 무관하게 "요청은 접수됐다"는 응답을
    주는 게 보안상 맞으므로(이메일 존재 여부 노출 방지), 호출하는 쪽에서
    발송 실패를 별도로 처리할 필요가 없게 함
    """
    if not settings.SMTP_HOST:
        logger.info(f"[이메일 발송 생략 - SMTP 미설정] to={to}, subject={subject}\n{body}")
        return

    try:
        await run_in_threadpool(_send_sync, to, subject, body)
    except Exception as e:
        logger.error(f"이메일 발송 실패: to={to}, subject={subject}, error={e}")
