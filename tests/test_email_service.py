import logging
from unittest.mock import patch

import pytest

from app.services import email_service


@pytest.mark.asyncio
async def test_no_smtp_skips_connection_and_omits_body(monkeypatch, caplog):
    monkeypatch.setattr(email_service.settings, "SMTP_HOST", "")
    caplog.set_level(logging.INFO, logger=email_service.__name__)
    link = "https://example.test/reset-password?token=sentinel-reset-token"
    with patch.object(email_service.smtplib, "SMTP") as smtp:
        await email_service.send_email("user@example.test", "Reset", f"secret-body {link}")

    smtp.assert_not_called()
    assert "SMTP" in caplog.text
    assert "secret-body" not in caplog.text
    assert "https://example.test" not in caplog.text
    assert "sentinel-reset-token" not in caplog.text
