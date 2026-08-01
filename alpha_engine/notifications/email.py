"""Email delivery of the detailed research report.

Uses plain SMTP so it works with any provider (Gmail app passwords,
Outlook, a company relay) without adding a paid service. Like the
Telegram notifier it degrades gracefully: unconfigured means log and
skip, never crash the cycle.
"""

from __future__ import annotations

import smtplib
from email.message import EmailMessage

from alpha_engine.config import get_settings
from alpha_engine.core.logging import get_logger

log = get_logger(__name__)


class EmailNotifier:
    """Sends HTML email via SMTP; disabled when unconfigured."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        user: str | None = None,
        password: str | None = None,
        recipient: str | None = None,
    ) -> None:
        s = get_settings()
        self._host = host if host is not None else s.smtp_host
        self._port = port if port is not None else s.smtp_port
        self._user = user if user is not None else s.smtp_user
        self._password = password if password is not None else s.smtp_password
        self._to = recipient if recipient is not None else s.email_to

    @property
    def enabled(self) -> bool:
        return bool(self._host and self._user and self._password and self._to)

    def send_html(self, subject: str, html_body: str, text_fallback: str = "") -> bool:
        """Send one HTML email. Returns True on success.

        Args:
            subject: Subject line.
            html_body: Full HTML document.
            text_fallback: Plain-text alternative for clients without HTML.
        """
        if not self.enabled:
            log.info("email not configured; report not sent")
            return False

        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = self._user
        message["To"] = self._to
        message.set_content(
            text_fallback or "This report is best viewed in an HTML email client."
        )
        message.add_alternative(html_body, subtype="html")

        try:
            if self._port == 465:
                with smtplib.SMTP_SSL(self._host, self._port, timeout=30) as smtp:
                    smtp.login(self._user, self._password)
                    smtp.send_message(message)
            else:
                with smtplib.SMTP(self._host, self._port, timeout=30) as smtp:
                    smtp.starttls()
                    smtp.login(self._user, self._password)
                    smtp.send_message(message)
        except (smtplib.SMTPException, OSError) as exc:
            log.error("email send failed: %s", exc)
            return False

        log.info("report emailed to %s", self._to)
        return True
