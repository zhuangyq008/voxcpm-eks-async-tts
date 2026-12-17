"""One-time download tokens embedded in notification e-mails.

Only the SHA-256 digest is persisted; the clear token lives only in the e-mail.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")  # 32 random bytes, urlsafe base64 without padding


def generate_download_token() -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    return token, hash_token(token)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def verify_token(token: str | None, expected_digest: str | None) -> bool:
    if not isinstance(token, str) or not isinstance(expected_digest, str) or not TOKEN_RE.fullmatch(token):
        return False
    return hmac.compare_digest(hash_token(token), expected_digest)
