"""
Security utilities: authentication, authorization, rate limiting.
"""
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Optional

from fastapi import Depends, Header, HTTPException, Request, status
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.config import get_settings
from app.core.exceptions import AuthenticationError, AuthorizationError, RateLimitError


# ============================================================
# Password Hashing
# ============================================================

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    """Hash a password."""
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against its hash."""
    return pwd_context.verify(plain_password, hashed_password)


# ============================================================
# JWT Token Handling
# ============================================================

@dataclass
class TokenData:
    """Decoded token data."""
    sub: str  # subject (user id)
    exp: int  # expiration timestamp
    scopes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def create_access_token(
    subject: str,
    expires_minutes: Optional[int] = None,
    scopes: Optional[list[str]] = None,
    extra: Optional[dict] = None,
) -> str:
    """Create a JWT access token."""
    settings = get_settings()
    expire_minutes = expires_minutes or settings.access_token_expire_minutes
    expire = int(time.time()) + (expire_minutes * 60)

    to_encode = {
        "sub": subject,
        "exp": expire,
        "scopes": scopes or [],
        **(extra or {}),
    }

    return jwt.encode(to_encode, settings.secret_key, algorithm="HS256")


def decode_token(token: str) -> TokenData:
    """Decode and validate a JWT token."""
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=["HS256"])
        return TokenData(
            sub=payload.get("sub", ""),
            exp=payload.get("exp", 0),
            scopes=payload.get("scopes", []),
            extra={k: v for k, v in payload.items() if k not in ("sub", "exp", "scopes")},
        )
    except JWTError as e:
        raise AuthenticationError(f"Invalid token: {str(e)}")


# ============================================================
# Rate Limiting (In-memory, replace with Redis for production)
# ============================================================

@dataclass
class RateLimitBucket:
    """Token bucket for rate limiting."""
    tokens: int
    last_refill: float
    capacity: int
    refill_rate: float  # tokens per second

    def consume(self, tokens: int = 1) -> bool:
        """Try to consume tokens. Returns True if successful."""
        now = time.time()
        # Refill tokens based on time elapsed
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    def retry_after(self) -> int:
        """Seconds until next token available."""
        if self.tokens >= 1:
            return 0
        return int((1 - self.tokens) / self.refill_rate) + 1


class RateLimiter:
    """In-memory rate limiter. Use Redis for distributed deployments."""

    def __init__(
        self,
        requests: int = 100,
        window_seconds: int = 60,
    ):
        self.capacity = requests
        self.refill_rate = requests / window_seconds
        self.buckets: Dict[str, RateLimitBucket] = defaultdict(
            lambda: RateLimitBucket(
                tokens=requests,
                last_refill=time.time(),
                capacity=requests,
                refill_rate=self.refill_rate,
            )
        )

    def check_limit(self, key: str, tokens: int = 1) -> tuple[bool, int]:
        """
        Check rate limit for a key.

        Returns:
            (allowed, retry_after_seconds)
        """
        bucket = self.buckets[key]
        allowed = bucket.consume(tokens)
        retry_after = bucket.retry_after() if not allowed else 0
        return allowed, retry_after


# Global rate limiter instance (configured from settings)
_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """Get or create rate limiter instance."""
    global _rate_limiter
    if _rate_limiter is None:
        settings = get_settings()
        _rate_limiter = RateLimiter(
            requests=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window,
        )
    return _rate_limiter


# ============================================================
# FastAPI Dependencies
# ============================================================

async def get_current_user(
    authorization: Optional[str] = Header(None),
) -> TokenData:
    """
    Extract and validate current user from Authorization header.
    Expects: Authorization: Bearer <token>
    """
    if not authorization:
        raise AuthenticationError("Missing Authorization header")

    try:
        scheme, token = authorization.split(" ", 1)
        if scheme.lower() != "bearer":
            raise AuthenticationError("Invalid authentication scheme")
    except ValueError:
        raise AuthenticationError("Invalid Authorization header format")

    return decode_token(token)


async def require_scope(required_scope: str, token_data: TokenData = Depends(get_current_user)) -> TokenData:
    """Require a specific scope in the token."""
    if required_scope not in token_data.scopes:
        raise AuthorizationError(f"Required scope: {required_scope}")
    return token_data


async def rate_limit_dependency(
    request: Request,
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
) -> None:
    """FastAPI dependency for rate limiting."""
    # Use client IP as key (or user ID if authenticated)
    client_ip = request.client.host if request.client else "unknown"
    key = f"rate_limit:{client_ip}"

    allowed, retry_after = rate_limiter.check_limit(key)
    if not allowed:
        raise RateLimitError(retry_after=retry_after)

    # Add rate limit headers
    request.state.rate_limit_remaining = max(0, int(rate_limiter.buckets[key].tokens))


# Optional: API Key authentication for service-to-service
async def verify_api_key(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
) -> str:
    """Verify API key from header."""
    settings = get_settings()
    # In production, compare against hashed keys in database
    if not x_api_key:
        raise AuthenticationError("Missing X-API-Key header")
    # Simple check - replace with proper validation
    if x_api_key != settings.secret_key:
        raise AuthenticationError("Invalid API key")
    return x_api_key