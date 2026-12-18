"""FastAPI routes module (Week 3)."""

from matcher.api.app import app, create_app
from matcher.api.schemas import HealthResponse, MatchRequest, MatchResponse

__all__ = [
    "HealthResponse",
    "MatchRequest",
    "MatchResponse",
    "app",
    "create_app",
]
