
from __future__ import annotations

from pydantic import BaseModel, field_validator


class User(BaseModel):
    user_id: str
    name: str
    city: str
    country: str
    interests: list[str]

    @field_validator("interests")
    @classmethod
    def _normalize_interests(cls, value: list[str]) -> list[str]:
        """Lowercase + strip + dedupe interests so 'Tech' and 'tech' aren't
        treated as different tags downstream."""
        def _strip_quotes(item: str) -> str:
            item = item.strip()
            while len(item) >= 2 and item[0] == item[-1] and item[0] in ("'", '"'):
                item = item[1:-1].strip()
            return item

        cleaned = {_strip_quotes(item).lower() for item in value if item.strip()}
        return sorted(c for c in cleaned if c)

    @field_validator("city", "country")
    @classmethod
    def _normalize_location(cls, value: str) -> str:
        """Trim + lowercase so city/country matching in retrieval is
        case-insensitive (e.g. 'Delhi' vs 'delhi')."""
        return value.strip().lower()

    @property
    def interest_set(self) -> set[str]:
        """Convenience accessor for set-based overlap operations (Stage 1)."""
        return set(self.interests)


class ScoredCandidate(BaseModel):
    """A candidate user attached to a relevance/affinity score.

    Used both as the Stage 1 output (score = heuristic retrieval score)
    and the Stage 2 output (score = learned affinity score), so the API
    response shape stays consistent across stages.
    """

    user: User
    score: float


class RecommendationResponse(BaseModel):
    """Final API response shape for the /recommend endpoint."""

    target_user_id: str
    recommendations: list[ScoredCandidate]


class RecommendRequest(BaseModel):
    """Request body for POST /recommend -- used to score a target user who
    is NOT in the dataset (e.g. the Stage 3 synthetic test user). Reuses
    the same field validation/normalization as User via the same
    field_validator logic, since it's constructed into a User internally.
    """

    user_id: str = "test_user"
    name: str = "Test User"
    city: str
    country: str
    interests: list[str]

    def to_user(self) -> User:
        return User(
            user_id=self.user_id,
            name=self.name,
            city=self.city,
            country=self.country,
            interests=self.interests,
        )