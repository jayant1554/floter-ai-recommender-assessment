"""
Stage 1 — Candidate Generation (Retrieval)

Pure Python, no PyTorch, no disk I/O at request time. Filters the full
in-memory user pool down to the top-K candidates for a target user, using:

  - Location proximity: categorical, since the dataset provides City/Country
    rather than lat/lon (see schema.py docstring for the reasoning).
        same city    -> 1.0
        same country -> 0.5
        else         -> 0.0
  - Interest overlap: Jaccard similarity over each user's interest set.

Combined score is a weighted sum of the two. The `CandidateGenerator` class
is instantiated once at FastAPI startup with the full user pool already
loaded into memory, so a single request only pays for scoring + sorting,
never for CSV/disk access.
"""

from __future__ import annotations

from src.ingestion.schema import ScoredCandidate, User

# Weight given to interest overlap vs. location match in the combined score.
# Interests are weighted higher since they're a stronger implicit signal for
# "would follow" than raw geography. Tune via config.py if needed.
INTEREST_WEIGHT = 0.7
LOCATION_WEIGHT = 0.3


def location_score(a: User, b: User) -> float:
    if a.city == b.city:
        return 1.0
    if a.country == b.country:
        return 0.5
    return 0.0


def interest_score(a: User, b: User) -> float:
    set_a, set_b = a.interest_set, b.interest_set
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union


def combined_score(target: User, candidate: User) -> float:
    """Weighted combination of location + interest signals."""
    return (
        INTEREST_WEIGHT * interest_score(target, candidate)
        + LOCATION_WEIGHT * location_score(target, candidate)
    )


class CandidateGenerator:
    """Holds the full user pool in memory and serves candidate lookups.

    Instantiate once (e.g. in api/dependencies.py at FastAPI startup) and
    reuse across requests. No file I/O happens inside get_candidates -- the
    user pool is already resident in memory by the time this is called.
    """

    def __init__(self, users: list[User]) -> None:
        self.users = users
        # Index by user_id for O(1) target lookup by the API layer.
        self._by_id = {u.user_id: u for u in users}

    def get_user(self, user_id: str) -> User | None:
        return self._by_id.get(user_id)

    def get_candidates(self, target: User, k: int = 100) -> list[ScoredCandidate]:
        """Return the top-k scored candidates for the target user.

        Excludes the target themself. This is a plain Python loop over the
        in-memory pool -- fine at the dataset sizes involved here; a
        production note on replacing this with a vectorized/ANN approach
        at scale belongs in the README (Stage 4).
        """
        scored = [
            ScoredCandidate(user=u, score=combined_score(target, u))
            for u in self.users
            if u.user_id != target.user_id
        ]
        scored.sort(key=lambda sc: sc.score, reverse=True)
        return scored[:k]