from __future__ import annotations

import torch
from fastapi import APIRouter, HTTPException, Request

from src.ingestion.schema import RecommendationResponse, RecommendRequest, ScoredCandidate, User
from src.ranking.dataset import encode_user, encode_users_batch

router = APIRouter()


def get_app_state(request: Request):
    """Pulls the AppState built once at startup out of app.state."""
    return request.app.state.app_state


def _generate_recommendations(target: User, state, k: int, top_n: int) -> RecommendationResponse:
    """Shared Stage 1 -> Stage 2 pipeline, used by both endpoints below."""
    stage1_candidates = state.candidate_gen.get_candidates(target, k=k)
    if not stage1_candidates:
        return RecommendationResponse(target_user_id=target.user_id, recommendations=[])

    with torch.no_grad():
        target_enc = encode_user(target, state.vocab, state.max_interests)
        target_batch = {name: t.unsqueeze(0).to(state.device) for name, t in target_enc.items()}

        candidate_users = [sc.user for sc in stage1_candidates]
        cand_batch = encode_users_batch(candidate_users, state.vocab, state.max_interests)
        cand_batch = {name: t.to(state.device) for name, t in cand_batch.items()}

        scores = state.model.score_candidates(
            target_batch["interest_ids"], target_batch["interest_mask"],
            target_batch["city_id"], target_batch["country_id"],
            cand_batch["interest_ids"], cand_batch["interest_mask"],
            cand_batch["city_id"], cand_batch["country_id"],
        )

    scored = [
        ScoredCandidate(user=u, score=float(s))
        for u, s in zip(candidate_users, scores.cpu().tolist())
    ]
    scored.sort(key=lambda sc: sc.score, reverse=True)

    return RecommendationResponse(target_user_id=target.user_id, recommendations=scored[:top_n])


@router.get("/recommend/{user_id}", response_model=RecommendationResponse)
def recommend_existing_user(user_id: str, request: Request, k: int = 100, top_n: int = 10) -> RecommendationResponse:
    """Recommend follows for a user already present in the dataset."""
    state = get_app_state(request)

    target = state.get_user(user_id)
    if target is None:
        raise HTTPException(status_code=404, detail=f"user_id '{user_id}' not found")

    return _generate_recommendations(target, state, k=k, top_n=top_n)


@router.post("/recommend", response_model=RecommendationResponse)
def recommend_new_user(body: RecommendRequest, request: Request, k: int = 100, top_n: int = 10) -> RecommendationResponse:
    state = get_app_state(request)
    target = body.to_user()

    return _generate_recommendations(target, state, k=k, top_n=top_n)