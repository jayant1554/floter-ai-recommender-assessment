"""
Stage 2 — Neural Ranking: Two-Tower model.

Both target and candidate users are the *same kind* of entity (a User), so
this uses a single shared UserTower encoder for both sides rather than two
independently-weighted towers. This is a deliberate deviation from the
classic two-tower setup (which usually encodes two different entity types,
e.g. user vs. item) -- sharing weights here means the model doesn't need to
separately learn "what a target user looks like" vs. "what a candidate
looks like", which are the same distribution. This is stated explicitly in
the README as a design decision, not an oversight.

Architecture:
  - Interests: bag-of-embeddings (embedding lookup -> mean pool over the
    user's interest list), so a variable number of interests per user maps
    to a fixed-size vector.
  - City / Country: small categorical embeddings.
  - Dropout after the first MLP layer for regularization.
  - Concatenate -> MLP -> fixed-size user embedding.
  - Affinity score: sigmoid(temperature * cosine_similarity(target_emb,
    candidate_emb)) -- see note below on why cosine instead of raw dot
    product.

WHY COSINE SIMILARITY INSTEAD OF RAW DOT PRODUCT:
A raw dot product's magnitude depends on both vectors' norms, which the
model is free to grow arbitrarily large during training (nothing bounds
them). This makes sigmoid(dot) prone to saturating near 0 or 1 for most
pairs, producing exactly the "everything scores above 0.5, recall stuck at
1.0" miscalibration pattern seen during initial training. L2-normalizing
both embeddings before the dot product bounds the raw score to [-1, 1],
which sigmoid handles far more stably. A single learnable temperature
scalar is added to control how sharply sigmoid saturates near the [-1, 1]
boundaries, since a fixed cosine range is otherwise too narrow for the
sigmoid to spread scores out with.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    """Encodes a batch of users (interests + city + country) into a
    fixed-size embedding vector."""

    def __init__(
        self,
        num_interests: int,
        num_cities: int,
        num_countries: int,
        interest_dim: int = 32,
        location_dim: int = 8,
        hidden_dim: int = 64,
        output_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # padding_idx=0 reserved for the <PAD> token used to pad variable-
        # length interest lists to a fixed tensor width within a batch.
        self.interest_emb = nn.Embedding(num_interests, interest_dim, padding_idx=0)
        self.city_emb = nn.Embedding(num_cities, location_dim, padding_idx=0)
        self.country_emb = nn.Embedding(num_countries, location_dim, padding_idx=0)

        combined_dim = interest_dim + location_dim + location_dim
        self.mlp = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        interest_ids: torch.Tensor,   # (B, max_interests) padded with 0
        interest_mask: torch.Tensor,  # (B, max_interests) 1 = real, 0 = pad
        city_id: torch.Tensor,        # (B,)
        country_id: torch.Tensor,     # (B,)
    ) -> torch.Tensor:
        # Bag-of-embeddings: mean-pool interest embeddings, ignoring padding.
        emb = self.interest_emb(interest_ids)                      # (B, L, D)
        mask = interest_mask.unsqueeze(-1).float()                  # (B, L, 1)
        summed = (emb * mask).sum(dim=1)                            # (B, D)
        counts = mask.sum(dim=1).clamp(min=1.0)                     # avoid /0
        interest_vec = summed / counts                              # (B, D)

        city_vec = self.city_emb(city_id)                           # (B, D_loc)
        country_vec = self.country_emb(country_id)                  # (B, D_loc)

        combined = torch.cat([interest_vec, city_vec, country_vec], dim=-1)
        return self.mlp(combined)                                   # (B, output_dim)


class TwoTowerModel(nn.Module):
    """Wraps a single shared UserTower, exposed as both target_tower and
    candidate_tower for conceptual clarity even though they're the same
    weights (see module docstring)."""

    def __init__(
        self,
        num_interests: int,
        num_cities: int,
        num_countries: int,
        interest_dim: int = 32,
        location_dim: int = 8,
        hidden_dim: int = 64,
        output_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self._tower = UserTower(
            num_interests=num_interests,
            num_cities=num_cities,
            num_countries=num_countries,
            interest_dim=interest_dim,
            location_dim=location_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            dropout=dropout,
        )
        self.temperature = nn.Parameter(torch.tensor(10.0))

    @property
    def target_tower(self) -> UserTower:
        return self._tower

    @property
    def candidate_tower(self) -> UserTower:
        return self._tower

    def encode(
        self,
        interest_ids: torch.Tensor,
        interest_mask: torch.Tensor,
        city_id: torch.Tensor,
        country_id: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a batch of users into embeddings (shared by both sides)."""
        return self._tower(interest_ids, interest_mask, city_id, country_id)

    def forward(
        self,
        target_interest_ids: torch.Tensor,
        target_interest_mask: torch.Tensor,
        target_city_id: torch.Tensor,
        target_country_id: torch.Tensor,
        cand_interest_ids: torch.Tensor,
        cand_interest_mask: torch.Tensor,
        cand_city_id: torch.Tensor,
        cand_country_id: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = F.normalize(
            self.encode(target_interest_ids, target_interest_mask, target_city_id, target_country_id), dim=-1
        )
        c_emb = F.normalize(
            self.encode(cand_interest_ids, cand_interest_mask, cand_city_id, cand_country_id), dim=-1
        )
        cosine_sim = (t_emb * c_emb).sum(dim=-1)  # in [-1, 1], one score per row
        return torch.sigmoid(self.temperature * cosine_sim)

    def score_candidates(
        self,
        target_interest_ids: torch.Tensor,   # (1, L)
        target_interest_mask: torch.Tensor,  # (1, L)
        target_city_id: torch.Tensor,        # (1,)
        target_country_id: torch.Tensor,     # (1,)
        cand_interest_ids: torch.Tensor,      # (N, L)
        cand_interest_mask: torch.Tensor,     # (N, L)
        cand_city_id: torch.Tensor,           # (N,)
        cand_country_id: torch.Tensor,        # (N,)
    ) -> torch.Tensor:
        """Inference path: one target vs. N candidates in a single batched
        matmul, per the assessment's "single target user, N candidates"
        API shape. Returns affinity scores of shape (N,)."""
        t_emb = F.normalize(
            self.encode(target_interest_ids, target_interest_mask, target_city_id, target_country_id), dim=-1
        )  # (1, D)
        c_emb = F.normalize(
            self.encode(cand_interest_ids, cand_interest_mask, cand_city_id, cand_country_id), dim=-1
        )  # (N, D)
        cosine_sim = (c_emb @ t_emb.T).squeeze(-1)  # (N,), in [-1, 1]
        return torch.sigmoid(self.temperature * cosine_sim)