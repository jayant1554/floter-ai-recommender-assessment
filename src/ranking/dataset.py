from __future__ import annotations

import logging
import random
from collections import Counter
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from src.ingestion.schema import User

logger = logging.getLogger(__name__)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

MIN_CITY_FREQUENCY = 5


@dataclass
class Vocab:
    interest_to_idx: dict[str, int]
    city_to_idx: dict[str, int]
    country_to_idx: dict[str, int]

    @property
    def num_interests(self) -> int:
        return len(self.interest_to_idx)

    @property
    def num_cities(self) -> int:
        return len(self.city_to_idx)

    @property
    def num_countries(self) -> int:
        return len(self.country_to_idx)

    def to_dict(self) -> dict:
        return {
            "interest_to_idx": self.interest_to_idx,
            "city_to_idx": self.city_to_idx,
            "country_to_idx": self.country_to_idx,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocab":
        return cls(
            interest_to_idx=data["interest_to_idx"],
            city_to_idx=data["city_to_idx"],
            country_to_idx=data["country_to_idx"],
        )


def build_vocab(users: list[User], min_city_freq: int = MIN_CITY_FREQUENCY) -> Vocab:
    def _build(values: set[str]) -> dict[str, int]:
        vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for v in sorted(values):
            vocab[v] = len(vocab)
        return vocab

    interests: set[str] = set()
    city_counts: Counter[str] = Counter()
    countries: set[str] = set()
    for u in users:
        interests.update(u.interests)
        city_counts[u.city] += 1
        countries.add(u.country)

    frequent_cities = {city for city, count in city_counts.items() if count >= min_city_freq}
    rare_city_count = len(city_counts) - len(frequent_cities)

    vocab = Vocab(
        interest_to_idx=_build(interests),
        city_to_idx=_build(frequent_cities),
        country_to_idx=_build(countries),
    )
    logger.info(
        "Built vocab: %d interests, %d cities (%d rare cities collapsed to <UNK>, min_freq=%d), %d countries",
        vocab.num_interests, vocab.num_cities, rare_city_count, min_city_freq, vocab.num_countries,
    )
    return vocab


def encode_user(user: User, vocab: Vocab, max_interests: int) -> dict[str, torch.Tensor]:
    ids = [vocab.interest_to_idx.get(i, vocab.interest_to_idx[UNK_TOKEN]) for i in user.interests]
    ids = ids[:max_interests]
    mask = [1] * len(ids)
    pad_len = max_interests - len(ids)
    ids += [0] * pad_len
    mask += [0] * pad_len

    return {
        "interest_ids": torch.tensor(ids, dtype=torch.long),
        "interest_mask": torch.tensor(mask, dtype=torch.long),
        "city_id": torch.tensor(vocab.city_to_idx.get(user.city, vocab.city_to_idx[UNK_TOKEN]), dtype=torch.long),
        "country_id": torch.tensor(
            vocab.country_to_idx.get(user.country, vocab.country_to_idx[UNK_TOKEN]), dtype=torch.long
        ),
    }


def encode_users_batch(users: list[User], vocab: Vocab, max_interests: int) -> dict[str, torch.Tensor]:
    """Encode a list of users into stacked batch tensors."""
    encoded = [encode_user(u, vocab, max_interests) for u in users]
    return {
        "interest_ids": torch.stack([e["interest_ids"] for e in encoded]),
        "interest_mask": torch.stack([e["interest_mask"] for e in encoded]),
        "city_id": torch.stack([e["city_id"] for e in encoded]),
        "country_id": torch.stack([e["country_id"] for e in encoded]),
    }


def _is_positive(a: User, b: User) -> bool:
    return a.country == b.country and len(a.interest_set & b.interest_set) >= 1


class PairDataset(Dataset):
  
    def __init__(
        self,
        users: list[User],
        vocab: Vocab,
        max_interests: int = 10,
        negatives_per_positive: int = 1,
        seed: int = 42,
    ) -> None:
        self.users = users
        self.vocab = vocab
        self.max_interests = max_interests
        self.rng = random.Random(seed)

        # interest -> list of user indices sharing it, for fast positive lookup.
        self._by_interest: dict[str, list[int]] = {}
        for idx, u in enumerate(users):
            for interest in u.interests:
                self._by_interest.setdefault(interest, []).append(idx)

        self.pairs = self._build_pairs(negatives_per_positive)
        logger.info("Built %d training pairs (%d users)", len(self.pairs), len(users))

    def _build_pairs(self, negatives_per_positive: int) -> list[tuple[int, int, int]]:
        pairs: list[tuple[int, int, int]] = []
        n = len(self.users)

        for i, user in enumerate(self.users):
            # --- positive: sample a same-country, shared-interest user via the inverted index ---
            pos_candidates: set[int] = set()
            for interest in user.interests:
                pos_candidates.update(self._by_interest.get(interest, []))
            pos_candidates.discard(i)
            pos_candidates = {j for j in pos_candidates if self.users[j].country == user.country}

            if not pos_candidates:
                continue  # no valid positive for this user, skip (still usable as a negative source)

            pos_idx = self.rng.choice(list(pos_candidates))
            pairs.append((i, pos_idx, 1))

            # --- negatives: random users that do NOT satisfy the positive criterion ---
            attempts = 0
            negatives_added = 0
            while negatives_added < negatives_per_positive and attempts < negatives_per_positive * 10:
                j = self.rng.randrange(n)
                attempts += 1
                if j == i or _is_positive(user, self.users[j]):
                    continue
                pairs.append((i, j, 0))
                negatives_added += 1

        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        target_idx, cand_idx, label = self.pairs[index]
        target = encode_user(self.users[target_idx], self.vocab, self.max_interests)
        cand = encode_user(self.users[cand_idx], self.vocab, self.max_interests)
        return {
            "target_interest_ids": target["interest_ids"],
            "target_interest_mask": target["interest_mask"],
            "target_city_id": target["city_id"],
            "target_country_id": target["country_id"],
            "cand_interest_ids": cand["interest_ids"],
            "cand_interest_mask": cand["interest_mask"],
            "cand_city_id": cand["city_id"],
            "cand_country_id": cand["country_id"],
            "label": torch.tensor(label, dtype=torch.float),
        }