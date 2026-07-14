
from __future__ import annotations

import logging
import random
from dataclasses import dataclass

from src.ingestion.schema import User

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSplit:
    """Container for the three disjoint user splits."""

    train: list[User]
    val: list[User]
    test: list[User]

    def __post_init__(self) -> None:
        total = len(self.train) + len(self.val) + len(self.test)
        logger.info(
            "Split sizes -> train=%d (%.1f%%) val=%d (%.1f%%) test=%d (%.1f%%)",
            len(self.train), 100 * len(self.train) / total,
            len(self.val), 100 * len(self.val) / total,
            len(self.test), 100 * len(self.test) / total,
        )


def split_users(
    users: list[User],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> DatasetSplit:
    ratios_sum = train_ratio + val_ratio + test_ratio
    if abs(ratios_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios_sum}")

    shuffled = users.copy()
    random.Random(seed).shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    # Remainder goes to test so rounding never drops a user.
    n_test = n_total - n_train - n_val

    train_users = shuffled[:n_train]
    val_users = shuffled[n_train:n_train + n_val]
    test_users = shuffled[n_train + n_val:n_train + n_val + n_test]

    return DatasetSplit(train=train_users, val=val_users, test=test_users)