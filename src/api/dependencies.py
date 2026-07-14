

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import torch

from src.ingestion.loader import load_users
from src.ingestion.schema import User
from src.ranking.dataset import Vocab, encode_user, encode_users_batch
from src.ranking.model import TwoTowerModel
from src.retrieval.candidate_gen import CandidateGenerator

logger = logging.getLogger(__name__)

DATA_PATH = "data/Assessment_TwitterDataset.csv"
MODEL_DIR = Path("models")


@dataclass
class AppState:
    users_by_id: dict[str, User]
    candidate_gen: CandidateGenerator
    model: TwoTowerModel
    vocab: Vocab
    max_interests: int
    device: torch.device

    def get_user(self, user_id: str) -> User | None:
        return self.users_by_id.get(user_id)


def load_app_state() -> AppState:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading users from %s ...", DATA_PATH)
    users = load_users(DATA_PATH)
    users_by_id = {u.user_id: u for u in users}
    candidate_gen = CandidateGenerator(users)

    logger.info("Loading vocab + config from %s ...", MODEL_DIR)
    with open(MODEL_DIR / "vocab.json") as f:
        vocab = Vocab.from_dict(json.load(f))
    with open(MODEL_DIR / "config.json") as f:
        config = json.load(f)

    model = TwoTowerModel(
        num_interests=config["num_interests"],
        num_cities=config["num_cities"],
        num_countries=config["num_countries"],
    )
    model.load_state_dict(torch.load(MODEL_DIR / "two_tower.pt", map_location=device))
    model.to(device)
    model.eval()  
    logger.info("App state ready: %d users, model loaded on %s", len(users), device)

    return AppState(
        users_by_id=users_by_id,
        candidate_gen=candidate_gen,
        model=model,
        vocab=vocab,
        max_interests=config["max_interests"],
        device=device,
    )