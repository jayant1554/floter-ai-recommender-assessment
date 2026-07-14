"""
Stage 2 — Training script.

Trains the TwoTowerModel on heuristically-labeled pairs (see dataset.py for
the labeling assumption), evaluates on the val split each epoch, calibrates
the decision threshold on val (never on test -- that would be leakage),
and saves the trained weights + vocab + calibrated threshold to disk so
the API can load them at startup.

Run from repo root:
    python -m src.ranking.train
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.ingestion.loader import load_users
from src.ingestion.splitter import split_users
from src.ranking.dataset import PairDataset, build_vocab
from src.ranking.evaluate import (
    _collect_scores_and_labels,
    evaluate_classification_metrics,
    find_best_threshold,
)
from src.ranking.model import TwoTowerModel

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DATA_PATH = "data/Assessment_TwitterDataset.csv"
MODEL_DIR = Path("models")
MAX_INTERESTS = 10
BATCH_SIZE = 256
EPOCHS = 5
LEARNING_RATE = 1e-3
NEGATIVES_PER_POSITIVE = 2


def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    users = load_users(DATA_PATH)
    split = split_users(users)
    vocab = build_vocab(split.train)

    train_ds = PairDataset(split.train, vocab, max_interests=MAX_INTERESTS,
                            negatives_per_positive=NEGATIVES_PER_POSITIVE)
    val_ds = PairDataset(split.val, vocab, max_interests=MAX_INTERESTS,
                          negatives_per_positive=NEGATIVES_PER_POSITIVE, seed=123)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TwoTowerModel(
        num_interests=vocab.num_interests,
        num_cities=vocab.num_cities,
        num_countries=vocab.num_countries,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.BCELoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            preds = model(
                batch["target_interest_ids"], batch["target_interest_mask"],
                batch["target_city_id"], batch["target_country_id"],
                batch["cand_interest_ids"], batch["cand_interest_mask"],
                batch["cand_city_id"], batch["cand_country_id"],
            )
            loss = criterion(preds, batch["label"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch["label"])

        avg_train_loss = total_loss / len(train_ds)
        val_metrics = evaluate_classification_metrics(model, val_loader, device)
        logger.info("Epoch %d/%d - train_loss=%.4f - val: %s", epoch, EPOCHS, avg_train_loss, val_metrics)

    val_scores, val_labels = _collect_scores_and_labels(model, val_loader, device)
    best_threshold, best_val_f1 = find_best_threshold(val_scores, val_labels)
    logger.info("Calibrated threshold (on val): %.2f -> val F1 at that threshold=%.4f", best_threshold, best_val_f1)

    test_ds = PairDataset(split.test, vocab, max_interests=MAX_INTERESTS,
                           negatives_per_positive=NEGATIVES_PER_POSITIVE, seed=456)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    test_metrics_default = evaluate_classification_metrics(model, test_loader, device, threshold=0.5)
    logger.info("Final test set (threshold=0.50, uncalibrated): %s", test_metrics_default)

    test_metrics_calibrated = evaluate_classification_metrics(model, test_loader, device, threshold=best_threshold)
    logger.info("Final test set (threshold=%.2f, calibrated): %s", best_threshold, test_metrics_calibrated)

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "two_tower.pt")
    with open(MODEL_DIR / "vocab.json", "w") as f:
        json.dump(vocab.to_dict(), f)
    with open(MODEL_DIR / "config.json", "w") as f:
        json.dump({
            "num_interests": vocab.num_interests,
            "num_cities": vocab.num_cities,
            "num_countries": vocab.num_countries,
            "max_interests": MAX_INTERESTS,
            "calibrated_threshold": best_threshold,
        }, f)

    logger.info("Saved model + vocab to %s", MODEL_DIR)


if __name__ == "__main__":
    train()