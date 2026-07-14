

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


@dataclass
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float

    def __str__(self) -> str:
        return (
            f"acc={self.accuracy:.4f} precision={self.precision:.4f} "
            f"recall={self.recall:.4f} f1={self.f1:.4f} auc={self.auc:.4f}"
        )


def _collect_scores_and_labels(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[float], list[float]]:
    """Runs one forward pass over the loader, returns raw sigmoid scores +
    true labels. Shared by every metric function below so the model is
    never re-run per metric."""
    model.eval()
    scores: list[float] = []
    labels: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = model(
                batch["target_interest_ids"], batch["target_interest_mask"],
                batch["target_city_id"], batch["target_country_id"],
                batch["cand_interest_ids"], batch["cand_interest_mask"],
                batch["cand_city_id"], batch["cand_country_id"],
            )
            scores.extend(preds.cpu().tolist())
            labels.extend(batch["label"].cpu().tolist())
    return scores, labels


def evaluate_classification_metrics(
    model: torch.nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5
) -> ClassificationMetrics:
    scores, labels = _collect_scores_and_labels(model, loader, device)
    preds = [1 if s >= threshold else 0 for s in scores]

    return ClassificationMetrics(
        accuracy=accuracy_score(labels, preds),
        precision=precision_score(labels, preds, zero_division=0),
        recall=recall_score(labels, preds, zero_division=0),
        f1=f1_score(labels, preds, zero_division=0),
        auc=roc_auc_score(labels, scores) if len(set(labels)) > 1 else float("nan"),
    )


def find_best_threshold(scores: list[float], labels: list[float]) -> tuple[float, float]:
    best_threshold, best_f1 = 0.5, -1.0
    for t in [i / 100 for i in range(1, 100)]:
        preds = [1 if s >= t else 0 for s in scores]
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_threshold, best_f1 = t, f1
    return best_threshold, best_f1


def evaluate_pairwise_auc(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Kept for backwards compatibility with existing train.py calls --
    equivalent to evaluate_classification_metrics(...).auc, but without
    computing the other metrics."""
    return evaluate_classification_metrics(model, loader, device).auc


def precision_at_k(relevant: list[bool], k: int) -> float:
    """Fraction of the top-k results that are relevant."""
    top_k = relevant[:k]
    if not top_k:
        return 0.0
    return sum(top_k) / len(top_k)


def ndcg_at_k(relevant: list[bool], k: int) -> float:
    top_k = relevant[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, rel in enumerate(top_k) if rel)
    ideal_hits = min(sum(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        return 0.0
    return dcg / idcg