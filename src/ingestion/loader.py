"""
Loads the raw dataset CSV into a list of validated `User` objects.

Kept deliberately simple (pandas for I/O, plain Python for parsing) since the
dataset is small enough to fit fully in memory -- no need for chunked reads
or a distributed engine here.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import pandas as pd

from src.ingestion.schema import User

logger = logging.getLogger(__name__)


def _parse_interests(raw: str) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw]

    text = str(raw).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [_strip_quotes(str(item)) for item in parsed]
        except (ValueError, SyntaxError):
            logger.warning("Could not literal_eval interests cell: %r", text)

    delimiter = "|" if "|" in text else ","
    return [_strip_quotes(chunk.strip()) for chunk in text.split(delimiter) if chunk.strip()]


def _strip_quotes(value: str) -> str:
    value = value.strip()
    while len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1].strip()
    return value


def load_users(
    csv_path: str | Path,
    user_id_col: str = "UserID",
    name_col: str = "Name",
    city_col: str = "City",
    country_col: str = "Country",
    interests_col: str = "Interests",
) -> list[User]:
   
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Run data/download_data.py first."
        )

    df = pd.read_csv(csv_path)

    required_cols = {user_id_col, name_col, city_col, country_col, interests_col}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"CSV is missing required columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    users: list[User] = []
    skipped = 0

    for _, row in df.iterrows():
        try:
            user = User(
                user_id=str(row[user_id_col]),
                name=str(row[name_col]),
                city=str(row[city_col]),
                country=str(row[country_col]),
                interests=_parse_interests(row[interests_col]),
            )
            users.append(user)
        except Exception as exc:  # noqa: BLE001 - intentionally broad, see docstring
            skipped += 1
            logger.warning("Skipping invalid row (user_id=%s): %s", row.get(user_id_col), exc)

    logger.info("Loaded %d users (%d skipped) from %s", len(users), skipped, csv_path)
    return users