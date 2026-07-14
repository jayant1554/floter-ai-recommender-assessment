"""
Stage 3 — Offline Verification & Pipeline Integration Test.

Hardcodes a dummy "self" user (interests + city/country reflecting the
candidate), hits the LIVE running API via requests (not by importing the
pipeline directly -- this is an integration test of the actual served API,
not a unit test of the underlying functions), and writes the response to
test_candidates.csv.

Prerequisite: the API must already be running, e.g.:
    uvicorn src.api.main:app --reload

Run with:
    python -m scripts.generate_test_user
"""

from __future__ import annotations

import csv
import logging
import sys

import requests

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

API_URL = "http://127.0.0.1:8000/recommend"
OUTPUT_PATH = "test_candidates.csv"

# Dummy "self" test user: interests and location reflecting the candidate
# (backend/ML/data engineering, based in Delhi, India). Adjust freely --
# this is meant to be a realistic profile, not literal personal data.
TEST_USER = {
    "user_id": "test_self",
    "name": "Test Candidate",
    "city": "Delhi",
    "country": "India",
    "interests": ["technology", "machine learning", "data engineering"],
}


def main() -> None:
    logger.info("POSTing test user to %s ...", API_URL)
    try:
        response = requests.post(API_URL, json=TEST_USER, timeout=10)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        logger.error(
            "Could not connect to %s -- is the API running? "
            "Start it with: uvicorn src.api.main:app --reload",
            API_URL,
        )
        sys.exit(1)
    except requests.exceptions.HTTPError as exc:
        logger.error("API returned an error: %s", exc)
        sys.exit(1)

    data = response.json()
    recommendations = data["recommendations"]
    logger.info("Received %d recommendations for target_user_id=%s", len(recommendations), data["target_user_id"])

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "user_id", "name", "city", "country", "interests", "score"])
        writer.writerow([
            0,
            TEST_USER["user_id"],
            TEST_USER["name"],
            TEST_USER["city"],
            TEST_USER["country"],
            "|".join(TEST_USER["interests"]),
            "",  # target has no affinity score against themself
        ])

        for rank, rec in enumerate(recommendations, start=1):
            user = rec["user"]
            writer.writerow([
                rank,
                user["user_id"],
                user["name"],
                user["city"],
                user["country"],
                "|".join(user["interests"]),
                f"{rec['score']:.6f}",
            ])

    logger.info("Wrote %d rows (1 target + %d recommendations) to %s", len(recommendations) + 1, len(recommendations), OUTPUT_PATH)


if __name__ == "__main__":
    main()