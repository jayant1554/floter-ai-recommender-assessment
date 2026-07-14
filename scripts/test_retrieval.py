import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")

from src.ingestion import load_users
from src.retrieval.candidate_gen import CandidateGenerator

users = load_users("data/Assessment_TwitterDataset.csv")
gen = CandidateGenerator(users)

target = users[22]
candidates = gen.get_candidates(target, k=100)

print(f"Target: {target.user_id} ({target.city}, {target.country}) - {target.interests}")
print(f"Top 5 candidates:")
for sc in candidates[:5]:
    print(f"  {sc.user.user_id}: score={sc.score:.3f} ({sc.user.city}, {sc.user.country}) - {sc.user.interests}")