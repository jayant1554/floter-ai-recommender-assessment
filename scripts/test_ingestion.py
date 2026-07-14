from src.ingestion import load_users, split_users

users = load_users("data/Assessment_TwitterDataset.csv")
print(f"Loaded {len(users)} users")
print(users[0])

split = split_users(users)
print(f"train={len(split.train)} val={len(split.val)} test={len(split.test)}")