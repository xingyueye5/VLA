import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import HfApi

api = HfApi(endpoint="https://hf-mirror.com")

candidates = [
    "physical-intelligence/libero",
    "HuggingFaceVLA/libero",
    "lerobot/libero",
    "lerobot/libero_spatial",
    "lerobot/libero_10",
    "lerobot/libero_object",
    "lerobot/libero_goal",
    "IPEC-COMMUNITY/libero_spatial_no_noops_lerobot",
]

for repo in candidates:
    try:
        files = api.list_repo_files(repo, repo_type="dataset")
        print("\n=== OK: %s  (files: %d) ===" % (repo, len(files)))
        for f in files[:25]:
            print("   ", f)
    except Exception as e:
        print("MISS: %s  -> %s: %s" % (repo, type(e).__name__, str(e)[:70]))
