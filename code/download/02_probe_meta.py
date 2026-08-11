import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import HfApi
api = HfApi(endpoint="https://hf-mirror.com")
repo = "lerobot/libero"
files = api.list_repo_files(repo, repo_type="dataset")
meta = [f for f in files if f.startswith("meta") or f.endswith(".json") or f.endswith(".jsonl")]
print("META FILES:")
for f in meta:
    print("  ", f)
data = [f for f in files if f.startswith("data/")]
print("num data parquet:", len(data))
print("first data:", data[0] if data else None, "last:", data[-1] if data else None)
videos = [f for f in files if "video" in f.lower() or f.endswith(".mp4")]
print("num video-ish files:", len(videos))
if videos:
    print("  sample video path:", videos[0])
