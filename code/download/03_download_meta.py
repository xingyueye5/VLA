import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download
import json

repo = "lerobot/libero"
local = "/root/autodl-fs/VLA/data/lerobot_libero"
os.makedirs(local, exist_ok=True)

for fn in ["meta/info.json", "meta/tasks.parquet", "meta/stats.json"]:
    p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset", local_dir=local)
    print("downloaded:", p)

info = json.load(open(os.path.join(local, "meta/info.json")))
print("\n=== info.json keys ===", list(info.keys()))
for k in ["robot_type","total_episodes","total_frames","total_tasks","fps","chunks_size","data_path","video_path"]:
    print("  ", k, "=", info.get(k))
print("\n=== features ===")
feats = info.get("features", {})
for name, spec in feats.items():
    print("  %-32s dtype=%s shape=%s" % (name, spec.get("dtype"), spec.get("shape")))
