import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download

repo = "lerobot/libero"
local = "/root/autodl-fs/VLA/data/lerobot_libero"

total = 0.0
for i in range(10):
    fn = "data/chunk-000/file-%03d.parquet" % i
    p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset", local_dir=local)
    mb = os.path.getsize(p) / 1e6
    total += mb
    print("ok: %s (%.2f MB)" % (fn, mb))
print("TOTAL %.2f MB" % total)
