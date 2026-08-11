import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import pandas as pd

repo = "lerobot/libero"
local = "/root/autodl-fs/VLA/data/lerobot_libero"

fn = "data/chunk-000/file-000.parquet"
p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset", local_dir=local)
sz = os.path.getsize(p) / 1e6
print("downloaded:", p, "(%.1f MB)" % sz)

df = pd.read_parquet(p)
print("\nrows:", len(df), "cols:", list(df.columns))
print("episodes in file:", sorted(df["episode_index"].unique())[:10], "...")
print("num episodes:", df["episode_index"].nunique())
print("tasks in file:", sorted(df["task_index"].unique()))

ep0 = df[df["episode_index"] == df["episode_index"].min()]
print("\n--- first episode: len =", len(ep0))
import numpy as np
acts = np.stack(ep0["action"].to_numpy())
print("action array shape:", acts.shape, "dtype:", acts.dtype)
print("action[:3]:\n", acts[:3])
print("action min/max per dim:\n min", acts.min(0), "\n max", acts.max(0))
