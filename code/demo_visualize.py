# -*- coding: utf-8 -*-
"""对 A/B/C 三类反事实负动作生成 7 通道曲线可视化 (PNG + HTML)。"""
import os, glob
import numpy as np
import pandas as pd
import counterfactual as cf
import visualize as viz

DATA = "/root/autodl-fs/VLA/data/lerobot_libero/data/chunk-000"
OUT = "/root/autodl-fs/VLA/code/figures"

files = sorted(glob.glob(os.path.join(DATA, "*.parquet")))
episodes, task_of = {}, {}
for f in files:
    df = pd.read_parquet(f)
    for ep in df["episode_index"].unique():
        sub = df[df["episode_index"] == ep].sort_values("frame_index")
        episodes[int(ep)] = np.stack(sub["action"].to_numpy()).astype(np.float32)
        task_of[int(ep)] = int(sub["task_index"].iloc[0])

allacts = np.concatenate(list(episodes.values()), axis=0)
act_min, act_max = allacts.min(0), allacts.max(0)
act_range = act_max - act_min

# 选含 gripper 翻转的 episode
target_ep = next(ep for ep, tr in episodes.items() if cf.find_gripper_transitions(tr))
traj = episodes[target_ep]
trans = cf.find_gripper_transitions(traj)
H = 16
start = min(max(0, trans[0] - H // 2), len(traj) - H)
a_pos = traj[start:start + H].copy()
print("episode %d task %d, chunk[%d:%d], gripper transition@%d"
      % (target_ep, task_of[target_ep], start, start + H, trans[0]))

def metrics(a_neg):
    return {
        "norm_dist": "%.3f" % cf.normalized_distance(a_pos, a_neg, act_range),
        "jerk_neg": "%.4f" % cf.jerk(a_neg),
        "in_range": str(cf.within_range(a_neg, act_min, act_max)),
    }

cases = [
    ("A_time_shift+20", cf.time_shift_negative(start, H, traj, delta=20)),
    ("B_flip_xy_mid",   cf.partial_direction_flip(a_pos, dims=[0, 1], t0=H//4, t1=3*H//4)),
    ("C_gripper_early4", cf.gripper_timing_shift(a_pos, shift=4)),
    ("C_gripper_late4",  cf.gripper_timing_shift(a_pos, shift=-4)),
]

for name, a_neg in cases:
    if a_neg is None:
        print("skip", name); continue
    png, html = viz.visualize_pair(
        a_pos, a_neg, os.path.join(OUT, name),
        title="ep%d %s" % (target_ep, name), extra_metrics=metrics(a_neg))
    print("saved:", os.path.basename(png), "+", os.path.basename(html))

print("\nfigures dir:", OUT)
