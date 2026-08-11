# -*- coding: utf-8 -*-
import os, glob
import numpy as np
import pandas as pd
import counterfactual as cf

np.set_printoptions(precision=3, suppress=True, linewidth=120)

DATA = "/root/autodl-fs/VLA/data/lerobot_libero/data/chunk-000"
files = sorted(glob.glob(os.path.join(DATA, "*.parquet")))
print("parquet files:", len(files))

# 读入若干文件, 拼成 episode 字典
episodes = {}   # ep_idx -> (T,7) action array
task_of = {}
for f in files:
    df = pd.read_parquet(f)
    for ep in df["episode_index"].unique():
        sub = df[df["episode_index"] == ep].sort_values("frame_index")
        episodes[int(ep)] = np.stack(sub["action"].to_numpy()).astype(np.float32)
        task_of[int(ep)] = int(sub["task_index"].iloc[0])
print("total episodes loaded:", len(episodes))

# 全局动作范围(用于归一化 & 范围过滤), 取所有帧的 min/max
allacts = np.concatenate(list(episodes.values()), axis=0)
act_min = allacts.min(0)
act_max = allacts.max(0)
act_range = act_max - act_min
print("action min:", act_min)
print("action max:", act_max)

# 选一条含 gripper 翻转的 episode
target_ep = None
for ep, traj in episodes.items():
    tr = cf.find_gripper_transitions(traj)
    if tr:
        target_ep = ep
        break
traj = episodes[target_ep]
trans = cf.find_gripper_transitions(traj)
print("\n=== chosen episode %d (task %d), len=%d, gripper transitions at %s ==="
      % (target_ep, task_of[target_ep], len(traj), trans[:5]))

# 取一个跨越 gripper 翻转的动作块 a+
H = 16
g0 = trans[0]
start = max(0, g0 - H // 2)
start = min(start, len(traj) - H)
a_pos = traj[start:start + H].copy()
print("\nchunk start=%d, H=%d  (covers gripper transition at frame %d)" % (start, H, g0))
print("a+ gripper channel:", a_pos[:, cf.GRIPPER_DIM])

def report(name, a_neg):
    if a_neg is None:
        print("  [%s] -> None (无法构造)" % name); return
    d = cf.normalized_distance(a_pos, a_neg, act_range)
    j_pos = cf.jerk(a_pos); j_neg = cf.jerk(a_neg)
    inrange = cf.within_range(a_neg, act_min, act_max)
    print("  [%-22s] norm_dist=%.3f  jerk(pos=%.4f -> neg=%.4f)  in_range=%s"
          % (name, d, j_pos, j_neg, inrange))
    return a_neg

print("\n=== 生成反事实负动作并评估 ===")
# 类型 A: 同轨迹时间错位 (delta=+20 帧)
report("A time_shift(+20)", cf.time_shift_negative(start, H, traj, delta=20))
report("A time_shift(-15)", cf.time_shift_negative(start, H, traj, delta=-15))

# 类型 B: 局部方向反转 (反转 xy 平移, 块中段)
nb = cf.partial_direction_flip(a_pos, dims=[0, 1], t0=H//4, t1=3*H//4)
report("B flip xy[mid]", nb)
print("     a+ dx:", a_pos[:, 0]); print("     a- dx:", nb[:, 0])

# 类型 C: gripper 时序扰动 (提前 4 帧闭合 / 延后 4 帧)
ncp = cf.gripper_timing_shift(a_pos, shift=4)
report("C gripper_early(+4)", ncp)
print("     a+ gripper:", a_pos[:, cf.GRIPPER_DIM])
print("     a- gripper:", ncp[:, cf.GRIPPER_DIM])
ncn = cf.gripper_timing_shift(a_pos, shift=-4)
report("C gripper_late(-4)", ncn)
print("     a- gripper:", ncn[:, cf.GRIPPER_DIM])

print("\n=== 说明 ===")
print("norm_dist: 归一化正负距离. 太小=无信息, 太大=trivial. B/C 应落在中间区间.")
print("jerk: 平滑度. B 反转会略增 jerk; C 只动 gripper, 运动维 jerk 不变 -> 更自然的 hard negative.")
