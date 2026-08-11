"""
CFPO-VLA 反事实负动作生成 —— 第一版原型
================================================
基于 LeRobot/LIBERO (lerobot/libero) 的成功专家示范, 从专家 action chunk a+
自动构造结构化反事实负动作 a-.

action 维度 (LIBERO/Panda, 7-dim):
[0]dx [1]dy [2]dz [3]drx [4]dry [5]drz [6]gripper{-1:open,+1:close}

负动作类型 (方案5节):
A 同轨迹时间错位 time_shift_negative
B 局部方向反转   partial_direction_flip
C Gripper时序    gripper_timing_shift
D 动作块时序     temporal_structure_negative (swap/freeze/copy/dropwarp)
E 相似状态跨样本 cross_state_negative (需 build_state_index)
F Flow-space     见 flow_negative.py (逆向 flow-matching)
筛选(方案6节): 范围 / 归一化距离 / 平滑度(jerk)
"""
import numpy as np

GRIPPER_DIM = 6
MOTION_DIMS = slice(0, 6)


def normalized_distance(a_pos, a_neg, act_range):
    scale = np.maximum(act_range, 1e-6)
    diff = (a_pos - a_neg) / scale
    return float(np.sqrt((diff ** 2).sum(axis=-1)).mean())


def jerk(a):
    m = a[:, MOTION_DIMS]
    if len(m) < 3:
        return 0.0
    d2 = m[2:] - 2 * m[1:-1] + m[:-2]
    return float((d2 ** 2).sum(axis=-1).mean())


def within_range(a_neg, act_min, act_max, tol=1e-3):
    return bool((a_neg >= act_min - tol).all() and (a_neg <= act_max + tol).all())


def time_shift_negative(chunk_start, H, traj, delta):
    """用同轨迹 delta 帧后的动作块替换; 越界返回 None。"""
    T = len(traj)
    src = chunk_start + delta
    if src < 0 or src + H > T:
        return None
    return traj[src:src + H].copy()


def partial_direction_flip(a_pos, dims, t0, t1, blend=0):
    """反转 dims 维、[t0,t1) 段符号(不动 gripper); blend>0 边界线性平滑衔接。"""
    a_neg = a_pos.copy()
    for d in dims:
        assert d != GRIPPER_DIM
    a_neg[t0:t1, dims] = -a_neg[t0:t1, dims]
    if blend > 0:
        H = len(a_pos)
        for d in dims:
            lo = max(0, t0 - blend)
            for k, i in enumerate(range(lo, t0)):
                w = (k + 1) / (t0 - lo + 1)
                a_neg[i, d] = (1 - w) * a_pos[i, d] + w * (-a_pos[i, d])
            hi = min(H, t1 + blend)
            for k, i in enumerate(range(t1, hi)):
                w = (k + 1) / (hi - t1 + 1)
                a_neg[i, d] = (1 - w) * (-a_pos[i, d]) + w * a_pos[i, d]
    return a_neg


def gripper_timing_shift(a_pos, shift):
    """gripper 通道平移 shift 帧(正=提前,负=延后), 运动维不变, 端点填充。"""
    a_neg = a_pos.copy()
    g = a_pos[:, GRIPPER_DIM]
    a_neg[:, GRIPPER_DIM] = np.roll(g, -shift)
    if shift > 0:
        a_neg[-shift:, GRIPPER_DIM] = g[-1]
    elif shift < 0:
        a_neg[:-shift, GRIPPER_DIM] = g[0]
    return a_neg


def find_gripper_transitions(traj, thresh=0.5):
    g = traj[:, GRIPPER_DIM]
    return list(np.where(np.abs(np.diff(g)) > thresh)[0] + 1)


def temporal_swap(a_pos, seg_len=4, rng=None):
    rng = rng or np.random.default_rng()
    H = len(a_pos)
    if H < 2 * seg_len:
        return None
    i = int(rng.integers(0, H - 2 * seg_len + 1))
    a_neg = a_pos.copy()
    s1 = a_neg[i:i + seg_len].copy()
    s2 = a_neg[i + seg_len:i + 2 * seg_len].copy()
    a_neg[i:i + seg_len] = s2
    a_neg[i + seg_len:i + 2 * seg_len] = s1
    return a_neg


def temporal_freeze(a_pos, seg_len=4, rng=None):
    rng = rng or np.random.default_rng()
    H = len(a_pos)
    if H < seg_len:
        return None
    i = int(rng.integers(0, H - seg_len + 1))
    a_neg = a_pos.copy()
    a_neg[i:i + seg_len] = a_pos[i]
    return a_neg


def temporal_copy(a_pos, seg_len=4, rng=None):
    rng = rng or np.random.default_rng()
    H = len(a_pos)
    if H < seg_len + 1:
        return None
    src = int(rng.integers(0, H - seg_len + 1))
    dst = int(rng.integers(0, H - seg_len + 1))
    a_neg = a_pos.copy()
    a_neg[dst:dst + seg_len] = a_pos[src:src + seg_len]
    return a_neg


def temporal_dropwarp(a_pos, seg_len=4, rng=None):
    rng = rng or np.random.default_rng()
    H = len(a_pos)
    if H < seg_len + 2:
        return None
    i = int(rng.integers(1, H - seg_len))
    kept = np.concatenate([a_pos[:i], a_pos[i + seg_len:]], axis=0)
    src_t = np.linspace(0, 1, len(kept))
    dst_t = np.linspace(0, 1, H)
    a_neg = np.empty_like(a_pos)
    for d in range(a_pos.shape[1]):
        a_neg[:, d] = np.interp(dst_t, src_t, kept[:, d])
    a_neg[:, GRIPPER_DIM] = np.where(a_neg[:, GRIPPER_DIM] >= 0, 1.0, -1.0)
    return a_neg


def temporal_structure_negative(a_pos, mode="swap", seg_len=4, rng=None):
    fn = {"swap": temporal_swap, "freeze": temporal_freeze,
                "copy": temporal_copy, "dropwarp": temporal_dropwarp}[mode]
    return fn(a_pos, seg_len=seg_len, rng=rng)


def build_state_index(states, meta):
    """构建状态最近邻索引。meta[i] 含 {episode,frame,task,action_chunk}。"""
    states = np.asarray(states, dtype=np.float32)
    mu = states.mean(0, keepdims=True)
    sd = states.std(0, keepdims=True) + 1e-6
    return {"states": states, "norm": (states - mu) / sd, "mu": mu, "sd": sd, "meta": meta}


def cross_state_negative(query_state, index, self_episode, min_frame_gap=15,
                                                    prefer_diff_task=True, topk=20, rng=None):
    """找相似状态取其真实动作块作 a- (方案5.5)。返回 (chunk, meta) 或 (None,None)。"""
    rng = rng or np.random.default_rng()
    q = (np.asarray(query_state, dtype=np.float32).reshape(1, -1) - index["mu"]) / index["sd"]
    d = np.sqrt(((index["norm"] - q) ** 2).sum(axis=1))
    order = np.argsort(d)
    cand = []
    for j in order:
        m = index["meta"][int(j)]
        if m["episode"] == self_episode and abs(m.get("frame", 10 ** 9)) < min_frame_gap:
            continue
        cand.append(int(j))
        if len(cand) >= topk:
            break
    if not cand:
        return None, None
    if prefer_diff_task:
        q_task = index["meta"][int(order[0])].get("task")
        diff = [j for j in cand if index["meta"][j].get("task") != q_task]
        pool = diff if diff else cand
    else:
        pool = cand
    pick = pool[int(rng.integers(0, len(pool)))]
    m = index["meta"][pick]
    return np.asarray(m["action_chunk"], dtype=np.float32), m
