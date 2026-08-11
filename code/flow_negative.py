"""
CFPO-VLA 类型 F: 逆向 Flow-Matching 负样本生成
==================================================
动机(用户提出): 手工 corrupt 的负动作可能"很假/OOD"。改用 flow-matching 的
线性路径, 让负动作落在基础策略真正可表示的流形附近, 只被推向次优邻域,
从而"更符合事实、不假"。

线性路径(方案第9节): a_tau = (1-tau)*eps + tau*a, 目标速度 u = a - eps

F1 regenerate_negative:  无需 checkpoint 的自洽版。
   将 a+ 逆向加噪到中间时刻 tau0, 再用"带偏置的近似速度场"积分回 1。
F2 regenerate_negative_with_policy:  需真实 flow policy v_theta 的完整版。
   用真实 v_theta 积分, 中途注入偏置, 得到模型自身认为合理的次优动作。

两者都: gripper 积分后二值化; 输出天然平滑(无手工 corrupt 尖角)。
"""
import numpy as np

GRIPPER_DIM = 6
MOTION_DIMS = slice(0, 6)


def _binarize_gripper(a):
    a = a.copy()
    a[:, GRIPPER_DIM] = np.where(a[:, GRIPPER_DIM] >= 0, 1.0, -1.0)
    return a


def regenerate_negative(a_pos, tau0=0.6, n_steps=10, bias=None, noise_scale=1.0, rng=None):
    """
    F1: 部分去噪重生(无需 checkpoint)。
      1) eps~N(0,I), 逆向加噪 x=(1-tau0)*eps+tau0*a_pos;
      2) 从 tau0 欧拉积分到 1, 速度=(a_pos-eps)+bias_dir;
      3) gripper 二值化。
    tau0 越大越靠近 clean(偏离越小), 常用 0.5~0.7; noise_scale=0 退化为 a_pos。
    """
    rng = rng or np.random.default_rng()
    H, D = a_pos.shape
    eps = rng.standard_normal((H, D)).astype(np.float32) * noise_scale
    x = (1.0 - tau0) * eps + tau0 * a_pos
    v_gt = a_pos - eps
    if bias is None:
        b = rng.standard_normal((H, D)).astype(np.float32)
        b[:, GRIPPER_DIM] = 0.0
        b /= (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
        amp = 0.5 * np.abs(a_pos[:, MOTION_DIMS]).mean() + 1e-3
        bias_dir = b * amp
    else:
        bias_dir = np.broadcast_to(np.asarray(bias, np.float32), (H, D)).copy()
    v = v_gt + bias_dir
    dt = (1.0 - tau0) / n_steps
    for _ in range(n_steps):
        x = x + dt * v
    return _binarize_gripper(x.astype(np.float32))


def regenerate_negative_with_policy(a_pos, v_theta, tau0=0.6, n_steps=10, cond=None, bias=None, rng=None):
    """
    F2: 用真实 flow policy v_theta(x,tau,cond)->(H,7) 重生(需 checkpoint)。
    从 a_pos 逆噪到 tau0, 用真实速度场+可选 bias 积分回 1,
    得到模型自身认为合理的次优动作(真正在策略支持集内)。
    """
    rng = rng or np.random.default_rng()
    H, D = a_pos.shape
    eps = rng.standard_normal((H, D)).astype(np.float32)
    x = (1.0 - tau0) * eps + tau0 * a_pos
    dt = (1.0 - tau0) / n_steps
    tau = tau0
    for _ in range(n_steps):
        v = np.asarray(v_theta(x, tau, cond), dtype=np.float32)
        if bias is not None:
            v = v + np.broadcast_to(np.asarray(bias, np.float32), (H, D))
        x = x + dt * v
        tau += dt
    return _binarize_gripper(x.astype(np.float32))
