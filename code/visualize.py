"""
CFPO-VLA 反事实动作可视化 —— 动作 7 通道曲线 (正 vs 负叠加)
=============================================================
对给定的专家动作块 a+ 与反事实负动作 a-, 逐通道叠加绘制随时间的曲线,
用于人工判断负动作是"合理但更差的 hard negative"还是"垃圾/OOD"。

产出两种形式:
  - PNG  (matplotlib): 便于快速浏览
  - HTML (plotly):     可交互缩放/悬停查看数值

通道约定 (LIBERO / Panda, 7-dim):
  0 dx, 1 dy, 2 dz, 3 drx, 4 dry, 5 drz, 6 gripper{-1,+1}
"""
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")  # 无显示环境
import matplotlib.pyplot as plt

CHANNEL_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
GRIPPER_DIM = 6


def _diff_mask(a_pos, a_neg, tol=1e-6):
    """逐通道逐帧: 正负是否不同 (True=有改动)。"""
    return np.abs(a_pos - a_neg) > tol


# ----------------------------------------------------------------------
# PNG (matplotlib)
# ----------------------------------------------------------------------
def plot_channels_png(a_pos, a_neg, out_path, title="", extra_metrics=None):
    """
    7 通道叠加曲线保存为 PNG。
    a_pos, a_neg: (H,7) numpy。extra_metrics: dict, 显示在总标题。
    """
    H = len(a_pos)
    t = np.arange(H)
    fig, axes = plt.subplots(7, 1, figsize=(10, 12), sharex=True)

    for c in range(7):
        ax = axes[c]
        is_grip = (c == GRIPPER_DIM)
        if is_grip:
            ax.step(t, a_pos[:, c], where="post", color="C0", lw=2, label="expert a+")
            ax.step(t, a_neg[:, c], where="post", color="C3", lw=2, ls="--", label="counterfactual a-")
            ax.set_ylim(-1.4, 1.4)
        else:
            ax.plot(t, a_pos[:, c], color="C0", lw=2, marker="o", ms=3, label="expert a+")
            ax.plot(t, a_neg[:, c], color="C3", lw=2, ls="--", marker="x", ms=4, label="counterfactual a-")

        # 高亮有改动的帧
        mask = _diff_mask(a_pos[:, c], a_neg[:, c])
        for i in np.where(mask)[0]:
            ax.axvspan(i - 0.5, i + 0.5, color="orange", alpha=0.12, lw=0)

        ax.set_ylabel(CHANNEL_NAMES[c], rotation=0, ha="right", va="center", fontsize=11)
        ax.grid(True, alpha=0.3)
        if c == 0:
            ax.legend(loc="upper right", fontsize=9)

    axes[-1].set_xlabel("frame (within chunk)")
    sup = title
    if extra_metrics:
        sup += "  |  " + "  ".join("%s=%s" % (k, v) for k, v in extra_metrics.items())
    fig.suptitle(sup, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


# ----------------------------------------------------------------------
# HTML (plotly)
# ----------------------------------------------------------------------
def plot_channels_html(a_pos, a_neg, out_path, title="", extra_metrics=None):
    """7 通道叠加曲线保存为交互式 HTML。"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    H = len(a_pos)
    t = list(range(H))
    fig = make_subplots(rows=7, cols=1, shared_xaxes=True,
                         subplot_titles=CHANNEL_NAMES, vertical_spacing=0.03)

    for c in range(7):
        is_grip = (c == GRIPPER_DIM)
        shape = "hv" if is_grip else "linear"
        fig.add_trace(go.Scatter(x=t, y=a_pos[:, c].tolist(), name="expert a+",
                                 line=dict(color="royalblue", width=2, shape=shape),
                                 legendgroup="pos", showlegend=(c == 0)),
                      row=c + 1, col=1)
        fig.add_trace(go.Scatter(x=t, y=a_neg[:, c].tolist(), name="counterfactual a-",
                                 line=dict(color="crimson", width=2, dash="dash", shape=shape),
                                 legendgroup="neg", showlegend=(c == 0)),
                      row=c + 1, col=1)

    sup = title
    if extra_metrics:
        sup += "  |  " + "  ".join("%s=%s" % (k, v) for k, v in extra_metrics.items())
    fig.update_layout(height=1200, width=950, title_text=sup,
                      hovermode="x unified", template="plotly_white")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def visualize_pair(a_pos, a_neg, out_stem, title="", extra_metrics=None):
    """同时产出 PNG 和 HTML。out_stem 为不含扩展名的路径前缀。"""
    png = plot_channels_png(a_pos, a_neg, out_stem + ".png", title, extra_metrics)
    html = plot_channels_html(a_pos, a_neg, out_stem + ".html", title, extra_metrics)
    return png, html
