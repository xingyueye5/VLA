# CFPO-VLA · X-VLA 接入 Dry-Run 分析

> 本文档在真正下载权重、装依赖、写 v_θ 服务前，先把 X-VLA 内部接口、张量形状、
> flow-matching 约定、维度不匹配等**全部搞清**，避免接入后返工。
>
> **状态**：基于 lerobot 主分支源码 (2026-08-04) 的静态分析。未运行验证的项在 §8 列出，
> 待 GPU 实例可用后逐条 dry-run。

---

## 1. Checkpoint 元数据

- HF repo: `lerobot/xvla-libero`（走 hf-mirror.com 可下）
- 权重: `model.safetensors`，约 **3.52 GB**
- 依赖: `pip install "lerobot[xvla]"` + `transformers[florence]`
- 加载入口: `lerobot.policies.xvla.modeling_xvla.XVLAPolicy.from_pretrained(model_id)`
- 论文: X-VLA (arXiv:2510.10274), soft-prompt cross-embodiment transformer
- 参考实现: https://github.com/2toinf/X-VLA

## 2. 配置关键字段（来自实际 config.json）

| 字段 | 值 | 备注 |
|---|---|---|
| `action_mode` | `"ee6d"` | 走 `EE6DActionSpace`, 内部 20 维 |
| `chunk_size` | **30** | 一次预测 30 步动作（我们之前用 H=16 需重新确认） |
| `n_action_steps` | 30 | 消耗动作步数 |
| `max_state_dim` | 20 | proprio pad 到 20 维 |
| `num_denoising_steps` | 10 | 生成时欧拉步数 |
| `num_image_views` | 3 | 两个真实相机 + 一个 empty_camera |
| `empty_cameras` | 1 | 用零图占位，用于 soft-prompt 机制 |
| `num_domains` | 30 | 跨具身 domain-id 数量，LIBERO 用某个固定 id |
| `tokenizer_name` | `facebook/bart-large` | 语言 tokenizer |
| `use_proprio` | True | 使用本体状态 |
| VLM backbone | Florence-2 (base) | vision encoder + BART-like text encoder-decoder |

## 3. 输入 / 输出约定

### 3.1 config 里的 input_features

```
observation.images.image         (3, 256, 256)  第一视角相机
observation.images.image2          (3, 256, 256)  第二视角相机
observation.images.empty_camera_0  (3, 224, 224)  零填充占位
observation.state           (8,)raw proprio
```

### 3.2 config 里的 output_features

```
action  (20,)   -- 但注意见 §4 的关键矛盾
```

### 3.3 XVLAPolicy.forward 需要的 batch 字段

由 `_build_model_inputs` 收集：
- `OBS_LANGUAGE_TOKENS`  language 已 tokenize 好的 input_ids
- `OBS_STATE`       proprio 状态
- 多个 image key（按 config.image_features 匹配）
- 可选 `domain_id`（不给则默认 0）

## 4. 维度关键矛盾 ⚠

- HF 数据集 `HuggingFaceVLA/libero` 和 `lerobot/libero`: action=7 维（axis-angle格式）
- config `output_features.action.shape` = [20]
- `EE6DActionSpace.dim_action` = 20，布局:
  ```
  [xyz(3), rot6d(6), gripper(1)]  ×  2  # 双手 pair (0-9, 10-19)
  gripper_idx = (9, 19)
  ```
- LIBERO 单臂：**第 10-19 索引全为 0**，第 9 索引才是有效 gripper
- LIBERO axis-angle → EE6D 20 维转换：源码里**没找到显式实现** ⚠

**含义**：训练时的 action 转换发生在何处仍需验证（见 §8）。可能是：
- (a) 训练脚本另有一层转换
- (b) 数据集在 dataloader 里做转换
- (c) 需要用户自己转（写入 batch 前）

推理侧的转换是明确的：
```
XVLARotation6DToAxisAngleProcessorStep:  (20维 EE6D) → (7维 axis-angle)
  action[:, :3]   -> target_eef
  action[:, 3:9]-> rotate6d_to_axis_angle -> axis_angle (3)
  action[:, 9:10] -> gripper (再阈值化到 {-1, 1})
```

## 5. Flow-Matching 约定（与方案不同！）

### 5.1 X-VLA 实际约定（源码 modeling_xvla.py L217-233）

线性路径参数化：

```
a_t = t * ε + (1 - t) * a,    t ∈ [0, 1]
```

- t=0 → 干净动作 a
- t=1 → 纯噪声 ε
- 训练 forward 时 `t` 从 (0, 1) 随机采样并按 batch 内均匀分布：
  `t = (rand(1) + arange(B)/B) mod (1 - 1e-5)`

生成（L256-271）：

```
x1 ~ N(0, I)         # t=1 起点
action ← zeros_like(x1)         # 会被迭代更新
for i in range(steps, 0, -1):   # t: steps/steps → 1/steps
    t = i / steps
    x_t = x1 * t + action * (1 - t)
    action = transformer(action_with_noise=x_t, t=t, ...)
    # 注: transformer 直接输出 x0-prediction (预测干净 action)
```

### 5.2 与方案约定的映射（方案 01 §9）

方案约定（velocity prediction）：

```
a_τ = (1-τ) * ε + τ * a,   τ ∈ [0, 1]
v_θ ≈ a - ε
ℓ_θ = ||v_θ(a_τ, τ) - (a - ε)||²
```

X-VLA 约定（x0-prediction，t 反向）：

```
a_t = t * ε + (1-t) * a,   t ∈ [0, 1] # 注意 t 与方案 τ 反向
f_θ(a_t, t) ≈ a  # 预测干净动作 x0
ℓ_θ = ||f_θ(a_t, t) - a||²         # (加 X-VLA 的分维权重)
```

**两者关系**：`t_xvla = 1 - τ_方案`，且

$$
v_θ(a_τ, τ) = \frac{f_θ(a_t, t) - ε}{... }
$$

在线性路径下两者可解析互换。**代码原生走 x0**，避免额外换算引入数值误差；
**方案文档补一节说明两种约定的等价性**（TODO：见 §9）。

## 6. Loss 分维结构（EE6D）

`EE6DActionSpace.compute_loss` (action_hub.py L133-158)：

```
gripper 通道 (idx 9, 19):
    BCE(pred_logit, target) × GRIPPER_SCALE(1.0)

xyz 通道 (idx 0-2, 10-12):
    MSE(pred, target) × XYZ_SCALE(500.0)

rot6d 通道 (idx 3-8, 13-18):
  MSE(pred, target) × ROT_SCALE(10.0)

preprocess: 训练/生成前把 gripper 位置置零，flow-matching 只作用于连续维度
postprocess: 生成后对 gripper 位置做 sigmoid（推理端）
```

**对方案的关键影响**：
- 隐式 reward `r_θ(s,a) = (β/2)·(ℓ_ref - ℓ_θ)` 里的 ℓ **不是单一 MSE**
- 直接方案：只用 xyz+rot 的 MSE 部分（gripper 单独处理为二分类偏好或直接跳过）
- 或统一：全部三项按 X-VLA 权重加权后作为 ℓ；须验证数值稳定性

## 7. 对我们已有工作的影响

| 已实现代码 | 影响 | 处理 |
|---|---|---|
| `counterfactual.py` A~E | 假设 7 维 raw axis-angle | 保留；生成侧仍在 7 维空间做，评估/reward 时再转 20 维 |
| `flow_negative.py` F1 | 用 `a_τ=(1-τ)ε+τa` 约定 | 独立成立（不依赖 X-VLA），保留 |
| `flow_negative.py` F2 接口 | 假设 velocity prediction | **需重写**为 x0-prediction + t 反向 |
| chunk_size=16 | X-VLA 用 30 | 需要调整为 30，或在 30 内取子片段 |
| gripper {-1,+1} MSE | X-VLA 用 BCE + sigmoid | 生成侧不变；接入 X-VLA loss 时需转 {0,1} 并用 BCE 项 |

## 8. 仍未确认、需 GPU dry-run 的点 🚧

1. **7 维 axis-angle → 20 维 EE6D 训练时转换在哪**（§4）
   - 查询 `lerobot.datasets.lerobot_dataset.LeRobotDataset(lerobot/libero)` 返回的 action 究竟是 7 维还是 20 维
   - 若是 7 维，找出训练脚本 `examples/train_xvla.py` 或 wrapper 里的转换步骤

2. **`predict_action_chunk` 返回张量形状与 dtype**
   - 期望 `(B, 30, 20)` or `(B, 30, 7)`？
   - 若是 20，说明返回的是模型 raw 输出，需自己接 postprocessor
   - 若是 7，说明 policy 内部已 postprocess 过

3. **`self.model.transformer` 是否可单独调用**（不走完整 pipeline）
   - 目标：直接从 `(x_t, t, cond)` 得到 `x0-prediction`，用于 F2 和隐式 reward
   - 需验证 `enc = forward_vlm(...)` 的输出能否缓存后复用（同一 obs 下多次 flow 前向只跑一次 VLM）

4. **`n_obs_steps=1` 下 batch 里图像/state 的确切 shape 约定**
   - image: `(B, C, H, W)` 还是 `(B, T=1, C, H, W)`？（`_prepare_images` 里有 `ndim==5` 分支）

5. **language token 从哪里来**
   - `OBS_LANGUAGE_TOKENS` 由谁生成？tokenizer + task_index 映射到具体 instruction？
   - LIBERO 每个 task 的 language 字符串在 `meta/tasks.parquet` 里

6. **domain_id 对 LIBERO 应该是几**
   - `num_domains=30`，LIBERO 用其中哪个索引？影响 soft prompt 选择

7. **fp16 / bf16 推理下的数值一致性**
   - 24GB 卡上跑 fp16 是必须的；需验证 fp16 下 ℓ 差异是否稳定

8. **一次 v_θ 前向的实际耗时**
   - 决定 F2 生成和 hard mining 的可行 batch/K 大小
   - 目标：单前向 < 100ms（24GB fp16 应能达到）

## 9. TODO：方案文档对齐

要在 `01_当前方案.md` §9-10 之后加一节 **§9bis "关于两种等价参数化"**，说明：

- 方案文档在数学讲解中保留 velocity + τ∈[0,1] 数据端约定（更贴近 flow matching 教材）
- 代码实现走 X-VLA 原生 x0-prediction + t 反向
- 给出两者互换公式与代码分界（v_θ 服务返回 x0，上层 reward 计算已知这一点）

## 10. 阶段结论

**在 GPU 实例可用前，可以在无卡机继续做的**：
- 完善 A~E 的批量生成 pipeline（不依赖 checkpoint）
- 落盘 sidecar preference parquet
- 完成方案 §9bis 的对齐性说明
- 起草 `v_theta_service.py` 的**接口签名**（不写实现体），把上下游约定固定下来

**必须在 GPU 实例上做的**：
- 装 lerobot[xvla]，实际加载 checkpoint
- 用一条真数据跑完整 forward 与 predict_action_chunk，落地 §8 的 8 个未确认点
- 在 24GB 卡上验证 fp16 前向耗时
- 完成 `v_theta_service.py` 的具体实现体
