# CFPO-VLA：面向 Flow-Matching VLA 的零交互反事实偏好后训练

> **Counterfactual Flow Preference Optimization for Vision-Language-Action Models**
>
> 方案冻结版：基于 LeRobot/LIBERO 的成功专家示范，自动生成并筛选反事实负动作；在不采集失败轨迹、不训练显式 Value/Critic、不进行训练期环境交互的前提下，直接对 Flow-Matching VLA 做偏好后训练。
>
> **推荐主干：X-VLA-0.9B（LeRobot 实现）**  
> **训练数据：LeRobot/LIBERO 成功示范**  
> **主评估：LIBERO + LIBERO-Plus 鲁棒性扰动**  
> **直接方法基线：FM-only、Flow-DPO、RPRO/FlowPRO-style uniform preference**

---

## 0. 方案摘要

### 0.1 核心研究问题

现有 LeRobot/LIBERO 数据主要由成功专家示范组成。标准 Flow-Matching 行为克隆能够学习

\[
p(a\mid o,l),
\]

即“专家通常怎样做”，但它没有显式利用“哪些动作虽然看起来合理，却比专家动作更差”的反事实信息。

真实 Offline-RL 常依赖：

- 成功/失败 rollout；
- 环境 reward；
- Value / Q function；
- 人工介入与纠正；
- 在线或迭代式环境交互。

这些数据和模块的成本都较高。

本研究提出：

> **能否只从已有成功专家示范出发，自动制造高信息量的反事实负动作，并把这些相对偏好直接写入 Flow-Matching policy？**

核心目标不是训练一个额外 Reward Model 或 Critic，而是让原始 Flow policy 本身形成：

\[
a^+ \succ a^-,
\]

即在相同视觉观察与语言任务下，模型对专家动作的偏好提升应当显著高于对反事实负动作的提升。

---

### 0.2 一句话方法

对于每个专家动作块 \(a^+\)，生成一批结构化反事实动作 \(a^-\)，经过**动作自然性过滤 + Reverse-flow cycle consistency + 参考模型 hard-negative mining** 后，仅保留少量“合理但容易犯错”的负动作；随后使用基于 Flow-Matching 误差构造的隐式 reward，在**难度匹配的 flow time** 上执行 preference optimization，同时保留正动作 Flow-Matching 锚点与 proximal regularization。

训练后直接正常推理：

\[
\epsilon
\rightarrow
\text{Flow VLA}
\rightarrow
a,
\]

不需要额外 Critic，也不增加部署时的反向梯度计算。

---

## 1. 研究定位：它是不是严格的 Offline-RL？

需要在论文里准确表述。

本方法的合成负动作没有真正执行，因此没有对应的：

\[
s',\quad r,\quad G_t.
\]

所以它**不能声称学习了严格意义上的环境 \(Q(s,a)\)**。

更准确的定位是：

> **interaction-free reward-free offline reinforced fine-tuning / offline preference optimization for Flow-Matching VLA**

它位于 Offline-RL / preference-based policy improvement 的交叉区域，但没有 Bellman backup，也没有显式价值函数。

### 建议论文措辞

可以说：

- offline policy improvement；
- reward-free offline reinforced fine-tuning；
- interaction-free preference post-training；
- counterfactual preference optimization。

避免直接声称：

> “我们从合成负动作学习真实 Q function。”

---

# 2. 从第一性原理推导 Idea

## 2.1 为什么普通行为克隆不够？

成功专家数据为

\[
\mathcal D_E
=
\{(s_t,a_t^+)\},
\]

其中

\[
s_t=(o_t,l_t,q_t)
\]

包含视觉观察、语言指令和机器人本体状态。

Flow-Matching BC 的核心目标是：

\[
\mathcal L_{\rm FM}
=
\mathbb E
\left[
\left\|
v_\theta(a_\tau,\tau\mid s)
-
(a-\epsilon)
\right\|^2
\right].
\]

它告诉模型：

> “这个专家动作应该被生成。”

但没有显式告诉模型：

> “在当前状态下，这个看似合理但错误的动作为什么不应该被生成。”

因此专家数据只定义了**正方向**，没有显式定义专家动作附近的**决策边界**。

---

## 2.2 为什么不直接训练 Progress / Value Head？

原始思路有三种路线：

1. 从时间或帧对中获得 progress；
2. 学 Value Head；
3. 直接更新 Flow policy。

前两种方法都有额外中间变量：

\[
\text{trajectory}
\rightarrow
\text{progress/value}
\rightarrow
\text{policy}.
\]

其问题分别是：

### Progress 路线

利用时间顺序、帧对或相似度，可以低成本获得进度监督，但：

- 时间不等于任务价值；
- 同一任务存在停顿、回退和纠错；
- 容易学成“越晚越好”；
- 最终仍需设计如何把 progress 注入 policy。

### Value Head 路线

Value 更接近 RL，但需要：

- reward / return；
- 失败数据；
- 人工标签；
- 或可靠的 bootstrapping。

Value 学错后还会直接误导 policy。

因此若目标是：

> **最少模块 + 最低数据成本 + 直接改善 Flow policy**

最合理的是第三条路线：

\[
\boxed{\text{直接对 Flow policy 做偏好后训练}}
\]

---

## 2.3 为什么“成功专家 + 合成负动作”可能提供新信息？

假设已有专家动作：

\[
a^+.
\]

构造：

\[
a^-=\operatorname{Corrupt}(a^+).
\]

我们并不声称 \(a^-\) 一定失败，而是得到一个弱但有用的先验：

\[
a^+ \succ a^-.
\]

关键不是制造大量随机错误，而是制造：

> **位于专家/基础策略附近、形式自然、但在语义、阶段、方向或时序上更不合理的 hard negatives。**

这样的监督可以补充普通 BC 没有显式表达的局部决策边界。

---

# 3. 为什么采用 X-VLA 作为主实验载体

本方法并不依赖某个特定 VLA，只要求基础策略：

1. 使用 Flow Matching；
2. 输出连续 action chunk；
3. 能访问 Flow-Matching 训练 loss；
4. 可以微调 action-related parameters。

推荐将 **X-VLA-0.9B** 作为主实验模型，而不是把最强 \(\pi_{0.5}\) 当作唯一主干。

原因：

- X-VLA 是公开的 Flow-Matching VLA；
- LeRobot 已有 `lerobot/xvla-libero` checkpoint；
- 输入包括多视角图像、机器人状态和语言；
- 输出连续动作；
- LeRobot 实现提供标准训练和 LIBERO 评估接口；
- 模型规模明显强于轻量 SmolVLA，但不像满性能 \(\pi_{0.5}\)-LIBERO 那样容易在标准 LIBERO 上接近饱和。

### 主张方式

论文不主张：

> “我们击败 \(\pi_{0.5}\)。”

而主张：

> **在完全相同的基础 Flow-Matching VLA、数据、训练步数和可训练参数预算下，CFPO 比 FM-only、plain Flow-DPO 和 uniform RPRO 更有效。**

### 可选第二模型

为证明架构通用性，可在后期选择：

- SmolVLA：低成本跨架构验证；
- 或 \(\pi_{0.5}\)：只做少量难任务 / robustness 子集。

第二模型不是主性能赛道。

---

# 4. 数据：只使用公开成功示范构造偏好

## 4.1 原始数据

主训练数据使用：

\[
\text{LeRobot / LIBERO demonstrations}.
\]

每个时刻获得：

\[
(s_t,a_t^+),
\]

其中 \(a_t^+\) 为长度 \(H\) 的 action chunk：

\[
a_t^+
=
[a_t,a_{t+1},\ldots,a_{t+H-1}].
\]

原始成功专家动作直接作为 preferred action。

---

# 5. 反事实负动作生成

核心原则：

> **负动作要“像动作”，但“更不适合当前状态”。**

不能主要依赖大幅随机噪声，否则模型只会学 corruption detector。

对于每个 \(a^+\)，先生成候选池：

\[
\mathcal C^-(a^+)
=
\{a^-_1,\ldots,a^-_K\},
\]

第一版建议：

\[
K=8\sim16,
\]

最后只保留 \(1\sim2\) 个 hard negatives。

---

## 5.1 类型 A：同轨迹时间错位

从同一条轨迹其他时刻拿动作：

\[
a_t^-=a_{t+\Delta}^+.
\]

例如：

- 当前还在接近物体；
- 却使用后期“抬升物体”的动作。

优点：

- 动作本身来自真实专家数据；
- 幅值和平滑性自然；
- 不容易被模型仅靠低级统计特征识别。

---

## 5.2 类型 B：局部方向反转

只反转 action chunk 的部分维度、部分时间段：

\[
a^-_{j,d}
=
-a^+_{j,d}.
\]

例如：

- 左移 \(\rightarrow\) 右移；
- 上抬 \(\rightarrow\) 下压；
- 局部旋转方向反转。

不能整段全维度反转，否则过于简单。

---

## 5.3 类型 C：Gripper 时序扰动

在夹爪状态变化附近：

- 提前闭合若干帧；
- 延后闭合；
- 提前张开；
- 延后释放。

此类 negative 很适合 manipulation，因为很多失败不是方向完全错误，而是**正确动作出现在错误时间**。

---

## 5.4 类型 D：动作块时序扰动

对 chunk 做局部：

- 顺序交换；
- 小段复制；
- 小段删除后插值补齐；
- 局部 freeze；
- 小范围 time-warp。

目标是破坏阶段逻辑，而不是制造明显不连续轨迹。

---

## 5.5 类型 E：相似状态下的跨样本动作

对当前状态 \(s_t\)，使用 frozen backbone embedding 找到相似状态：

\[
s_j
=
\operatorname{NN}(s_t).
\]

再取：

\[
a_t^-=a_j^+.
\]

约束：

- 不来自同一局部时间窗口；
- 尽量来自不同任务阶段；
- 或任务语言不同。

这是非常重要的 hard negative：

> 动作本身完全真实，但并不适合当前观察。

它迫使模型真正利用：

\[
\text{视觉}+\text{语言}+\text{机器人状态},
\]

而不是只识别“不自然动作”。

---

## 5.6 类型 F：Flow-space 小扰动

可选。

不是直接在 clean action 上加任意大噪声，而是在 flow representation 或小幅 action neighborhood 中生成扰动，使其仍靠近基础策略可表示区域。

这一项放在第二阶段，不作为 MVP 必需项。

---

# 6. 负动作筛选：比“生成很多”更重要

## 6.1 范围过滤

动作必须处于合法归一化范围：

\[
a^-\in\mathcal A_{\rm valid}.
\]

---

## 6.2 正负距离过滤

定义归一化动作距离：

\[
d_i
=
d(a_i^+,a_i^-).
\]

删除：

- \(d_i\) 太小：偏好标签几乎没有信息；
- \(d_i\) 太大：negative 太离谱，变成 trivial corruption。

阈值优先用训练集距离分布的分位数，而非固定手写常数。

---

## 6.3 平滑度过滤

例如用二阶差分衡量：

\[
J(a)
=
\frac{1}{H-2}
\sum_j
\|
a_{j+1}-2a_j+a_{j-1}
\|^2.
\]

若负动作 jerk 明显超出专家动作分布，则删除。

---

## 6.4 Reverse-flow cycle consistency

这是原始方案中非常值得保留的过滤器。

对候选负动作 \(a^-\)，使用冻结参考 Flow policy 做：

\[
a^-
\xrightarrow{\text{inverse flow}}
x_{\tau_0}^-
\xrightarrow{\text{forward flow}}
\hat a^-.
\]

定义 cycle residual：

\[
e_{\rm cyc}
=
\|\hat a^- - a^-\|^2.
\]

若：

\[
e_{\rm cyc}>\delta,
\]

说明该动作处于基础 Flow 模型极不熟悉的区域，容易成为 OOD artifact，应删除。

### 注意

这里 **inverse flow 只用于数据筛选**，不是主训练模块，也不是推理模块。

---

# 7. 模型感知的 Hard-Negative Mining

这是 CFPO 相比“随机合成负动作 + Flow-DPO”的关键之一。

对于每个候选 \(a_i^-\)，利用冻结参考策略 \(\pi_{\rm ref}\) 计算正负动作的 Flow-Matching 误差：

\[
\ell_{\rm ref}^+,
\qquad
\ell_{\rm ref,i}^-.
\]

如果：

\[
\ell_{\rm ref,i}^-
\gg
\ell_{\rm ref}^+,
\]

说明参考模型已经非常容易识别这个负动作，训练价值低。

优先保留：

\[
\ell_{\rm ref,i}^-
\approx
\ell_{\rm ref}^+
\]

但同时通过前述结构规则确认其确实受到有意义的扰动。

也就是说：

> **优先训练模型当前最容易混淆的反事实动作，而不是最离谱的错误动作。**

---

## 7.1 一个实用的 hard score

可定义：

\[
h_i
=
\left|
\ell_{\rm ref,i}^-
-
\ell_{\rm ref}^+
\right|.
\]

理想 negative：

- \(h_i\) 不宜太大；
- 但也不能接近零且动作几乎没有变化。

最终可结合：

\[
\text{HardScore}_i
=
f(h_i,d_i,e_{{\rm cyc},i},J_i,\text{type}_i).
\]

第一版无需训练额外网络，只做规则排序。

---

# 8. 给不同负动作不同置信度

因为合成 \(a^-\) 没有实际 rollout 证明一定失败，所以标签是弱监督。

给每个 pair 一个：

\[
c_i\in[0,1].
\]

例如：

| Negative 类型 | 初始置信度建议 |
|---|---:|
| 明显但局部的 gripper 时序错误 | 0.9 |
| 关键方向局部反转 | 0.8 |
| 同轨迹明显阶段错位 | 0.8 |
| 中等局部扰动 | 0.6 |
| 跨样本 hard negative | 0.4–0.7 |
| 极轻微 perturbation | 0.3 |

这些不是固定真值，需要通过消融验证。

---

# 9. Flow-Matching 基础

采用从噪声到数据的线性路径：

\[
a_\tau
=
(1-\tau)\epsilon
+
\tau a,
\]

其中

\[
\epsilon\sim\mathcal N(0,I),
\qquad
\tau\in[0,1].
\]

目标条件速度为：

\[
u(a_\tau\mid a)
=
a-\epsilon.
\]

单样本 Flow-Matching regression loss：

\[
\ell_\theta(s,a;\tau,\epsilon)
=
\left\|
v_\theta(a_\tau,\tau\mid s)
-
(a-\epsilon)
\right\|^2.
\]

误差越小，表示当前模型越能够拟合该动作。

---

# 10. 为什么 Flow-Matching loss 可以构造隐式偏好

保存一份冻结参考策略：

\[
\pi_{\rm ref}.
\]

训练策略：

\[
\pi_\theta
\]

从相同 checkpoint 初始化。

定义参考相对的隐式 reward proxy：

\[
r_\theta(s,a)
=
\frac{\beta}{2}
\left(
\ell_{\rm ref}(s,a)
-
\ell_\theta(s,a)
\right).
\]

含义：

- 若当前模型比参考模型更擅长生成 \(a\)，则 \(r_\theta>0\)；
- 若当前模型比参考模型更不擅长生成 \(a\)，则 \(r_\theta<0\)。

对于：

\[
a^+\succ a^-,
\]

我们希望：

\[
r_\theta(s,a^+)
>
r_\theta(s,a^-).
\]

---

# 11. Plain Flow-DPO：直接方法基线

Flow-DPO 风格的 contrastive loss：

\[
\mathcal L_{\rm con}
=
-\log
\sigma
\left(
r_\theta(s,a^+)
-
r_\theta(s,a^-)
\right).
\]

> 注意：原始笔记中排序公式的正负顺序容易写反。这里统一采用 **preferred reward − rejected reward**，使专家动作分数高于负动作。

Plain Flow-DPO 的问题是只约束相对差异，可能出现：

\[
r^+\uparrow,\;r^-\uparrow
\]

或概率整体发生不受约束漂移。

因此 FlowPRO/RPRO 引入 proximal regularization。

---

# 12. RPRO / FlowPRO-style 稳定化骨架

对

\[
a\in\{a^+,a^-\},
\]

采用 proximal regularizer：

\[
\mathcal L_{\rm reg}
=
-
\sum_{a\in\{a^+,a^-\}}
\frac12
\left[
\log\sigma(r_\theta(s,a))
+
\log\sigma(-r_\theta(s,a))
\right].
\]

其作用是把隐式 reward 的绝对幅值限制在参考策略附近，防止 preference optimization 通过让整个动作分布异常漂移来“投机”。

同时保留正动作 SFT/FM loss：

\[
\mathcal L_{\rm SFT}
=
\ell_\theta(s,a^+).
\]

所以一个稳定的 uniform RPRO-style baseline 为：

\[
\mathcal L_{\rm uniform}
=
\lambda_{\rm con}\mathcal L_{\rm con}
+
\lambda_{\rm reg}\mathcal L_{\rm reg}
+
\lambda_{\rm SFT}\mathcal L_{\rm SFT}.
\]

---

# 13. CFPO 的第二个核心：Flow-Time Difficulty Calibration

仅仅：

\[
\text{synthetic pairs}+\text{RPRO}
\]

仍然很容易被评价为“FlowPRO 换了数据”。

因此需要真正利用 Flow Matching 的内部几何性质。

---

## 13.1 正负轨迹在 Flow time 上如何分离？

对正负动作使用**同一个噪声** \(\epsilon\) 和**同一个 flow time** \(\tau\)：

\[
a_\tau^+
=
(1-\tau)\epsilon+\tau a^+,
\]

\[
a_\tau^-
=
(1-\tau)\epsilon+\tau a^-.
\]

两者相减：

\[
a_\tau^+-a_\tau^-
=
\tau(a^+-a^-).
\]

因此：

\[
\|a_\tau^+-a_\tau^-\|
=
\tau
\|a^+-a^-\|.
\]

这个等式给出一个非常直接的性质：

- \(\tau\to0\)：正负路径几乎重合，偏好监督难以区分；
- \(\tau\to1\)：正负差异充分显现；
- easy negative 在较早 flow time 就可以区分；
- hard negative 需要更靠近 clean-action 端才能提供可靠偏好信息。

因此：

> **不同难度的偏好 pair 不应该在所有 flow time 上受到完全相同的训练权重。**

---

# 14. 最小版本的 Flow-Time 权重

定义 action-level pair distance：

\[
d_i=\|a_i^+-a_i^-\|_{\rm normalized}.
\]

flow-time 中的几何分离程度：

\[
\delta_i(\tau)=\tau d_i.
\]

希望训练集中在“可辨别但不 trivial”的区间。

一个简单形式：

\[
w_i^{\rm geo}(\tau)
=
\exp
\left[
-\frac{
(\tau d_i-\mu)^2
}{
2\sigma^2
}
\right].
\]

含义：

- \(\tau d_i\) 太小：正负基本不可辨；
- \(\tau d_i\) 太大：pair 太简单；
- 中间区域权重最高。

\(\mu,\sigma\) 通过验证集选择。

---

# 15. 推荐的增强版：Reference-Margin Calibration

比纯欧氏距离更稳妥的版本是直接使用参考模型的混淆程度。

在给定 \((\tau,\epsilon)\) 下定义：

\[
m_i^{\rm ref}(\tau)
=
\ell_{\rm ref}^-(\tau)
-
\ell_{\rm ref}^+(\tau).
\]

如果：

\[
m_i^{\rm ref}\gg0,
\]

说明 reference 已经很容易排斥 negative。

如果：

\[
m_i^{\rm ref}\approx0,
\]

说明当前 pair 对 reference 来说较难。

可以定义：

\[
w_i^{\rm ref}(\tau)
=
g(m_i^{\rm ref}(\tau)),
\]

使权重集中在中等困难区域。

### 推荐执行方式

第一版：

\[
w_i(\tau)=w_i^{\rm geo}(\tau)
\]

保证实现简单。

第二版 / 主论文增强：

\[
w_i(\tau)
=
w_i^{\rm geo}(\tau)
\cdot
w_i^{\rm ref}(\tau).
\]

这样同时利用：

1. Flow 路径的解析几何；
2. 当前基础模型真实的错误边界。

---

# 16. 最终 CFPO 损失

对于第 \(i\) 个 pair：

\[
(s_i,a_i^+,a_i^-),
\]

定义：

- \(c_i\)：pair 置信度；
- \(w_i(\tau)\)：flow-time difficulty weight。

最终：

\[
\boxed{
\mathcal L_{\rm CFPO}
=
\lambda_{\rm con}
c_iw_i(\tau)
\mathcal L_{\rm con}
+
\lambda_{\rm reg}
\mathcal L_{\rm reg}
+
\lambda_{\rm SFT}
\mathcal L_{\rm SFT}
}
\]

其中：

\[
\mathcal L_{\rm con}
=
-\log\sigma(r^+-r^-).
\]

### 三项分别解决什么？

#### \( \mathcal L_{\rm SFT} \)

保证：

> 原本专家动作仍然被正确生成。

#### \( \mathcal L_{\rm con} \)

保证：

> 当前模型相对于 reference，更偏向专家动作，而不是负动作。

#### \( \mathcal L_{\rm reg} \)

保证：

> 不允许为了拉开正负差距而把整个 Flow policy 推向奇怪区域。

#### \(c_iw_i(\tau)\)

保证：

> 只有标签较可信、当前 flow-time 信息量合适的偏好监督被重点使用。

---

# 17. 为什么这和 Flow-DPO / FlowPRO 不一样？

## Flow-DPO

主要回答：

> **已经有偏好 pair 后，怎样用 Flow-Matching error 做 DPO？**

它不负责：

- 从成功-only数据中产生 rejected action；
- 负动作是否自然；
- 哪个 negative 最有价值；
- pair 应该在哪个 flow-time 学。

---

## FlowPRO / RPRO

在 Flow-DPO 基础上解决：

> **怎样稳定地优化 Flow-Matching VLA，避免 plain DPO reward hacking？**

同时它的数据主要来自：

- 策略 rollout；
- 人工介入；
- rollback；
- 正负真实轨迹对。

---

## CFPO

重点回答：

> **没有失败轨迹、没有人工介入、没有 reward 时，怎样仅从专家数据自动诱导有用偏好，并利用 Flow Matching 的时间几何把偏好监督放到最有信息量的位置？**

所以：

\[
\boxed{
\text{CFPO创新重点不是重新发明DPO损失}
}
\]

而是：

\[
\boxed{
\text{Counterfactual Preference Induction}
+
\text{Model-aware Hard Mining}
+
\text{Flow-Time Calibration}
}
\]

优化稳定性则借鉴 FlowPRO/RPRO 的成熟设计。

---

# 18. 完整训练流程

## Stage 0：加载基础模型

推荐：

```text
lerobot/xvla-libero
```

得到参考策略：

\[
\pi_{\rm ref}.
\]

复制：

\[
\pi_\theta\leftarrow\pi_{\rm ref}.
\]

其中：

- \(\pi_{\rm ref}\)：始终冻结；
- \(\pi_\theta\)：需要后训练。

不需要先从零重新训练 X-VLA。

---

## Stage 1：建立 expert anchor pool

从 LeRobot/LIBERO 按 episode 读取：

\[
(s_t,a_t^+).
\]

不要每帧都取，可按固定 stride 抽样，并重点保留：

- gripper transition；
- 动作幅度变化较大处；
- 操作阶段转换处；
- 曲率较大处。

减少大量信息重复的静止帧。

---

## Stage 2：每个正动作生成候选负动作

对每个 \(a^+\)：

```text
time-shift negatives
direction-reversal negatives
gripper-timing negatives
temporal-structure negatives
cross-state hard negatives
(optional) flow-space negatives
```

得到 \(K=8\sim16\) 个候选。

---

## Stage 3：Rule-based naturalness filtering

依次：

1. action range；
2. normalized distance；
3. smoothness / jerk；
4. reverse-flow cycle consistency。

---

## Stage 4：Reference-aware hard mining

利用 \(\pi_{\rm ref}\)：

1. 计算正动作 FM loss；
2. 计算候选负动作 FM loss；
3. 去掉 reference 已经极容易识别的 negative；
4. 保留 \(1\sim2\) 个 hard negatives。

最终数据：

\[
\mathcal D_{\rm pref}
=
\{(s_i,a_i^+,a_i^-,c_i,\text{type}_i)\}.
\]

---

## Stage 5：CFPO preference post-training

每个 batch：

1. 采样 pair；
2. 正负动作共享同一 \(\epsilon\)；
3. 采样 \(\tau\)；
4. 构造 \(a_\tau^+,a_\tau^-\)；
5. 当前模型计算 \(\ell_\theta^+,\ell_\theta^-\)；
6. reference 计算或读取缓存的 \(\ell_{\rm ref}^+,\ell_{\rm ref}^-\)；
7. 计算 \(r^+,r^-\)；
8. 计算 \(w_i(\tau)\)；
9. 计算 CFPO loss；
10. 更新 \(\pi_\theta\)。

---

## Stage 6：正常推理

训练后：

- 不需要 reference model；
- 不需要 critic；
- 不需要 reward model；
- 不需要 inference-time gradient guidance。

直接：

\[
\epsilon
\rightarrow
v_\theta
\rightarrow
a.
\]

所以最终部署推理复杂度与基础 Flow VLA 基本一致。

---

# 19. 推荐可训练参数范围

为降低成本和避免破坏基础能力，第一版不要全参数更新 0.9B 模型。

优先：

1. action / flow head；
2. soft-prompt / domain adaptation parameters；
3. 或 action-related LoRA。

视觉和语言主干先冻结。

若第一版有效，再尝试扩大可训练参数范围。

---

# 20. 数据存储设计

无需复制原始视频。

建立 sidecar preference dataset：

```text
cfpo_libero/
├── meta.json
├── train_pairs.parquet
├── val_pairs.parquet
└── test_pairs.parquet
```

每条记录至少包含：

```text
source_episode
source_frame
task_id
positive_action
negative_action
negative_type
confidence
action_distance
smoothness_score
cycle_error
reference_margin
random_seed
```

视觉、语言和 state 仍通过 source index 从原 LeRobotDataset 读取。

---

# 21. 数据划分

必须按 **episode** 切分：

\[
D_{\rm train},
D_{\rm val},
D_{\rm test}.
\]

不能按 frame 随机切分，因为同一轨迹的相邻帧高度相关，会导致严重数据泄漏。

cross-state hard-negative 检索也必须限制在对应 split 内。

---

# 22. 主实验模型选择

## 主模型

\[
\boxed{\text{X-VLA-0.9B}}
\]

原因不是它一定最强，而是它：

- 公开；
- Flow Matching；
- LeRobot 原生支持；
- 有 LIBERO checkpoint；
- 成本与模型能力较平衡。

---

## 第二模型

只做小规模架构验证：

\[
\boxed{\text{SmolVLA}}
\]

或算力允许时：

\[
\boxed{\pi_{0.5}}.
\]

第二模型只需 3–5 个任务，无需完整 benchmark。

---

# 23. 必须包含的方法 Baselines

这是比“硬跟 \(\pi_{0.5}\) 比 SOTA”更重要的部分。

所有方法：

- 同一基础 checkpoint；
- 同一 expert data；
- 同一 preference pairs；
- 同一训练步数；
- 同一可训练参数；
- 同一 seed 尽可能保持一致。

---

## B0. Frozen Base

公开 X-VLA-LIBERO checkpoint，不继续训练。

---

## B1. FM-only Continue Training

只使用：

\[
\mathcal L_{\rm FM}.
\]

作用：

> 排除“提升只是因为额外训练步数”。

这是必需 baseline。

---

## B2. Plain Flow-DPO

相同合成偏好对，但：

- 不 hard-mine；
- \(\tau\) uniform；
- 无 CFPO time weighting；
- 使用 plain contrastive Flow-DPO。

用于判断：

> 直接把 synthetic pair 喂给 Flow-DPO 是否已经足够。

---

## B3. Uniform RPRO / FlowPRO-style

相同合成偏好对：

- 使用 RPRO 稳定化；
- 但随机选择 negatives；
- \(\tau\sim U(0,1)\)；
- 不 hard mining；
- 不 difficulty-aware weighting。

这是**最直接、最重要的 baseline**。

因为它回答：

> CFPO 的贡献是否真的超过“FlowPRO loss + synthetic data”。

---

## B4. RPRO + Hard Mining

加入：

- model-aware hard-negative selection；

但仍：

\[
\tau\sim U(0,1).
\]

---

## B5. Full CFPO

加入：

- counterfactual generation；
- naturalness filtering；
- reference-aware hard mining；
- confidence weighting；
- flow-time difficulty calibration。

---

# 24. 最关键的消融实验

至少做：

### A1. 去掉 Hard Mining

随机选 negative。

### A2. 去掉 Flow-Time Weighting

\[
w(\tau)=1.
\]

### A3. 去掉 Confidence Weight

\[
c_i=1.
\]

### A4. 去掉 Cycle Filter

测试 OOD synthetic actions 是否导致性能下降。

### A5. 只使用单一 Negative 类型

分别只用：

- direction；
- gripper；
- temporal；
- cross-state。

判断提升究竟来自什么错误结构。

---

# 25. 最低成本的机制验证

在大规模 rollout 前先做纯离线实验。

## 25.1 Preference Ranking Accuracy

在未参与训练的 pairs 上计算：

\[
P[
r_\theta(a^+)>r_\theta(a^-)
].
\]

按 negative type 分别报告。

---

## 25.2 Unseen-Corruption Generalization

训练时故意不使用一种 corruption。

例如训练不使用 chunk-order corruption，测试：

\[
a^+\succ a^-_{\rm unseen}.
\]

如果模型只能识别训练时见过的 corruption，说明方法学到的是：

> 人工扰动分类器，

而不是真正的条件动作偏好。

---

## 25.3 Flow-Time Margin Curve

计算：

\[
M(\tau)
=
r_\theta(a^+;\tau)
-
r_\theta(a^-;\tau).
\]

报告：

\[
\tau
=
0.2,\;0.4,\;0.6,\;0.8,\;1.0.
\]

这是验证核心 Flow-time 假设的关键机制图。

---

## 25.4 Reference Margin 与最佳 \(\tau\)

验证：

> pair 的参考模型难度是否与其最佳 preference-supervision flow time 相关。

如果没有这种关系，Flow-time weighting 的核心假设就需要被推翻或修改。

---

# 26. 环境实验：最省成本版本

第一轮无需完整跑 40 个任务。

选择 6 个任务：

- Spatial 2 个；
- Goal 2 个；
- Long 2 个。

覆盖：

1. 方向/位置敏感；
2. gripper 时序敏感；
3. 多阶段长时序。

只比较：

- Base；
- FM-only；
- Uniform RPRO；
- Full CFPO。

若没有稳定趋势，就停止扩展。

---

# 27. 正式主实验

如果小实验成立，再扩展到：

## 标准任务

至少完整：

\[
\text{LIBERO-Long}
\]

的 10 个任务。

再补：

- Spatial 若干；
- Goal 若干。

不必为了形式一开始就跑所有 suite。

---

# 28. 为什么 LIBERO-Plus 特别适合本方法

标准 LIBERO 的强模型成功率可能较高，难以体现小幅 policy improvement。

LIBERO-Plus 专门引入：

- object layout；
- camera viewpoint；
- robot initial state；
- language；
- lighting；
- background；
- sensor noise；

等扰动。

CFPO 的理论作用主要是：

> **通过反事实 hard negatives 学习专家轨迹附近更清晰的局部决策边界。**

因此特别应该测试：

1. robot initial state；
2. sensor noise；
3. object / scene layout；
4. 可选 camera perturbation。

### 注意

**LIBERO-Plus 主要作为 evaluation benchmark，而不是 CFPO 训练数据来源。**

训练仍然使用标准 LeRobot/LIBERO demonstrations。

---

# 29. 推荐主指标

## Task level

- Success Rate；
- Robust Success Rate；
- Relative Robustness Drop。

## Preference level

- pairwise ranking accuracy；
- unseen-corruption ranking accuracy；
- flow-time preference margin。

## Data efficiency

使用：

- 10% preference pairs；
- 25%；
- 50%；
- 100%。

注意：

这里可以保持基础 VLA 不变，只改变 CFPO 后训练所使用的偏好对数量，因此比从头训练多个低数据 VLA 便宜很多。

---

# 30. 一个非常重要的标签可信度实验

因为合成负动作没有被执行，审稿人一定会问：

> “你怎么知道 \(a^-\) 真比 \(a^+\) 差？”

解决方式不是把所有 synthetic negatives 都 rollout。

只需要做一个**诊断子集**：

- 每类随机选择少量 pair；
- 从对应 simulator state 做短程评估；
- 比较 \(a^+\) 和 \(a^-\) 对成功率 / task progress 的影响。

这些 rollout：

- 只用于验证标签质量；
- 不加入训练；
- 不改变“训练阶段零交互”的主张。

报告：

\[
P(a^+\text{优于}a^-\mid\text{negative type}).
\]

再用它校准 \(c_i\)。

---

# 31. 最低成本训练策略

## 31.1 每个正动作只保留 1–2 个 negatives

先生成 8–16 个候选，再筛选。

---

## 31.2 缓存 reference 特征

如果视觉语言 backbone 冻结，可缓存 observation representation。

---

## 31.3 缓存 reference loss

对于固定的：

\[
(s,a^+,a^-)
\]

可预生成固定随机种子下若干：

\[
(\tau,\epsilon,\ell_{\rm ref})
\]

样本，降低训练时参考模型计算成本。

主实验可保留少量在线随机采样用于避免过拟合缓存。

---

## 31.4 先只跑 6 个任务

机制不成立就不扩大。

---

# 32. 训练伪代码

```python
# ref_policy: frozen X-VLA
# policy: initialized from ref_policy
# preference_data: (state, a_pos, a_neg, confidence, metadata)

for batch in loader:
    s = batch["state"]
    a_pos = batch["a_pos"]
    a_neg = batch["a_neg"]
    confidence = batch["confidence"]

    # Positive / negative must share the same noise and flow time
    eps = torch.randn_like(a_pos)
    tau = sample_flow_time()

    x_pos = (1 - tau) * eps + tau * a_pos
    x_neg = (1 - tau) * eps + tau * a_neg

    target_pos = a_pos - eps
    target_neg = a_neg - eps

    # Current policy
    v_pos = policy(s, x_pos, tau)
    v_neg = policy(s, x_neg, tau)

    loss_theta_pos = mse(v_pos, target_pos)
    loss_theta_neg = mse(v_neg, target_neg)

    # Reference policy (or cached)
    with torch.no_grad():
        v_ref_pos = ref_policy(s, x_pos, tau)
        v_ref_neg = ref_policy(s, x_neg, tau)

        loss_ref_pos = mse(v_ref_pos, target_pos)
        loss_ref_neg = mse(v_ref_neg, target_neg)

    r_pos = 0.5 * beta * (loss_ref_pos - loss_theta_pos)
    r_neg = 0.5 * beta * (loss_ref_neg - loss_theta_neg)

    # Flow-DPO contrast
    loss_con = -logsigmoid(r_pos - r_neg)

    # RPRO-style proximal regularizer
    loss_reg = -0.5 * (
        logsigmoid(r_pos) + logsigmoid(-r_pos)
        + logsigmoid(r_neg) + logsigmoid(-r_neg)
    )

    # Positive action anchor
    loss_sft = loss_theta_pos

    # CFPO-specific weighting
    w_time = flow_time_weight(
        tau=tau,
        a_pos=a_pos,
        a_neg=a_neg,
        ref_margin=(loss_ref_neg - loss_ref_pos)
    )

    loss = (
        lambda_con * confidence * w_time * loss_con
        + lambda_reg * loss_reg
        + lambda_sft * loss_sft
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

# 33. 负样本生成伪代码

```python
for expert_sample in libero_dataset:
    s, a_pos = get_state_and_action_chunk(expert_sample)

    candidates = []

    candidates += temporal_shift(a_pos, trajectory)
    candidates += partial_direction_flip(a_pos)
    candidates += gripper_timing_shift(a_pos)
    candidates += local_temporal_corruption(a_pos)
    candidates += cross_state_action_candidates(s, dataset)

    candidates = [
        a_neg for a_neg in candidates
        if within_action_range(a_neg)
        and valid_distance(a_pos, a_neg)
        and smooth_enough(a_neg)
        and reverse_flow_cycle_error(s, a_neg) < cycle_threshold
    ]

    scored = []
    for a_neg in candidates:
        ref_margin = compute_reference_margin(s, a_pos, a_neg)
        score = hard_negative_score(
            ref_margin=ref_margin,
            action_distance=distance(a_pos, a_neg),
            negative_type=get_type(a_neg)
        )
        scored.append((score, a_neg))

    selected = select_top_hard_negatives(scored, k=2)

    save_preference_pairs(s, a_pos, selected)
```

---

# 34. 论文核心图建议

## Figure 1：Overall Framework

```text
LeRobot/LIBERO expert demonstrations
                 │
                 ▼
       Expert action a+
                 │
        Counterfactual Generator
                 ▼
     Candidate negative actions
                 │
       Naturalness Filtering
  range / smoothness / cycle consistency
                 │
                 ▼
      Reference-aware Hard Mining
                 │
                 ▼
          (s, a+, a-) pairs
                 │
        shared ε and flow time τ
                 ▼
     Flow-Time Calibrated Preference
                 │
                 ▼
             CFPO loss
                 │
                 ▼
       Updated Flow-Matching VLA
```

---

## Figure 2：Flow-Time Geometry

展示：

\[
a_\tau^+-a_\tau^-
=
\tau(a^+-a^-).
\]

画两条正负线性 flow path：

- 靠近 noise 端几乎重合；
- 靠近 action 端逐渐分开；
- 不同 pair difficulty 对应不同最佳监督区间。

这是论文理论直觉的核心图。

---

## Figure 3：Hard Negative Mining

展示：

- trivial random negative；
- OOD negative；
- too-close ambiguous negative；
- selected informative negative。

---

## Figure 4：Flow-Time Margin

横轴：

\[
\tau
\]

纵轴：

\[
M(\tau)=r^+(\tau)-r^-(\tau).
\]

比较：

- Uniform RPRO；
- CFPO。

---

## Figure 5：Robustness

LIBERO-Plus 的三类扰动下：

- Base；
- FM-only；
- RPRO；
- CFPO。

---

# 35. 顶会审稿攻击与对应防守

## 攻击 1：只是 FlowPRO + synthetic data

### 防守

相同 synthetic pairs 上比较：

\[
\text{Uniform RPRO}
\quad\text{vs.}\quad
\text{CFPO}.
\]

如果 CFPO 稳定领先，证明：

- hard mining；
- flow-time calibration；

本身有增量价值。

---

## 攻击 2：只是额外训练

### 防守

加入：

\[
\text{FM-only Continue Training}.
\]

训练步数、数据量和可训练参数相同。

---

## 攻击 3：合成负动作没有真实失败标签

### 防守

- confidence weighting；
- cycle consistency；
- hard mining；
- 小规模 simulator audit；
- unseen-corruption generalization。

并明确：

> negative 是反事实弱偏好，不是“已验证失败标签”。

---

## 攻击 4：只会识别人工 corruption

### 防守

做 leave-one-corruption-out：

- 一类 corruption 不参与训练；
- 测试模型能否排斥该 unseen corruption。

再加入 cross-state real-action negatives。

---

## 攻击 5：只在弱模型上有效

### 防守

主模型用 X-VLA。

再使用第二 Flow VLA 做 3–5 个任务的小规模验证。

不需要和最强 \(\pi_{0.5}\) 做完整 SOTA 竞赛。

---

## 攻击 6：为什么不做真正 Offline-RL？

### 防守

研究问题本身就是：

> 如何在没有 reward、没有失败 rollout、没有人工干预的条件下做 interaction-free policy improvement。

并明确限制：

- 不声称学习真实 return；
- 不声称超越专家的全局最优策略；
- 目标是提升局部决策边界、数据利用率和鲁棒性。

---

# 36. 核心证伪条件

出现以下情况，应考虑放弃或修改核心方案：

1. Uniform RPRO 与 CFPO 基本没有差异；
2. Hard mining 不优于随机负样本；
3. Flow-time weighting 只改变 offline ranking，不提高环境成功率；
4. unseen-corruption 泛化失败；
5. CFPO 提升完全可以被 FM-only 等步数训练解释；
6. synthetic pair simulator audit 显示大量所谓 negative 并不更差；
7. 标准任务和 LIBERO-Plus 都没有稳定改善。

尤其重要：

> 如果 \(w(\tau)\) 降低训练 loss，却不能改善真实动作质量，那么“Flow-time difficulty calibration”只能算优化技巧，不能作为核心机制。

---

# 37. 最小研究路线

## Phase 1：数据验证

只做 2–3 个 LIBERO task。

目标：

- negative 生成是否自然；
- cycle filtering 是否工作；
- hard mining 是否选出真正困难样本。

不训练大规模模型。

---

## Phase 2：离线机制验证

训练：

- FM-only；
- Uniform RPRO；
- CFPO。

只评估：

- pair ranking；
- unseen corruption；
- flow-time margin。

若失败，停止。

---

## Phase 3：6-task simulator smoke

6 个任务：

- Spatial ×2；
- Goal ×2；
- Long ×2。

每组方法做有限 rollout。

---

## Phase 4：正式主实验

- 完整 LIBERO-Long；
- 少量 Spatial / Goal；
- LIBERO-Plus 3 种扰动。

---

## Phase 5：第二 backbone

只做核心方法：

- Uniform RPRO；
- CFPO。

3–5 个任务即可。

---

# 38. 预期贡献写法

最终论文贡献建议控制在三点。

### Contribution 1：Interaction-Free Counterfactual Preference Induction

提出一种从成功-only机器人专家示范中自动生成 action-level preference pairs 的方法，无需：

- 失败 rollout；
- 人工 intervention；
- reward；
- value model。

---

### Contribution 2：Reference-Aware Hard Negative Mining

利用基础 Flow policy 自身的 FM error 和 reverse-flow consistency：

> 只选择模型真正容易混淆、但仍位于可表示动作区域的反事实 negatives。

---

### Contribution 3：Flow-Time Calibrated Preference Optimization

利用：

\[
\|a_\tau^+-a_\tau^-\|
=
\tau\|a^+-a^-\|
\]

这一 Flow Matching 路径几何性质，使不同难度 pair 在不同 flow-time 接受不同偏好权重，提高监督信息密度。

---

# 39. 不应作为核心贡献的内容

以下内容是必要组件，但不能宣传成创新：

- Flow Matching；
- Flow-DPO 的 implicit reward proxy；
- reference model；
- RPRO proximal regularization；
- 普通 SFT/FM anchor；
- LeRobot/LIBERO；
- X-VLA 本身。

这些属于基础设施或已有方法。

---

# 40. 与原始三个方向的最终取舍

## 路线 1：Progress

**暂时舍弃。**

原因：

- 时间 signal 过于简单；
- 与最终 policy improvement 的因果链较长。

可以留作未来 auxiliary signal。

---

## 路线 2：Value Head

**暂时舍弃。**

原因：

- 缺少真实 reward / failure data；
- value supervision 成本高；
- 增加模型不稳定性。

---

## 路线 3.1：直接偏好更新 Flow policy

\[
\boxed{\text{最终主线}}
\]

并从简单的“FlowPRO + synthetic pair”升级为：

\[
\boxed{
\text{Counterfactual Generation}
+
\text{Hard Mining}
+
\text{Flow-Time Calibration}
+
\text{Stable RPRO-style Optimization}
}
\]

---

## 路线 3.2：Flow-Time Critic + Guided Sampling

**不作为第一篇主线。**

它的价值是：

- 可解释；
- 不改变基础 policy；
- 能研究 \(\nabla_x U\) 对生成轨迹的指导。

但缺点：

- 多一个 critic；
- 需要 inverse-flow 中间训练样本；
- 推理时额外计算 critic 和反向梯度；
- 变量太多。

因此更适合后续独立论文或扩展实验。

---

# 41. 最终完整 Pipeline

```text
                    ┌────────────────────┐
                    │ LeRobot / LIBERO   │
                    │ expert demos only  │
                    └─────────┬──────────┘
                              │
                              ▼
                      Positive action a+
                              │
              ┌───────────────┴────────────────┐
              │ Counterfactual negative pool   │
              │ time / direction / gripper /   │
              │ temporal / cross-state         │
              └───────────────┬────────────────┘
                              │
                              ▼
               Naturalness & Support Filtering
             range / distance / smoothness / cycle
                              │
                              ▼
                 Reference-aware Hard Mining
                              │
                              ▼
                       (s, a+, a-) pairs
                              │
                    confidence score c
                              │
                              ▼
                 shared noise ε + flow time τ
                              │
                              ▼
            ┌─────────────────────────────────┐
            │ frozen reference X-VLA π_ref    │
            │ trainable X-VLA π_theta         │
            └────────────────┬────────────────┘
                             │
                             ▼
                   implicit rewards r+, r-
                             │
              flow-time weight w_i(τ)
                             │
                             ▼
      CFPO = weighted contrast + proximal + positive FM
                             │
                             ▼
                 Updated Flow-Matching VLA
                             │
                             ▼
                 Normal inference, no critic
```

---

# 42. 最终论文题目候选

## 更方法型

**CFPO-VLA: Interaction-Free Counterfactual Flow Preference Optimization for Vision-Language-Action Models**

## 更强调数据

**Learning from What Not to Do: Counterfactual Preference Induction for Flow-Matching VLAs**

## 更强调 Flow 数学结构

**Flow-Time Calibrated Preference Optimization for Interaction-Free VLA Post-Training**

我最推荐第三个作为论文题目方向，因为：

> synthetic negative 本身容易被认为只是数据增强，而 **Flow-Time Calibration** 更容易形成方法核心。

---

# 43. 最终核心故事

整篇论文应该围绕下面这条逻辑展开：

### 事实 1

公开机器人数据大量是成功专家示范。

### 事实 2

Flow-Matching BC 只告诉策略“应该生成什么”，没有充分利用专家动作周围“哪些局部方向更差”的反事实信息。

### 事实 3

真实失败、reward 和人工 intervention 成本高。

### 观察

可以从成功动作自动制造结构化 counterfactual negatives。

但：

> 随机负动作太简单，未验证的负动作可能 OOD 或误标。

### 解决一

使用：

- 物理/动作结构过滤；
- reverse-flow cycle consistency；
- reference-aware hard mining；

构造高信息量 pairs。

### 进一步观察

Flow Matching 中：

\[
a_\tau^+-a_\tau^-
=
\tau(a^+-a^-),
\]

偏好可分性天然依赖 flow time。

### 解决二

根据 pair difficulty 对 preference supervision 做 flow-time calibration。

### 最终方法

使用稳定的 RPRO-style objective：

\[
\text{FM anchor}
+
\text{weighted preference}
+
\text{proximal regularization},
\]

直接更新 Flow policy。

### 最终优势

- 训练阶段零额外环境交互；
- 不训练 reward/value/critic；
- 不需要人工介入；
- 不需要真实失败数据；
- 推理无额外模块；
- 可应用于公开 Flow-Matching VLA。

---

# 44. 参考文献与实现入口

1. **FlowPRO: Reward-Free Reinforced Fine-Tuning of Flow-Matching VLAs via Proximalized Preference Optimization**  
   https://arxiv.org/abs/2606.05468

2. **X-VLA: The First Soft-Prompted Robot Foundation Model for Any Robot, Any Task / LeRobot X-VLA documentation**  
   https://huggingface.co/docs/lerobot/xvla  
   https://huggingface.co/lerobot/xvla-libero

3. **LIBERO benchmark / LeRobot integration**  
   https://huggingface.co/docs/lerobot/libero

4. **LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models**  
   https://arxiv.org/abs/2510.13626

5. **Flow Matching for Generative Modeling**  
   https://arxiv.org/abs/2210.02747

---

# 45. 当前冻结结论

本项目第一版不再同时研究：

- Progress；
- Value Head；
- Flow-time Critic；
- Critic-guided inference。

第一版只研究一个问题：

\[
\boxed{
\text{如何从成功-only机器人示范中自动构造高信息量偏好，}
\\
\text{并利用Flow Matching的时间几何更有效地直接更新Flow policy。}
}
\]

对应最终方案：

\[
\boxed{
\text{CFPO}
=
\text{Counterfactual Preference Generation}
+
\text{Hard Negative Mining}
+
\text{Flow-Time Calibration}
+
\text{RPRO-style Stable Optimization}
}
\]

这应当作为后续代码实现、数据制作、实验设计和论文写作的唯一主线，除非核心证伪实验表明该假设不成立。
