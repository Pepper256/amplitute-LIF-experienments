# 神经元定义（v5 定稿）

> 状态：**定稿**。这是一个单神经元的完整、无歧义的动力学定义。
> 它只描述**一个神经元**，不描述网络。把五个这样的神经元装成小脑模型属于另一件事，
> 见 [`MODULES.md`](MODULES.md)（当前全部 TODO）。
>
> 参考实现：[`neuron.py`](neuron.py)。性质与数值：[`neuron_theory.py`](../10_cerebellum_cf/neuron_theory.py)。

---

## 1. 定义

### 1.1 状态与参数

| 符号 | 域 | 含义 |
|---|---|---|
| $v_t$ | $\mathbb{R}$ | 第 $t$ 步结束后的膜电位（**唯一状态变量**，无隐藏状态） |
| $I_t$ | $\mathbb{R}$ | 第 $t$ 步的输入电流（外部给定，见 §6 G1） |
| $s_t$ | $\mathbb{R}_{\ge 0}$ | 第 $t$ 步的输出脉冲值 |
| $\beta$ | $[0,1)$ | 泄漏系数 |
| $\theta$ | $(0,\infty)$ | 发放阈值 |
| $\pi$ | $[0,\infty)$ | 发放基准幅度（一个"脉冲"的基线值） |

### 1.2 动力学

$$
\boxed{
\begin{aligned}
v_0 &= 0 \\[2pt]
\tilde v_t &= \beta\,v_{t-1} + I_t &&\text{(LIF 积蓄)} \\[2pt]
s_t &= f\!\left(\tilde v_t - \theta\right) &&\text{(输出)} \\[2pt]
v_t &=
\begin{cases}
0, & \tilde v_t \ge \theta \quad\text{(发放后复极化)}\\[2pt]
\tilde v_t, & \tilde v_t < \theta
\end{cases}
\end{aligned}}
$$

其中

$$
f(x)=
\begin{cases}
0, & x < 0,\\[2pt]
\pi + x, & x \ge 0,
\end{cases}
\qquad\text{且 } f(0)=\pi .
$$

**因为 $f(0)=\pi$，所以发放判定必须是 $\tilde v_t \ge \theta$（取等号即发放），不能用 $>$。**

### 1.3 读出（单神经元的自然标量）

$$
S=\frac{1}{T}\sum_{t=1}^{T}s_t
$$

$S$ 的单位是"幅度 × 步$^{-1}$"，**不再被归一化到 $[0,1]$**（因为 $s_t\ge\pi$）。

---

## 2. 三处明文约定

定义能唯一编译成代码，靠的是下面三条。它们都写在公式里，但必须显式声明，否则会被误读：

1. **每步最多一个事件。** 即使 $\tilde v_t \ge 2\theta$，也只发放**一次**，$f(\tilde v_t-\theta)=\pi+(\tilde v_t-\theta)$ 把整个超出量一次送出，然后归零。**不存在"发 $\lfloor \tilde v_t/\theta\rfloor$ 个脉冲"的解读。**
2. **超出阈值的部分被丢弃，不保留。** 既不是 carry-over（把余量留到下一步），也不是减法复位（$v\leftarrow\tilde v-\theta$）。这一步是 v5 与 v4 的唯一实质差别，也是"幅度 $\ne$ 相位"能成立的原因。
3. **$v$ 下方无界。** 抑制性输入（$I_t<0$）可以把 $v$ 推到任意负值，回升需要 $\sim\log(\cdot)/\log\beta$ 步。上方亦无界：$\tilde v_t$ 可以一步跳到 $\gg\theta$，此时单次输出无上界（见 §6 G5）。

---

## 3. 等价伪代码

```python
def neuron(I, beta, theta, pi):
    v, s = 0.0, []                 # v0 = 0
    for It in I:
        v = beta * v + It          # LIF 积蓄
        if v >= theta:             # f(0)=pi  =>  >=
            s.append(pi + (v - theta))
            v = 0.0                # 复极化到 0
        else:
            s.append(0.0)
    return s
```

这就是定义的全部。给定 $(I_t)_{t\ge1}$ 与 $(\beta,\theta,\pi)$，输出序列唯一确定。

---

## 4. 转移函数（解析）

恒定输入 $I_t\equiv I$，$v$ 收敛到 $v_\infty=I/(1-\beta)$。

### 4.1 发放条件

$$
v_\infty>\theta \iff I>(1-\beta)\,\theta
$$

（$\beta=0.9,\theta=1$ 时即 $I>0.1$。）

### 4.2 周期与超阈量

从 $v=0$ 起：$v_k=v_\infty\left(1-\beta^{k}\right)$。首次过阈的步数

$$
k(I)=\left\lceil \frac{\ln\!\left(1-\dfrac{\theta}{v_\infty}\right)}{\ln\beta}\right\rceil
\qquad(\text{需 } v_\infty>\theta)
$$

单次超阈量

$$
o(I)=v_k-\theta=v_\infty\left(1-\beta^{k}\right)-\theta ,
$$

其硬上界是最后一个积分步长：

$$
\boxed{\;0\le o(I)<\Delta(I)=v_\infty\,\beta^{\,k-1}(1-\beta)\;}
$$

稳态（$v$ 每段从 0 起）下整条脉冲列是**精确周期 $k$、所有脉冲相同**。

### 4.3 读出

$$
S(I)=\underbrace{\frac{n_T(I)}{T}}_{\text{计数}}\bigl(\pi+\bar o(I)\bigr),
\qquad n_T\approx T/k
$$

即 **阶梯（$n_T$）× 锯齿（$\bar o$）**。

### 4.4 两个极限

| 区域 | 条件 | $S$ |
|---|---|---|
| **饱和** | $I\ge\theta$（即 $k=1$，每步发放） | $S=\pi+I-\theta$ —— **精确仿射于 $I$，斜率 1**，且 $\pi$ 只是共模偏移 |
| **次饱和** | $(1-\beta)\theta<I<\theta$ | 计数阶梯叠加有界锯齿 |

$\beta=0.9,\theta=1,\pi=1$ 时，饱和区实测 $S$ 与 $I$ 逐位相等（$I=1.00\to1.000000$，$1.20\to1.200000$，$2.00\to2.000000$，见 `neuron_theory.py` §D）。

### 4.5 工作点实测（$\beta=0.9,\theta=1,T=100$）

| $I$ | 0.15 | **0.236** | 0.3 | 0.5 | 0.8 |
|---|---|---|---|---|---|
| 脉冲数 / 100 步 | 9 | **16** | 25 | 33 | 50 |
| 平均超阈量 | 0.029 | **0.106** | 0.032 | 0.355 | 0.520 |
| 周期 $k$ | 14 | **6** | 6 | 4 | 2 |
| 超阈量上界 $\Delta$ | 0.043 | **0.139** | — | — | 0.52 |

对照 v4 现状（减法复位，$I=0.236$）：18 个脉冲、平均超阈量 0.082。**v5 的速率代价是 18→16（−11%）。**

---

## 5. 与 v4 的差别

| | v4（`10_cerebellum_cf`） | **v5** |
|---|---|---|
| 输出 | $s_t\in\{0,1\}$ | $s_t\in[\pi,\ \pi+\Delta)$ |
| 发放判定 | $\tilde v\ge\theta$ | 同 |
| 复位 | **减法**：$v\leftarrow\tilde v-\theta$ | **复极化到 0**：$v\leftarrow0$ |
| 超阈量 | 保留为残余电位 | **丢弃** |
| 读出 | $\frac1T\sum s_t\in[0,1]$ | $\frac1T\sum s_t\in[0,\pi+\Delta]$ |
| 幅度与相位 | **退化**：超阈量 $\equiv$ 残余 $\equiv$ 下一 ISI 的相位 | **解耦**：残余恒为 0 |

> 幅度与相位的解耦是 v5 存在的唯一理由。v4 里二者是同一个数（实测 $\mathrm{corr}(\text{count},\text{amp})=0.867$，`amp` 单独读出 66.8%），所以幅度通道不可能携带新信息。

---

## 6. 不属于神经元、属于组装的问题

以下五条**不影响本定义是否完备**，只影响它装进网络后是否成立。全部记在 [`MODULES.md`](MODULES.md)。

| 编号 | 问题 | 归属 |
|---|---|---|
| G1 | $I_t$ 用同一步还是上一步的 $s_j$（同步 vs 延迟一步） | 网络时序 |
| G2 | 学习规则用 $\sum s$（电荷）还是 $\sum\mathbb{1}[s>0]$（事件数） | 学习规则 |
| G3 | $\pi$ 与权重尺度的绑定（$\pi$ 会经层间连接回到输入，形成增益回路） | 网络增益 |
| G4 | 多神经元的读出聚合方式 | 读出层 |
| G5 | 单次幅度的硬件上界（本定义无界） | 实现约束 |

---

## 7. 边界情况（都已验证良定义）

| 情形 | 退化结果 |
|---|---|
| $\pi=0$ | $f=\mathrm{ReLU}$，带复位的 ReLU 单元 |
| $\beta=0$ | $v_t=I_t$，无记忆单元 |
| $I_t<0$ 持续 | $v$ 单调下降到负区，永不发放，输出恒 0 |
| $I_t=\theta$ 且 $v_{t-1}=0$ | $\tilde v=\theta$，$f(0)=\pi$，发放一次，$v\leftarrow0$ |

---

## 8. 符号总表

| 符号 | 形状 | 含义 |
|---|---|---|
| $t$ | $1..T$ | 时间步 |
| $T$ | 标量 | 一次通过的步数 |
| $v_t$ | 标量 | 第 $t$ 步结束后的膜电位 |
| $\tilde v_t$ | 标量 | 复位前的膜电位 |
| $I_t$ | 标量 | 输入电流 |
| $s_t$ | 标量 | 输出脉冲值 |
| $\beta$ | $[0,1)$ | 泄漏系数 |
| $\theta$ | $>0$ | 阈值 |
| $\pi$ | $\ge0$ | 发放基准幅度 |
| $f$ | — | 输出函数，$f(0)=\pi$ |
| $v_\infty$ | 标量 | 恒定输入下的渐近电位 $I/(1-\beta)$ |
| $k$ | 整数 | 稳态周期（步） |
| $\Delta$ | 标量 | 单次超阈量上界 |
| $\bar o$ | 标量 | 一次通过内超阈量的均值 |
| $S$ | 标量 | 读出 $\frac1T\sum_t s_t$ |
