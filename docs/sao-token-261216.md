# SAO 逐 token 后缀优势

## 双 B300 训练

按 [Quick start](../README.md#quick-start) 准备环境和数据，令 `MODEL_ROOT` 指向包含 `Qwen3-4B-Instruct-2507` 的目录。`SAO_VALUE_DIR` 必须指向匹配的预训练 SAO 权重目录，支持 Hugging Face 单输出 token 分类模型和含 `value_head.pt` 的 [SAO 训练目录](../scripts/compare_value_budget.py)。

若已安装带在线 Critic 的 `sao-token` 补丁，请用新的 `AREAL_ROOT`，例如 `export AREAL_ROOT="$PWD/vendor/AReaL-frozen"`。首次创建环境时给 [bootstrap](../scripts/bootstrap_areal.sh) 设置 `INSTALL=1`。

```bash
export SAO_VALUE_DIR=/path/to/sao_checkpoint
export SAO_TOKEN_BETA=0.002
bash scripts/bootstrap_areal.sh
bash scripts/train_ri_tbrm_b300.sh render sao-token
bash scripts/train_ri_tbrm_b300.sh sao-token
```

[启动脚本](../scripts/train_ri_tbrm_b300.sh) 中的 `sao-token` 和 `sao` 共用 [SAO 配置](../configs/phase2_hard_sao.yaml)。用 `bash scripts/train_ri_tbrm_b300.sh sao` 单独运行基线。两组对照都沿用异步单采样、按批标准化、DIS、PPO 裁剪和有效 token 平均。

`sao-token` 支持两种冻结 value baseline（`SAO_TOKEN_BASELINE`）：

```bash
# 1) 默认：冻结的逐状态 V_SAO(s_t)
export SAO_VALUE_DIR=/path/to/sao_checkpoint
bash scripts/train_ri_tbrm_b300.sh sao-token

# 2) 每个 prompt 用已存储的 reward_ref(x) = beta * v(x) 初始化
export SAO_TOKEN_BASELINE=reward_ref
export SAO_VALUE_DIR=/path/to/value_mean_reward_k8.pt
bash scripts/train_ri_tbrm_b300.sh sao-token
```

`reward_ref` 表通过 `scripts/fit_ri_tbrm_value.py --init-mode mean_reward --k 8` 预先保存；运行时按 prompt token 序列查找，广播到该回答的每个有效动作位置。两种 baseline 共用同一个 SAO-token actor 损失和配分项梯度，只有冻结基线 $B_t$ 不同。完整 1000 步实验结果见 [实验记录](experiments/sao-token-261216.md)。

| 模式 | 原始优势 | Actor 额外梯度 | 每批 Critic 更新次数 |
| --- | --- | --- | --- |
| `sao` | GAE | 无 | 2 |
| `sao-token` | 下式的 $A_t$ | 每个动作状态的 $U_t$ | 0 |

`sao-token` 每批只更新一次 Actor。参考模型和预训练 SAO 模型都冻结，训练器不创建独立 Critic。直接优化完整后缀平方误差的实验见 [后缀 TBRM](suffix-tbrm-261215.md)。

## 每个状态的梯度

设 $s_t$ 是生成动作 $a_t$ 之前的前缀，$R$ 是该回答的终局奖励，$M$ 是批内有效动作总数。用更新前的 Actor $\pi_0$ 和固定参考策略，在每条回答内只累计有效动作。冻结基线可以是逐状态的

$$
B_t=V_{\mathrm{SAO}}(s_t)=\beta v_{\mathrm{SAO}}(s_t),
$$

也可以是按 prompt 存储并广播的

$$
B_t=\mathrm{reward\_ref}(x)=\beta v(x),\qquad v(x)=\operatorname{mean}(\mathrm{reward}/\beta).
$$

两种基线的单位都与奖励相同，且均不接收梯度。

$$
\begin{aligned}
S_t &= \sum_{j=t}^{T}\log\frac{\pi_0(a_j\mid s_j)}{\pi_{\rm ref}(a_j\mid s_j)},\\
V_t(\theta)&=\beta[U_\theta(s_t)-U_{\rm ref}(s_t)],\\
A_t &= R-B_t-V_t(\theta_0)-\beta S_t .
\end{aligned}
$$

只对 $S_t$ 做后缀求和。PPO 使用标准化后的 $A_t$，DIS 比较更新前策略和异步采样策略。配分项使用固定的原始优势，记停止梯度为 $\operatorname{sg}$。

$$
\begin{aligned}
L_U &= -\frac{1}{M}\sum_t \operatorname{sg}(A_t)V_t(\theta),\\
L_{\rm actor} &= L_{\rm PPO}+L_U .
\end{aligned}
$$

对原后缀残差 $D_t=B_t+V_t+\beta S_t-R$，在更新起点 $D_t=-A_t$。对 $D_t^2/(2M)$ 的当前状态修正项求偏导，得到 $\partial L_U/\partial V_t=-A_t/M$ 和 $\partial L_U/\partial U_t=-\beta A_t/M$。$L_U$ 保留了这条梯度，包括被 DIS 从策略项过滤的动作。冻结的 $B_t$ 不接收梯度。

在 PPO 比率为 1 且未触发裁剪时，策略分支对 $\log\pi_\theta(a_t\mid s_t)$ 的偏导为 $-w_t\widehat A_t/M$，其中 $w_t$ 为 DIS 权重。若直接对全部后缀的平方残差反传，该偏导会包含 $-\beta\sum_{i\le t} A_i/M$。这里按 SAO 的优势形式直接使用 $A_t$，避免再次跨起点累加。

## 训练指标

在 `ppo_actor` 下，`value_reward` 是 $B_t+V_t(\theta_0)$，`residual_reward` 是 $-A_t$，正值表示加入后缀项后的预测高于终局奖励。`u_grad` 记录取平均前的 $-\beta A_t$。`update/actor_loss` 和 `update/pg_loss` 只统计 PPO 部分。

[优势与配分项](../sao/tbrm.py) · [AReaL 更新路径](../patches/areal-sao-token.patch) · [逐状态梯度验证](../tests/test_sao_token.py) · [掩码与 DIS 验证](../tests/test_areal_integration.py) · [1000 步实验结果](experiments/sao-token-261216.md)
