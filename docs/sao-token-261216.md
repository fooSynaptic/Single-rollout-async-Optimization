# SAO 逐 token 后缀优势

## 双 B300 训练

按 [Quick start](../README.md#quick-start) 准备环境和数据，令 `MODEL_ROOT` 指向包含 `Qwen3-4B-Instruct-2507` 的目录。已有 AReaL 环境也需要重新运行 [bootstrap](../scripts/bootstrap_areal.sh)。

```bash
bash scripts/bootstrap_areal.sh
bash scripts/train_ri_tbrm_b300.sh render sao-token
bash scripts/train_ri_tbrm_b300.sh sao-token
```

[启动脚本](../scripts/train_ri_tbrm_b300.sh) 中的 `sao-token` 和 `sao` 共用 [SAO 配置](../configs/phase2_hard_sao.yaml)。用 `bash scripts/train_ri_tbrm_b300.sh sao` 单独运行基线。两组对照都沿用异步单采样、按批标准化、DIS、PPO 裁剪和有效 token 平均。

| 模式 | 原始优势 | Actor 额外梯度 | 每批 Critic 更新次数 |
| --- | --- | --- | --- |
| `sao` | GAE | 无 | 2 |
| `sao-token` | 下式的 $A_t$ | 每个动作状态的 $U_t$ | 1 |

`SAO_TOKEN_BETA` 控制 $\beta$。不设 `SAO_VALUE_DIR` 时沿用 SAO 的 Critic 初始化。指定该变量可从带 tokenizer 的 Hugging Face 单输出 token 分类模型，或包含 `value_head.pt` 的 [SAO 训练目录](../scripts/compare_value_budget.py) 开始。在后一种情况下，训练启动时会在运行目录生成 `critic-init` 并使用 Actor 的 tokenizer。原始权重保留。需要冻结 Critic 的实验见 [后缀 TBRM](suffix-tbrm-261215.md)。

## 每个状态的梯度

设 $s_t$ 是生成动作 $a_t$ 之前的前缀，$R$ 是该回答的终局奖励，$M$ 是批内有效动作总数。用更新前的 Actor $\pi_0$ 和固定参考策略，在每条回答内只累计有效动作。Critic 输出的 $V_t=\beta v_{\mathrm{SAO}}(s_t)$ 已经是奖励单位。

$$
\begin{aligned}
S_t &= \sum_{j=t}^{T}\log\frac{\pi_0(a_j\mid s_j)}{\pi_{\rm ref}(a_j\mid s_j)},\\
Y_t &= R-\beta\left[U_0(s_t)-U_{\rm ref}(s_t)+S_t\right],\\
A_t &= Y_t-V_t .
\end{aligned}
$$

只对 $S_t$ 做后缀求和。$U$ 和 $V$ 都取当前状态。PPO 使用标准化后的 $A_t$，DIS 仍比较更新前策略和异步采样策略。未标准化的 $A_t$ 与 $Y_t$ 在本批更新前固定，记停止梯度为 $\operatorname{sg}$。

$$
\begin{aligned}
L_V &= \frac{1}{2M}\sum_t (V_\phi(s_t)-\operatorname{sg}(Y_t))^2,\\
L_U &= -\frac{\beta}{M}\sum_t \operatorname{sg}(A_t)
\left[U_\theta(s_t)-U_{\rm ref}(s_t)\right],\\
L_{\rm actor} &= L_{\rm PPO}+L_U .
\end{aligned}
$$

在更新起点，SAO 的 Value 裁剪未触发，$\partial L_V/\partial V_t=-A_t/M$，$\partial L_U/\partial U_t=-\beta A_t/M$。所有有效动作都参与这两项，包括被 DIS 从策略项过滤的动作。误差为零时导数也为零。

在 PPO 比率为 1 且未触发裁剪时，策略分支对 $\log\pi_\theta(a_t\mid s_t)$ 的偏导为 $-w_t\widehat A_t/M$，其中 $w_t$ 为 DIS 权重。若直接对全部后缀的平方残差反传，该偏导会包含 $-\beta\sum_{i\le t} A_i/M$。这里按 SAO 的优势形式直接使用 $A_t$，避免再次跨起点累加。

## 训练指标

在 `ppo_actor` 下，`value_reward` 是 $V_t+\beta(U_0-U_{\rm ref})$，`residual_reward` 是 $-A_t$，正值表示加入后缀项后的预测高于终局奖励。`u_grad` 记录取平均前的 $-\beta A_t$。`update/actor_loss` 和 `update/pg_loss` 仍只统计 PPO 部分。残差均值可能有正负抵消，可结合 Critic 的均方损失判断误差大小。

[优势与配分项](../sao/tbrm.py) · [AReaL 更新路径](../patches/areal-sao-token.patch) · [逐状态梯度验证](../tests/test_sao_token.py) · [掩码与 DIS 验证](../tests/test_areal_integration.py)
