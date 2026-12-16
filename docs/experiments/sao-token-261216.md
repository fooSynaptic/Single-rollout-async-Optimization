# SAO token 1000-step experiments: frozen `V_SAO` and prompt `reward_ref` baselines

Date: 2026-12-16

Two `sao-token` baselines are supported in the current implementation:

1. **Frozen per-state `V_SAO` baseline** (`SAO_TOKEN_BASELINE=sao`):
   $B_t = V_{\mathrm{SAO}}(s_t) = \beta v_{\mathrm{SAO}}(s_t)$, loaded from a
   frozen SAO critic checkpoint.
2. **Per-prompt `reward_ref` baseline** (`SAO_TOKEN_BASELINE=reward_ref`):
   $B_t = \mathrm{reward\_ref}(x) = \beta v(x)$ for every valid action token of
   prompt $x$, where $v(x)$ is a stored `PromptMeanValue` table of
   $\operatorname{mean}(\mathrm{reward})/\beta$ over $k=8$ reference rollouts.
   The baseline is broadcast over the response tokens; the other SAO-token
   terms and gradients are unchanged.

Both implementations use the same SAO-token objective:

$$
\begin{aligned}
S_t &= \sum_{j=t}^{T}\log\frac{\pi_0(a_j\mid s_j)}{\pi_{\rm ref}(a_j\mid s_j)},\\
V_t(\theta)&=\beta[U_\theta(s_t)-U_{\rm ref}(s_t)],\\
Y_t &= R-\beta S_t - \beta[U_0(s_t)-U_{\rm ref}(s_t)],\\
A_t &= Y_t - B_t,\\
L_U &= -\frac{1}{M}\sum_t \operatorname{sg}(A_t)V_t(\theta),\\
L_{\rm actor} &= L_{\rm PPO}+L_U .
\end{aligned}
$$

Code paths:

- [`sao/tbrm.py`](../../sao/tbrm.py) `prepare_sao_token_batch` handles both
  `FrozenSAOValue` (`[B, S]` reward-unit values) and prompt-level
  `PromptMeanValue` / `PromptValueModel` (`[B]` values in reward/$\beta$ units,
  converted with $\beta$ and broadcast).
- [`patches/areal-sao-token.patch`](../../patches/areal-sao-token.patch) allows a
  frozen prompt-value checkpoint in `sao_token` mode
  (`ri_tbrm.enabled=false`, `use_sao_value=false`).
- [`patches/areal-sao.patch`](../../patches/areal-sao.patch) includes the
  reward-verifier timeout fix used by the second frozen run: a main-thread
  `SIGALRM` `BaseException` hard timeout (default 30 s) replaces the nested
  per-call 5 s `ProcessPool`, and the fallback pool is replaced after timeout.
  This removes cascading timeouts caused by a stuck single-worker pool.

## Setup

| Item | Value |
|---|---|
| Model / tokenizer | `Qwen3-4B-Instruct-2507` |
| Dataset | `data/gsm8k_hard` (7,500 prompts) |
| Train steps | 1,000 |
| Batch size | 160 prompts/step (G=1) |
| $\beta$ (`kl_ctl`) | 0.002 |
| DIS | token-level mask, ratio $\in[0.3,5.0]$ |
| PPO | decoupled, recomputed proximal logp, one minibatch |
| GPUs | 2 × NVIDIA L20D |
| Eval | all 7,500 `gsm8k_hard_pooled` prompts × 8 samples, `math_verify` |

The stored `reward_ref` checkpoint contains all 7,500 prompts and has fallback
reward reference $0.387367$ (the mean reference reward from the k=8 table).

## Final K=8 evaluation

| Run | Saved actor checkpoint | Mean reward | 95% CI | Per-prompt median | Eval reward timeouts |
|---|---:|---:|---:|---:|---:|
| Frozen `V_SAO`, old reward worker | step 826 | **0.514683** | 0.50398–0.52538 | 0.625 | 5 / 60,000 |
| Frozen `V_SAO`, timeout fix | step 913 | **0.503433** | 0.49273–0.51414 | 0.500 | 1 / 60,000 |

The two 1000-step runs differ slightly in latest saved checkpoint (the saver
interval was 7200 s; step 826 and step 913 were the latest HF actor saves) and
in the reward-timeout implementation. Their final eval means overlap within
noise, while the timeout-fixed run trained much faster per wall clock and had a
much lower timeout rate.

Per-prompt mean reward distribution (7,500 prompts each, 8 samples):

| Correct out of 8 | Prompt mean | Old run: prompts (%) | Timeout-fix run: prompts (%) |
|---:|---:|---:|---:|
| 0/8 | 0.000 | 2,984 (39.787%) | 3,082 (41.093%) |
| 1/8 | 0.125 | 341 (4.547%) | 308 (4.107%) |
| 2/8 | 0.250 | 172 (2.293%) | 192 (2.560%) |
| 3/8 | 0.375 | 126 (1.680%) | 128 (1.707%) |
| 4/8 | 0.500 | 105 (1.400%) | 105 (1.400%) |
| 5/8 | 0.625 | 100 (1.333%) | 107 (1.427%) |
| 6/8 | 0.750 | 128 (1.707%) | 120 (1.600%) |
| 7/8 | 0.875 | 222 (2.960%) | 209 (2.787%) |
| 8/8 | 1.000 | 3,322 (44.293%) | 3,249 (43.320%) |

## Training diagnostics

| Metric | Old run (`V_SAO`, old worker) | Timeout-fix run (`V_SAO`) |
|---|---:|---:|
| Training elapsed (logger) | 18,338 s (5 h 6 m) | 16,060 s (4 h 28 m) |
| `task_reward/avg` first 50 | 0.3874 | 0.3913 |
| `task_reward/avg` last 50 | 0.4104 | 0.5097 |
| Best sliding 50-step mean | 0.4747 (525–574) | 0.5285 (818–867) |
| Response length first 50 | 423.3 | 427.1 |
| Response length minimum | 364.1 (501–550) | 373.2 (601–700 100-step mean) |
| Response length last 50 | 388.3 | 384.5 |
| 5 s / 30 s `MathVerify` timeouts | 15,056 / 160,000 = **9.41%** | 20 / 160,000 = **0.0125%** |
| 60 s RewardAPI timeouts | 0 | 0 |
| DIS mask ratio mean | — | 0.0189% |

The old run's 5 s timeout was scored as reward 0 and cascaded under the nested
`ProcessPool`; the timeout-fixed run uses the 30 s signal-based hard timeout.
The large late-training raw reward difference (`0.410 → 0.510` last-50) is
consistent with removing the high late timeout rate, while final K=8 eval
reward remains comparable at ~0.50–0.51.

## `reward_ref` initialization run

A fresh 1,000-step `sao-token` run with the per-prompt `reward_ref` baseline
was launched on 2026-12-16 with the same model, data, batch size (160), and
$\beta=0.002$, using the stored `value_mean_reward_k8.pt` table and the timeout
fix. Final training/evaluation results are pending and will be appended to this
document when the run completes.
