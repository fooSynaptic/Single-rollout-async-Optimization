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
| Prompt `reward_ref` baseline | step 990 | **0.550000** | 0.53924–0.56076 | 0.875 | 2 / 60,000 |

The frozen `V_SAO` runs differ slightly in latest saved checkpoint (the saver
interval was 7200 s; step 826 and step 913 were the latest HF actor saves) and
in the reward-timeout implementation. Their final eval means overlap within
noise, while the timeout-fixed run trained much faster per wall clock and had a
much lower timeout rate. The `reward_ref` run improves mean K=8 eval reward by
**+0.0466** over the timeout-fixed frozen run and **+0.0353** over the original
frozen run.

Per-prompt mean reward distribution (7,500 prompts each, 8 samples):

| Correct out of 8 | Prompt mean | Old `V_SAO`: prompts (%) | Timeout-fix `V_SAO`: prompts (%) | `reward_ref`: prompts (%) |
|---:|---:|---:|---:|---:|
| 0/8 | 0.000 | 2,984 (39.787%) | 3,082 (41.093%) | 2,860 (38.133%) |
| 1/8 | 0.125 | 341 (4.547%) | 308 (4.107%) | 236 (3.147%) |
| 2/8 | 0.250 | 172 (2.293%) | 192 (2.560%) | 166 (2.213%) |
| 3/8 | 0.375 | 126 (1.680%) | 128 (1.707%) | 100 (1.333%) |
| 4/8 | 0.500 | 105 (1.400%) | 105 (1.400%) | 77 (1.027%) |
| 5/8 | 0.625 | 100 (1.333%) | 107 (1.427%) | 92 (1.227%) |
| 6/8 | 0.750 | 128 (1.707%) | 120 (1.600%) | 99 (1.320%) |
| 7/8 | 0.875 | 222 (2.960%) | 209 (2.787%) | 190 (2.533%) |
| 8/8 | 1.000 | 3,322 (44.293%) | 3,249 (43.320%) | 3,680 (49.067%) |

## Training diagnostics

| Metric | Old run (`V_SAO`, old worker) | Timeout-fix run (`V_SAO`) | `reward_ref` run |
|---|---:|---:|---:|
| Training elapsed (logger) | 18,338 s (5 h 6 m) | 16,060 s (4 h 28 m) | 14,827 s (4 h 7 m)† |
| `task_reward/avg` first 50 | 0.3874 | 0.3913 | 0.4029 |
| `task_reward/avg` last 50 | 0.4104 | 0.5097 | 0.5531 |
| Best sliding 50-step mean | 0.4747 (525–574) | 0.5285 (818–867) | 0.5570 (895–944) |
| Response length first 50 | 423.3 | 427.1 | 421.8 |
| Response length minimum | 364.1 (501–550) | 373.2 (601–700 mean) | 363.8 (609–658 sliding 50) |
| Response length last 50 | 388.3 | 384.5 | 364.9 |
| 5 s / 30 s `MathVerify` timeouts | 15,056 / 160,000 = **9.41%** | 20 / 160,000 = **0.0125%** | 10 / 160,000 = **0.0063%** |
| 60 s RewardAPI timeouts | 0 | 0 | 0 |
| DIS mask ratio mean | — | 0.0189% | 0.0015% |

† The `reward_ref` logger elapsed includes a ~15.5 min pause at step 990 to
wait for the 7200 s saver tick and write the near-final HF checkpoint; the
launch-to-cleanup wall time was 15,011 s (4 h 10 m 11 s), 12:36:32–16:46:43 UTC.
Without that pause the active training time was about 4 h.

The old run's 5 s timeout was scored as reward 0 and cascaded under the nested
`ProcessPool`; the second frozen run and the `reward_ref` run use the 30 s
signal-based hard timeout. The `reward_ref` run had only 10/160,000 training
timeouts and 2/60,000 eval timeouts (reward errors 0).

## `reward_ref` initialization run (completed)

Fresh 1,000-step `sao-token` run with the per-prompt `reward_ref` baseline
(step 990 checkpoint, the latest HF save) on the same model, data, batch size
(160), $\beta=0.002$, and timeout fix.

- Final K=8 eval: **mean reward 0.550000** (95% CI 0.53924–0.56076), median
  prompt mean **0.875**, per-prompt mean std 0.4755.
- Eval subsets: train (6,000 prompts) 0.54625; valid (1,500 prompts) 0.56500.
- Training 100-step windows (`task_reward/avg`): 1–100 0.4115, 101–200 0.4699,
  201–300 0.4846, 301–400 0.5083, 401–500 0.5233, 501–600 0.5264, 601–700
  0.5387, 701–800 0.5265, 801–900 0.5436, 901–1000 **0.5534**.
- Response length dropped from 421.8 tokens (first 50) to 363.8 minimum
  (609–658 sliding 50) and ended at 364.9 tokens (last 50).
- Eval timeout: 2/60,000 (one on each GPU), reward errors 0; GPU0/1 elapsed
  399.0 s / 413.1 s (about 7 min wall).

## Runtime comparison: `reward_ref` vs standard SAO baseline

| Task | Training start (UTC) | Training end (UTC) | AReaL training elapsed | Eval wall time | Final K=8 reward |
|---|---|---|---:|---:|---:|
| `sao-token` + `reward_ref` baseline | 2026-12-16 12:36:32 | 2026-12-16 16:46:22 | 14,827.01 s (4 h 7 m 7 s)† | ~7 min | **0.550000** |
| Standard hard-SAO baseline (G=1, critic K=2, DIS) | 2026-12-17 09:51:43 | running | pending | pending | pending |

The standard SAO comparison task uses the same model, `gsm8k_hard` 7,500
prompts, batch 160, 1,000 steps, DIS `[0.3, 5.0]`, `flex_attention`, XCCL weight
updates, and the fixed reward worker; its config follows
`configs/phase2_hard_sao.yaml` (actor `kl_ctl=0.0`, critic K=2) and saves
checkpoints at steps 500 and 1,000. Its runtime and final evaluation will be
recorded here once complete.
