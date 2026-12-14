# SAO vs RI-TBRM: batch-320 / 500-step comparison

## Setup

- **SAO**: 320 prompts per optimizer step, 500 steps, `flex_attention` +
  packed-attention fix.
- **RI-TBRM uniform β=0.02**: same batch, steps and fix.
- Both use `gsm8k_hard`, the same base model and a 160k-prompt budget.
- Final eval: all **7,500** `gsm8k_hard_pooled` prompts × 8 samples, T=1.0,
  top_p=1.0, same `math_verify` scorer. The two models were evaluated in
  parallel on two GPUs (60,000 rollouts each).
- The packed-attention/logprob bug fix is described in
  [`../ri-tbrm.md`](../ri-tbrm.md#packed-attention--logprob-alignment-fix).

## Overall

| Model | Mean reward | 95% CI | Δ vs reference |
|---|---:|---:|---:|
| Reference (k=8) | 0.3874 | — | — |
| **SAO 500** | **0.6067** | 0.5961–0.6171 | **+0.2193** |
| **RI-TBRM 500** | **0.4236** | 0.4131–0.4339 | **+0.0362** |
| **SAO − RI** | **+0.1831** | **0.1753–0.1909** | — |

Paired per prompt:

- SAO wins: **2,352**
- RI-TBRM wins: **256**
- Ties: **4,892**
- Per-prompt correlation: **0.7226**
- Paired-difference SE: 0.00399; the 95% CI excludes 0.

## By pool

| Pool | n | Reference | SAO | RI-TBRM | SAO − RI |
|---|---:|---:|---:|---:|---:|
| 1 (all correct / all wrong) | 6,079 | 0.3800 | 0.5584 | 0.3939 | **+0.1645** |
| 2 (mixed) | 1,421 | 0.4189 | 0.8133 | 0.5508 | **+0.2626** |

SAO's advantage is larger on mixed prompts.

## By reference correctness

| Group | n | Reference | SAO | RI-TBRM | SAO − RI |
|---|---:|---:|---:|---:|---:|
| 0/8 | 3,769 | 0.0000 | 0.2906 | 0.0241 | **+0.2665** |
| 1–3/8 | 831 | 0.2106 | 0.7127 | 0.3419 | **+0.3708** |
| 4–7/8 | 590 | 0.7123 | 0.9551 | 0.8449 | +0.1102 |
| 8/8 | 2,310 | 1.0000 | 0.9952 | 0.9972 | −0.0020 |

The gap is concentrated on prompts where the reference is wrong or only
partially correct; on prompts the reference already solves 8/8 the two models
are essentially tied.

## RI-TBRM value calibration

Actual RI-TBRM mean = 0.4236; reference `beta*v` = 0.3874.

| Offset | Estimated | Bias (actual − estimate) |
|---:|---:|---:|
| 0 | 0.3567 | +0.0669 |
| −1 | 0.3721 | +0.0515 |
| −2 | 0.4046 | +0.0190 |

Offset −2 is closest; the canonical offset 0 is still visibly
under-calibrated, consistent with the earlier 1000-step uniform run.

## Comparison with the older 1000-step run

| Model | Old 1000-step (batch 160, sdpa) | New 500-step (batch 320, flex_attention) |
|---|---:|---:|
| SAO | 0.4610 | **0.6067** |
| RI-TBRM uniform | 0.4147 | **0.4236** |
| SAO − RI | +0.0463 | **+0.1831** |

SAO gained +0.1457, RI only +0.0089. The final training logs agree with the
eval: SAO `rollout/reward=0.5994`, RI `task_reward/avg=0.4344`. The runs differ
in batch size, step count and attention implementation, so this is not a
controlled attribution to the attention fix alone.

## Run notes

- SAO eval reused 3,392 prompt groups completed before an interruption; all
  7,500 prompts have 8 rollouts in the final eval.
- SAO resumed from step 200; the first 200 steps used the old reward-worker
  fork, the last 300 and all of RI used the spawn reward worker.
- RI was interrupted twice by host-memory OOM and resumed from step 399 to
  finish 500 steps.
- Reward timeouts: SAO 1/60,000; RI 5/60,000.

## Training diagnostics

The 5 s `MathVerifyWorker` timeout is scored as zero. Correcting the task reward
by the non-timeout fraction gives last-50 means of **0.609** (SAO) and
**0.426** (RI), matching the full eval (0.6067 / 0.4236).

- SAO response length: 426 → 280 tokens.
- RI response length: 421 → 418 tokens.
- SAO actor clip is almost never triggered.
- RI pre-clip grad norm is ~3e3, far above the 1.0 clipping threshold.

Curves:

- [SAO reward](../figures/sao-batch320-500step-reward.png)
- [RI-TBRM β=0.02 reward](../figures/ri-tbrm-beta0p02-batch320-500step-reward.png)
- [Combined diagnostics](../figures/batch320-sao-vs-ri-tbrm-training.png)

Small aggregate data:
[`data/sao_batch320_500step_reward.csv`](data/sao_batch320_500step_reward.csv),
[`data/sao_batch320_500step_reward_summary.json`](data/sao_batch320_500step_reward_summary.json),
[`data/ri_tbrm_beta0p02_batch320_500step_reward.csv`](data/ri_tbrm_beta0p02_batch320_500step_reward.csv).

Raw rollout JSONL, model weights and checkpoints are not stored in this
repository.
