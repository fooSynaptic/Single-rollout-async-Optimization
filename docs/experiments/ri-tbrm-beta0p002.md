# RI-TBRM β=0.002 / reward-scale loss: batch-320 / 500-step result

Follow-up to the β=0.02 uniform run, which was stopped at step 266 in the
DIS ablation and completed separately as
[`batch320-sao-vs-ri-tbrm.md`](batch320-sao-vs-ri-tbrm.md).

## Setup

- Exact config:
  [`configs/phase2_hard_ri_tbrm_beta0p002_newloss_batch320.yaml`](../../configs/phase2_hard_ri_tbrm_beta0p002_newloss_batch320.yaml)
- β: **0.002**
- DIS: **off** (`ri_tbrm.dis_enabled=false`)
- Loss: reward-scale residual

  ```
  reward_ref = beta * v(x)
  residual = reward_ref + beta*(u_theta - u_ref) - reward
             + beta*log(pi_theta/pi_ref)
  loss = mean(residual^2)
  ```

  This is the same objective as the older `0.5*(V + D - reward/beta)^2` up to
  the constant factor `2*beta^2 = 8e-6`.
- Value table: per-prompt mean reference reward from the k=8 offline
  rollouts, rescaled for β=0.002.
- Batch: 320 prompts/step, 500 steps (160k-prompt budget).
- Reward workers: 32.
- Final eval: all **7,500** `gsm8k_hard_pooled` prompts × 8 samples,
  T=1.0, top_p=1.0, max_new_tokens=512, same `math_verify` scorer.
- Model: `globalstep499` (step 500).

## Overall

| Model | Mean reward | 95% CI | Δ vs reference |
|---|---:|---:|---:|
| Reference (k=8) | 0.3874 | — | — |
| **RI-TBRM β=0.002 new loss 500** | **0.4963** | 0.4856–0.5067 | **+0.1089** |
| RI-TBRM β=0.02 500 (old) | 0.4236 | 0.4131–0.4339 | +0.0362 |
| SAO 500 (batch 320) | 0.6067 | 0.5961–0.6171 | +0.2193 |

## Paired comparisons

### SAO vs new RI-TBRM

- SAO − new RI = **+0.1104**, 95% CI **0.1041–0.1168**
- SAO wins: **1,768**
- New RI wins: **330**
- Ties: **5,402**
- Per-prompt correlation: **0.8220**

SAO still leads clearly.

### New RI-TBRM vs old RI-TBRM β=0.02

- New RI − old RI = **+0.07265**, 95% CI **0.06785–0.07738**
- New RI wins: **1,527**
- Old RI wins: **348**
- Ties: **5,625**
- Per-prompt correlation: **0.8990**

The β=0.002 change is a large, statistically clear improvement.

## Takeaways

1. The full-dataset 8-sample mean is **0.4963**, **+0.1089** over the reference.
2. It is **+0.0727** over the old β=0.02 run; the gain is mainly from β=0.002
   (the loss rewrite only differs by a constant factor).
3. It is still **0.1104** below SAO (0.6067); SAO wins 1,768 prompts vs 330.
4. The training reward flattened in the second half (step 251–500 about
   0.456 → 0.452), so simply extending the same configuration is unlikely to
   close the gap. The next knobs are β, the value baseline and the loss
   structure.

## Curves

- [RI-TBRM β=0.002 reward](../figures/ri-tbrm-beta0p002-batch320-500step-reward.png)
- [Combined SAO vs RI diagnostics](../figures/batch320-sao-vs-ri-tbrm-training.png)

Aggregate reward data:
[`data/ri_tbrm_beta0p002_batch320_500step_reward.csv`](data/ri_tbrm_beta0p002_batch320_500step_reward.csv).

Raw rollout JSONL, model weights and checkpoints are not stored in this
repository.
