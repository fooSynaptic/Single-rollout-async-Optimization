# RI-TBRM: Reference-Improved Trajectory Bellman Residual Minimization

RI-TBRM is the optional value-baseline branch in this repository. The official
SAO path is unchanged when `actor.ri_tbrm.enabled=false` (the default).

## Method

TBRM uses the first response-position log partition as a prompt value:

$$
U(x)=\log\sum_y \exp\!\left(z(x,y)/T\right).
$$

RI-TBRM replaces the learned prompt value with a frozen offline reference value
`v(x)` and a trainable correction:

$$
V(x)=v(x)+U_\theta(x)-U_{\text{ref}}(x).
$$

The residual can be written either in `reward/beta` units,

$$
\text{residual}=V(x)+\log\frac{\pi_\theta}{\pi_{\text{ref}}}-\frac{r}{\beta},
\qquad
\mathcal{L}=\mathbb{E}\left[\text{residual}^2\right],
$$

or in reward units (the form used by the latest runs):

$$
\text{residual}_r=\beta v(x)+\beta(U_\theta-U_{\text{ref}})-r
+\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}},
\qquad
\mathcal{L}=\mathbb{E}\left[\text{residual}_r^2\right].
$$

The two forms differ only by the constant factor `beta^2`. The reference
policy, `U_ref`, reward and `v(x)` are constants; only current-policy logits and
log-probabilities receive gradients.

### Frozen prompt baseline

`sao.tbrm` supports two checkpoint kinds, dispatched by
`load_prompt_value_model`:

| Kind | Fitted by | Value |
|---|---|---|
| `PromptValueModel` | `--init-mode ridge` | hashed prompt-feature ridge regression |
| `PromptMeanValue` | `--init-mode mean_reward` | `mean(reward / beta)` over k reference rollouts for the exact prompt token sequence |

`PromptMeanValue` writes a JSONL table and falls back to a frozen weighted
global mean for unseen prompts.

## Code map

| Piece | File |
|---|---|
| RI-TBRM loss, log partition, value models, checkpoint loading | [`sao/tbrm.py`](../sao/tbrm.py) |
| Frozen SAO critic as a reward-unit value anchor | [`sao/frozen_critic.py`](../sao/frozen_critic.py) |
| Fit the offline baseline | [`scripts/fit_ri_tbrm_value.py`](../scripts/fit_ri_tbrm_value.py) |
| Collect reference rollouts | [`scripts/collect_ri_tbrm_rollouts.py`](../scripts/collect_ri_tbrm_rollouts.py) |
| Build pooled train/eval datasets | [`scripts/build_pooled_dataset.py`](../scripts/build_pooled_dataset.py) |
| Unit tests (padded + packed, gradients, DIS) | [`tests/test_ri_tbrm.py`](../tests/test_ri_tbrm.py) |
| AReaL integration | [`patches/areal-sao.patch`](../patches/areal-sao.patch) + [`patches/areal-ri-tbrm-fixes.patch`](../patches/areal-ri-tbrm-fixes.patch) |
| Example config | [`configs/phase2_hard_ri_tbrm.yaml`](../configs/phase2_hard_ri_tbrm.yaml) |
| 2-GPU B300 launcher | [`scripts/train_ri_tbrm_b300.sh`](../scripts/train_ri_tbrm_b300.sh) |

## Packed attention / logprob alignment fix

### Symptom

At step 1 the actor, rollout policy and reference policy are the same weights,
so the per-token logprob ratio should be ~1. Before the fix, the RI-TBRM
diagnostic reported

```
ppo_actor/update/ri_tbrm_logp_ratio_raw     0.039–0.041
ppo_actor/update/ri_tbrm_logp_ratio_rolled  0.039–0.041
```

PPO and DIS ratios built from these logprobs were corrupted in the same way.

### Root cause

AReaL's FSDP packed-microbatch path set:

```python
attention_mask={"full_attention": None, "sliding_attention": None}
```

For Qwen3, that layer-type dict makes `Qwen3Model` skip
`create_causal_mask` entirely. SDPA/eager/flex then apply a single causal mask
over the whole packed batch, so every sequence after the first one in a pack
attends to the preceding sequences. Training logprobs are wrong while vLLM
rollout logprobs (one sequence per request) are correct.

### Fix

Set `attention_mask=None` and let transformers build the block-diagonal packed
causal mask from `position_ids`; use `attn_impl: flex_attention` for
actor/critic/ref. The patch is
[`patches/areal-ri-tbrm-fixes.patch`](../patches/areal-ri-tbrm-fixes.patch).
`scripts/bootstrap_areal.sh` applies it after the base SAO patch.

After the fix, step-1 `ri_tbrm_logp_ratio_raw` / `rolled` are **~0.999**. The
diagnostic metrics stay in the stats table, and
[`tests/test_logprob_align.py`](../tests/test_logprob_align.py) checks
same-weight recomputation on a GPU.

> Note: the batch-320 runs also changed batch size, step count and attention
> backend, so their final scores are not a controlled ablation of the attention
> fix alone. The direct evidence is the same-weight logprob ratio above.

## Fitting the baseline

```bash
python scripts/fit_ri_tbrm_value.py \
  --rollouts artifacts/ri_tbrm_value/reference_rollouts.jsonl \
  --output artifacts/ri_tbrm_value/value_mean.pt \
  --init-mode mean_reward --table-split all --k 8 \
  --table-output artifacts/ri_tbrm_value/value_table_k8.jsonl \
  --backup-table-output artifacts/ri_tbrm_value/value_table_k8.backup.jsonl \
  --metrics artifacts/ri_tbrm_value/value_mean.metrics.json
```

Then point the config at the checkpoint:

```yaml
actor:
  kl_ctl: 0.02            # beta
  use_decoupled_loss: true
  recompute_logprob: false
  rejection_sampling: null
  adv_norm: null
  reward_norm: null
  ri_tbrm:
    enabled: true
    value_checkpoint: ${SAO_WS}/artifacts/ri_tbrm_value/value_mean.pt
    value_dim: 512
    value_hash_seed: 17
```

RI-TBRM requires the v1 AReaL train controller and does not use PPO
rejection sampling, advantage normalization or reward normalization.

## Results

Batch 320, 500 steps, `flex_attention`, all **7,500** `gsm8k_hard_pooled`
prompts × 8 samples at final eval:

| Model | Mean reward | 95% CI | Δ vs reference |
|---|---:|---:|---:|
| Reference (k=8) | 0.3874 | — | — |
| **SAO 500** | **0.6067** | 0.5961–0.6171 | **+0.2193** |
| RI-TBRM β=0.02, 500 | 0.4236 | 0.4131–0.4339 | +0.0362 |
| RI-TBRM β=0.002 / reward-scale loss, 500 | 0.4963 | 0.4856–0.5067 | +0.1089 |

The exact ~0.5 run is
[`configs/phase2_hard_ri_tbrm_beta0p002_newloss_batch320.yaml`](../configs/phase2_hard_ri_tbrm_beta0p002_newloss_batch320.yaml):
β=0.002, reward-scale loss, no DIS, 320 prompts/step, 500 steps,
`flex_attention`, frozen `PromptMeanValue` baseline.

Curves:

- [SAO batch-320 500-step reward](figures/sao-batch320-500step-reward.png)
- [RI-TBRM β=0.02 reward](figures/ri-tbrm-beta0p02-batch320-500step-reward.png)
- [RI-TBRM β=0.002 reward](figures/ri-tbrm-beta0p002-batch320-500step-reward.png)
- [Combined reward / KL / length / clip diagnostics](figures/batch320-sao-vs-ri-tbrm-training.png)

The β=0.02 run had a large 5 s verifier-timeout rate in the middle of training;
after correcting for timeouts its curve is nearly flat and matches the final
eval (last-50 0.4255 vs eval 0.4236). The β=0.002 reward-scale run is the
strongest RI-TBRM variant so far, but still below SAO.

Full reports:

- [Batch-320 SAO vs RI-TBRM](experiments/batch320-sao-vs-ri-tbrm.md)
- [RI-TBRM β=0.002](experiments/ri-tbrm-beta0p002.md)

## Reproduce

```bash
# 1) AReaL + patches
bash scripts/bootstrap_areal.sh
export AREAL_ROOT=$PWD/vendor/AReaL
export PYTHONPATH=$AREAL_ROOT:$PWD

# 2) build the frozen value table (offline reference rollouts required)
python scripts/fit_ri_tbrm_value.py --help

# 3) train on two GPUs (the launcher expects B300s; edit the check for other
#    hardware).  Set MODEL_ROOT and either SAO_VALUE_DIR or
#    RI_TBRM_VALUE_CHECKPOINT first.
export MODEL_ROOT=/path/to/models
export SAO_VALUE_DIR=/path/to/sao_critic_or_value_checkpoint
bash scripts/train_ri_tbrm_b300.sh train
```

Or launch one config directly:

```bash
bash scripts/launch_experiment.sh configs/phase2_hard_ri_tbrm.yaml
```

No model weights, datasets or checkpoints are stored in this repository.
