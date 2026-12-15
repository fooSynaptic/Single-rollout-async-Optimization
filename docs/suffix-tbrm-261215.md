# SAO-initialized token-level suffix TBRM

Use a trained SAO critic with the matching initial actor and tokenizer. Its scalar
head already returns $\beta v_{\mathrm{SAO}}$ in reward units. With identical
actor and reference weights, every valid suffix starts with an error of
`critic(prefix) - terminal_reward`, independent of $\beta$.

## Run on two B300 GPUs

Follow the [environment and data setup](../README.md#quick-start). Use a fresh
`AREAL_ROOT` for [bootstrap](../scripts/bootstrap_areal.sh) if an existing
checkout has the prompt-only actor. Set `MODEL_ROOT` to the directory containing
`Qwen3-4B-Instruct-2507` and `SAO_VALUE_DIR` to the trained critic directory.

```bash
export RI_TBRM_VALUE_SOURCE=sao
bash scripts/train_ri_tbrm_b300.sh render
bash scripts/train_ri_tbrm_b300.sh train
```

The [launcher](../scripts/train_ri_tbrm_b300.sh) renders the on-policy settings.
Use `fixed` to disable only the log-partition correction. For the
[prompt-level objective](ri-tbrm.md), select `RI_TBRM_VALUE_SOURCE=mean`
and set `RI_TBRM_VALUE_CHECKPOINT` to a fitted table or ridge checkpoint.

## Inspect a run

Under `ppo_actor/update`, `ri_tbrm_loss/avg` weights trajectories equally.
`ri_tbrm_residual_reward` and `ri_tbrm_value_reward` describe valid action
positions. Compare `ri_tbrm_logp_grad_first_abs` and `ri_tbrm_logp_grad_last_abs`
for the absolute partial derivatives of each trajectory's loss with respect to
its first and last action log probabilities, before batch averaging.

| Check | Source |
|---|---|
| Checkpoint formats and causal prefix values | [FrozenSAOValue](../sao/frozen_critic.py) · [prefix tests](../tests/test_frozen_critic.py) |
| Action alignment and one optimizer step | [Batch tests](../tests/test_tbrm_batch.py) |
| Reward units, suffix boundaries and gradients | [suffix_tbrm_loss](../sao/tbrm.py) · [explicit formula tests](../tests/test_suffix_tbrm.py) |
| Paired offline training | [compare_frozen_sao.py](../scripts/compare_frozen_sao.py) |
