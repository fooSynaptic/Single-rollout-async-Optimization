from __future__ import annotations

import torch

from sao.tbrm import (
    PromptMeanValue,
    PromptMeanValueConfig,
    PromptValueConfig,
    PromptValueModel,
    load_prompt_value_model,
    ri_tbrm_components,
    ri_tbrm_packed_loss,
    ri_tbrm_valid_sequence_count,
    tbrm_log_partition,
)


def _padded_fixture():
    generator = torch.Generator().manual_seed(7)
    batch, seqlen, vocab = 2, 6, 11
    logits = torch.randn(batch, seqlen, vocab, generator=generator, requires_grad=True)
    ref_logits = torch.randn(batch, seqlen, vocab, generator=generator)
    labels = torch.randint(0, vocab, (batch, seqlen), generator=generator)
    logprobs = torch.log_softmax(logits / 0.7, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    ref_logprobs = torch.log_softmax(ref_logits / 0.7, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    log_partition = tbrm_log_partition(logits, temperature=0.7)
    ref_partition = tbrm_log_partition(ref_logits, temperature=0.7)
    # Two prompt tokens, then four response prediction positions after AReaL's shift.
    loss_mask = torch.tensor([[0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0]], dtype=torch.bool)
    rewards = torch.tensor([1.0, 0.0])
    baseline = torch.tensor([100.0, 200.0], requires_grad=True)
    return (
        logits,
        logprobs,
        log_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        baseline,
        loss_mask,
    )


def test_ri_tbrm_formula_and_mask():
    (
        _,
        logprobs,
        log_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        baseline,
        loss_mask,
    ) = _padded_fixture()
    baseline.requires_grad_(False)
    beta = 0.002
    loss, metrics = ri_tbrm_components(
        logprobs,
        log_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        beta,
        baseline,
        loss_mask,
    )
    first = torch.tensor([1, 1])
    rows = torch.arange(2)
    sequence_log_ratio = ((logprobs - ref_logprobs) * loss_mask).sum(-1)
    expected_value = baseline + log_partition[rows, first] - ref_partition[rows, first]
    expected_residual = expected_value + sequence_log_ratio - rewards / beta
    expected_residual_reward = beta * expected_residual
    torch.testing.assert_close(metrics["value"], expected_value)
    torch.testing.assert_close(metrics["residual"], expected_residual)
    torch.testing.assert_close(metrics["residual_reward"], expected_residual_reward)
    torch.testing.assert_close(metrics["reward_ref"], beta * baseline)
    torch.testing.assert_close(loss, expected_residual_reward.square().mean())
    # The final padded position is masked and cannot affect the sequence ratio.
    changed = logprobs.detach().clone()
    changed[0, -1] += 1000
    _, changed_metrics = ri_tbrm_components(
        changed,
        log_partition.detach(),
        ref_logprobs,
        ref_partition,
        rewards,
        beta,
        baseline,
        loss_mask,
    )
    torch.testing.assert_close(changed_metrics["sequence_log_ratio"], metrics["sequence_log_ratio"])


def test_gradient_reaches_current_actor_but_not_reference_or_value():
    (
        _,
        logprobs,
        log_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        baseline,
        loss_mask,
    ) = _padded_fixture()
    ref_logprobs.requires_grad_(True)
    ref_partition.requires_grad_(True)
    loss, _ = ri_tbrm_components(
        logprobs,
        log_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        0.002,
        baseline,
        loss_mask,
    )
    grad_logprobs, grad_partition = torch.autograd.grad(loss, (logprobs, log_partition))
    assert torch.isfinite(grad_logprobs).all()
    assert torch.isfinite(grad_partition).all()
    assert grad_logprobs.abs().sum() > 0
    assert grad_partition.abs().sum() > 0
    assert torch.count_nonzero(grad_logprobs[~loss_mask]) == 0
    assert ref_logprobs.grad is None
    assert ref_partition.grad is None
    assert baseline.grad is None


def test_anchor_invariant_and_zero_residual_anchor():
    logits, logprobs, log_partition, ref_logprobs, ref_partition, rewards, baseline, loss_mask = (
        _padded_fixture()
    )
    baseline.requires_grad_(False)
    # At theta=ref, both current-actor corrections vanish exactly.
    anchor_loss, anchor = ri_tbrm_components(
        ref_logprobs,
        ref_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        0.002,
        baseline,
        loss_mask,
    )
    torch.testing.assert_close(anchor["value"], baseline)
    torch.testing.assert_close(anchor["u_theta"] - anchor["u_ref"], torch.zeros_like(baseline))
    torch.testing.assert_close(anchor["sequence_log_ratio"], torch.zeros_like(baseline))

    # If v(x)=R/beta, the anchor residual and loss are zero.
    anchor_rewards = 0.002 * baseline
    zero_loss, zero = ri_tbrm_components(
        ref_logprobs,
        ref_partition,
        ref_logprobs,
        ref_partition,
        anchor_rewards,
        0.002,
        baseline,
        loss_mask,
    )
    torch.testing.assert_close(zero["residual"], torch.zeros_like(baseline))
    torch.testing.assert_close(zero_loss, torch.zeros_like(zero_loss))
    assert torch.isfinite(anchor_loss)


def test_optimizer_step_updates_actor_and_reduces_residual():
    logits, logprobs, log_partition, ref_logprobs, ref_partition, rewards, baseline, loss_mask = (
        _padded_fixture()
    )
    baseline.requires_grad_(False)
    optimizer = torch.optim.SGD([logits], lr=0.0001)
    initial = logits.detach().clone()
    losses = []
    labels = ((logits.detach() / 0.7).log_softmax(-1) - logprobs.detach().unsqueeze(-1)).abs().argmin(-1)
    for _ in range(20):
        optimizer.zero_grad()
        current_logprobs = torch.log_softmax(logits / 0.7, dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        current_partition = tbrm_log_partition(logits, temperature=0.7)
        loss, _ = ri_tbrm_components(
            current_logprobs,
            current_partition,
            ref_logprobs,
            ref_partition,
            rewards,
            0.002,
            baseline,
            loss_mask,
        )
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    assert not torch.equal(initial, logits.detach())
    assert losses[-1] < losses[0]
    # Reference and offline value remain bitwise unchanged.
    torch.testing.assert_close(baseline, torch.tensor([100.0, 200.0]))


def test_packed_loss_matches_padded_and_sequence_weighting():
    (
        _,
        logprobs,
        log_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        baseline,
        loss_mask,
    ) = _padded_fixture()
    baseline.requires_grad_(False)
    padded_loss, padded_metrics = ri_tbrm_components(
        logprobs,
        log_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        0.002,
        baseline,
        loss_mask,
    )
    # Pack only attended prefix [0:5] for sequence 0 and [0:4] for sequence 1.
    packed_logprobs = torch.cat([logprobs[0, :5], logprobs[1, :4]])
    packed_partition = torch.cat([log_partition[0, :5], log_partition[1, :4]])
    packed_ref = torch.cat([ref_logprobs[0, :5], ref_logprobs[1, :4]])
    packed_mask = torch.cat([loss_mask[0, :5], loss_mask[1, :4]])
    cu = torch.tensor([0, 5, 9])
    first = torch.tensor([1, 6])
    input_data = {
        "loss_mask": packed_mask,
        "cu_seqlens": cu,
        "ref_logp": packed_ref,
        "rewards": rewards,
        "tbrm_v": baseline,
        "tbrm_u_ref": ref_partition[torch.arange(2), torch.tensor([1, 1])],
    }
    packed_loss, packed_metrics = ri_tbrm_packed_loss(
        packed_logprobs, packed_partition, input_data, beta=0.002
    )
    torch.testing.assert_close(packed_loss, padded_loss)
    torch.testing.assert_close(packed_metrics["residual"], padded_metrics["residual"])
    assert ri_tbrm_valid_sequence_count(input_data).item() == 2

    # The actor stores per-sequence anchors in token-aligned tensors so AReaL's
    # microbatch splitter partitions them.  Verify that packed path too.
    token_input = dict(input_data)
    v_tokens = torch.zeros(9)
    u_ref_tokens = torch.zeros(9)
    reward_tokens = torch.zeros(9)
    first_positions = torch.tensor([1, 6])
    v_tokens[first_positions] = baseline
    u_ref_tokens[first_positions] = input_data["tbrm_u_ref"]
    reward_tokens[first_positions] = rewards
    token_input.update(
        tbrm_v=v_tokens,
        tbrm_u_ref=u_ref_tokens,
        tbrm_reward=reward_tokens,
    )
    token_loss, token_metrics = ri_tbrm_packed_loss(
        packed_logprobs, packed_partition, token_input, beta=0.002
    )
    torch.testing.assert_close(token_loss, padded_loss)
    torch.testing.assert_close(token_metrics["residual"], padded_metrics["residual"])


def test_prompt_value_fit_checkpoint_roundtrip_and_freeze(tmp_path):
    prompts = [[i, i + 1, i + 2] for i in range(40)]
    targets = [0.25 * prompt[0] - 0.1 * prompt[2] + 3.0 for prompt in prompts]
    model = PromptValueModel(PromptValueConfig(dim=128, hash_seed=5))
    metrics = model.fit(prompts, targets, ridge=1e-4)
    assert metrics["r2"] > 0.85
    path = tmp_path / "value.pt"
    model.save_checkpoint(path, {"frozen": True, "fixture": True})
    loaded, metadata = PromptValueModel.from_checkpoint(path)
    loaded.assert_frozen()
    assert metadata["fixture"] is True
    torch.testing.assert_close(model.predict_prompts(prompts), loaded.predict_prompts(prompts))
    assert all(not parameter.requires_grad for parameter in loaded.parameters())

    generic, generic_metadata = load_prompt_value_model(path)
    assert isinstance(generic, PromptValueModel)
    assert generic_metadata == metadata
    torch.testing.assert_close(
        generic.predict_prompts(prompts), loaded.predict_prompts(prompts)
    )


def test_prompt_mean_value_lookup_fallback_and_checkpoint(tmp_path):
    keys = [[1, 2, 3], [4, 5]]
    values = [10.0, 20.0]
    counts = [8, 4]
    model = PromptMeanValue(
        PromptMeanValueConfig(fallback="global_mean"),
        keys=keys,
        values=values,
        counts=counts,
        fallback=7.5,
    )
    input_ids = torch.tensor([[1, 2, 3, 99], [4, 5, 99, 99], [9, 9, 9, 9]])
    prompt_mask = torch.tensor(
        [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool
    )
    torch.testing.assert_close(
        model(input_ids, prompt_mask), torch.tensor([10.0, 20.0, 7.5])
    )
    torch.testing.assert_close(
        model.predict_prompts([[1, 2, 3], [4, 5], [6, 7]]),
        torch.tensor([10.0, 20.0, 7.5]),
    )

    path = tmp_path / "mean_value.pt"
    model.save_checkpoint(path, {"frozen": True, "target": "reward / beta"})
    loaded, metadata = load_prompt_value_model(path)
    assert isinstance(loaded, PromptMeanValue)
    loaded.assert_frozen()
    assert metadata == {"frozen": True, "target": "reward / beta"}
    torch.testing.assert_close(
        loaded(input_ids, prompt_mask), torch.tensor([10.0, 20.0, 7.5])
    )
    assert loaded.counts.tolist() == [8.0, 4.0]

    empty = PromptMeanValue(PromptMeanValueConfig(fallback="zero"), fallback=0.0)
    torch.testing.assert_close(
        empty(input_ids, prompt_mask), torch.zeros(input_ids.shape[0])
    )


def test_packed_dis_masks_by_training_over_rollout_ratio():
    # Two packed sequences; seq0 has four response tokens, seq1 has three.
    mask = torch.tensor(
        [False, True, True, True, True, False, True, True, True], dtype=torch.bool
    )
    cu = torch.tensor([0, 5, 9])
    logprobs = torch.zeros(9)
    # Sequence-level DIS: seq0 geometric-mean ratio = 1 (kept),
    # seq1 geometric-mean ratio = 10 (outside [0.3, 5], dropped).
    rollout = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0,
         0.0, -torch.log(torch.tensor(10.0)), -torch.log(torch.tensor(10.0)),
         -torch.log(torch.tensor(10.0))]
    )
    ref = torch.tensor([0.0, -1.0, -1.0, -1.0, -1.0, 0.0, -1.0, -1.0, -1.0])
    value = torch.zeros(9)
    ref_partition = torch.zeros(9)
    reward = torch.zeros(9)
    first_positions = torch.tensor([1, 6])
    value[first_positions] = torch.tensor([100.0, 200.0])
    ref_partition[first_positions] = torch.tensor([10.0, 20.0])
    reward[first_positions] = torch.tensor([1.0, 0.0])
    input_data = {
        "loss_mask": mask,
        "cu_seqlens": cu,
        "ref_logp": ref,
        "logprobs": rollout,
        "rewards": reward,
        "tbrm_v": value,
        "tbrm_u_ref": ref_partition,
        "tbrm_reward": reward,
    }
    loss, metrics = ri_tbrm_packed_loss(
        logprobs,
        torch.zeros(9),
        input_data,
        beta=0.002,
        dis_lower=0.3,
        dis_upper=5.0,
        dis_action="mask",
    )
    # D is the full trajectory log-ratio, not a token-masked subset.
    torch.testing.assert_close(metrics["sequence_log_ratio"], torch.tensor([4.0, 3.0]))
    torch.testing.assert_close(metrics["dis_weight_seq"], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(metrics["dis_keep_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["dis_mask_ratio"], torch.tensor(0.5))
    value0 = value[1] + 0.0 - ref_partition[1]
    value1 = value[6] + 0.0 - ref_partition[6]
    residual0 = value0 + 4.0 - 1.0 / 0.002
    residual1 = value1 + 3.0 - 0.0
    residual0_reward = 0.002 * residual0
    residual1_reward = 0.002 * residual1
    expected = (
        residual0_reward.square() * 1.0 + residual1_reward.square() * 0.0
    ) / 2.0
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        metrics["residual_reward"], torch.tensor([residual0_reward, residual1_reward])
    )
