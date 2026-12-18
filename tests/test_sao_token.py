import math

import pytest
import torch

from sao.tbrm import (
    PromptMeanValue,
    prepare_sao_token_batch,
    prepare_sao_token_clipped_value_batch,
    sao_clipped_value_loss,
    sao_partition_loss,
    sao_policy_ratio_clip_loss,
)


class StateValues(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.nn.Parameter(values.flatten())

    def forward(self, input_ids, attention_mask):
        assert not torch.is_grad_enabled()
        return self.values[input_ids] * attention_mask


def test_sao_token_uses_each_suffix_with_frozen_state_values():
    generator = torch.Generator().manual_seed(15)
    beta = 0.17
    mask = torch.tensor([[0, 1, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    logits = torch.randn(2, 6, 7, generator=generator, requires_grad=True)
    ref_logits = torch.randn(2, 6, 7, generator=generator, requires_grad=True)
    values = torch.randn(2, 6, generator=generator)
    anchor = StateValues(values)
    rewards = torch.tensor([1.0, -0.5], requires_grad=True)
    logp = logits.log_softmax(-1)[..., 2]
    partition = logits.logsumexp(-1)
    ref_logp = ref_logits.log_softmax(-1)[..., 2]
    ref_u = ref_logits.logsumexp(-1)
    data = dict(
        input_ids=torch.arange(12).reshape(2, 6), attention_mask=torch.ones_like(mask),
        prox_logp=logp, tbrm_u_prox=partition,
        ref_logp=ref_logp, tbrm_u_ref=ref_u, loss_mask=mask,
    )
    targets = prepare_sao_token_batch(data, anchor, mask, rewards, beta=beta)
    assert "values" not in targets and "returns" not in targets
    torch.testing.assert_close(targets["tbrm_v_reward"][mask], values[mask])
    assert all(not x.requires_grad for x in targets.values())
    assert all(torch.count_nonzero(x[~mask]) == 0 for x in targets.values())
    data.update(targets)
    terms = []
    for i, t in mask.nonzero().tolist():
        future = mask[i, t:]
        ratio = (logp[i, t:] - ref_logp[i, t:].detach())[future].sum()
        correction = partition[i, t] - ref_u[i, t].detach()
        target = rewards[i].detach() - beta * (correction + ratio)
        torch.testing.assert_close(data["tot_rewards"][i, t], target)
        torch.testing.assert_close(data["advantages"][i, t], target - values[i, t])
        terms.append((values[i, t] - target).square())
    joint = torch.stack(terms).mean() / 2
    expected_u, = torch.autograd.grad(joint, partition, retain_graph=True)
    torch.testing.assert_close(data["sao_u_grad"] / mask.sum(), expected_u)

    ratio = (logp - data["prox_logp"].detach()).exp()
    policy_loss = -(ratio * data["advantages"])[mask].mean()
    packed = {key: x.flatten() for key, x in data.items()}
    actor_loss = policy_loss + sao_partition_loss(partition.flatten(), packed)
    expected_actor = -(logp * data["advantages"])[mask].mean() + (partition * expected_u).sum()
    expected_logits, = torch.autograd.grad(expected_actor, logits, retain_graph=True)
    actor_loss.backward()
    torch.testing.assert_close(logits.grad, expected_logits)
    assert anchor.values.grad is None
    assert ref_logits.grad is None and rewards.grad is None


def test_sao_token_uses_per_prompt_reward_ref_baseline_from_table():
    beta = 0.002
    attention = torch.tensor(
        [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool
    )
    original_response = torch.tensor(
        [[0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0]], dtype=torch.bool
    )
    actions = torch.roll(original_response, shifts=-1, dims=-1)
    actions[:, -1] = False
    zeros = torch.zeros(2, 6)
    data = dict(
        input_ids=torch.tensor([[1, 2, 3, 4, 5, 0], [5, 6, 7, 8, 0, 0]]),
        attention_mask=attention,
        prox_logp=zeros,
        ref_logp=zeros,
        tbrm_u_prox=zeros,
        tbrm_u_ref=zeros,
        loss_mask=original_response,
    )
    model = PromptMeanValue(
        keys=[[1, 2], [5]],
        values=[250.0, 100.0],
        counts=[8, 8],
        fallback=50.0,
    )
    result = prepare_sao_token_batch(
        data, model, actions, torch.tensor([1.0, 0.0]), beta=beta
    )
    expected = torch.zeros(2, 6)
    expected[0, actions[0]] = beta * 250.0
    expected[1, actions[1]] = beta * 100.0
    torch.testing.assert_close(result["tbrm_v_reward"], expected)
    torch.testing.assert_close(
        result["advantages"][actions],
        torch.tensor([0.5, 0.5, 0.5, -0.2, -0.2, -0.2]),
    )
    assert all(not x.requires_grad for x in result.values())


def test_masked_suffix_and_u_gradient_survive_advantage_normalization():
    mask = torch.tensor([[1, 1, 0, 1, 0]], dtype=torch.bool)
    u = torch.ones(1, 5, requires_grad=True)
    data = dict(
        input_ids=torch.arange(5).reshape(1, 5), attention_mask=torch.ones_like(mask),
        prox_logp=torch.tensor([[-2., -3., 99., -1., 99.]]),
        ref_logp=torch.full_like(u, -1.), tbrm_u_prox=u, tbrm_u_ref=u.detach(),
        loss_mask=mask,
    )
    anchor = StateValues(torch.zeros_like(u))
    data.update(prepare_sao_token_batch(data, anchor, mask, torch.tensor([1.]), beta=0.5))
    torch.testing.assert_close(data["advantages"], torch.tensor([[2.5, 2., 0., 1., 0.]]))
    torch.testing.assert_close(data["kl_rewards"], torch.tensor([[0.5, 1., 0., 0., 0.]]))
    data["advantages"].zero_()
    sao_partition_loss(u, data).backward()
    torch.testing.assert_close(u.grad, torch.tensor([[-1.25, -1., 0., -0.5, 0.]]) / 3)


def test_equal_policies_preserve_value_units():
    mask = torch.tensor([[0, 1, 1, 0]], dtype=torch.bool)
    x = torch.ones_like(mask, dtype=torch.float32)
    data = dict(input_ids=torch.arange(4).reshape(1, 4), attention_mask=x.bool(),
                prox_logp=x, ref_logp=x, tbrm_u_prox=x, tbrm_u_ref=x)
    anchor = StateValues(x * 0.25)
    result = prepare_sao_token_batch(data, anchor, mask, torch.tensor([1.]), beta=0.002)
    torch.testing.assert_close(result["tot_rewards"], mask.float())
    torch.testing.assert_close(result["advantages"], torch.tensor([[0., 0.75, 0.75, 0.]]))
    with pytest.raises(ValueError, match="action"):
        prepare_sao_token_batch(data, anchor, ~x.bool(), torch.tensor([1.]), beta=0.002)


def test_clipped_value_batch_uses_pure_u_old_value_and_raw_reward_target():
    beta = 0.2
    mask = torch.tensor([[0, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    attention = torch.ones(2, 4, dtype=torch.bool)
    data = dict(
        input_ids=torch.arange(8).reshape(2, 4),
        attention_mask=attention,
        prox_logp=torch.full((2, 4), -2.0),
        ref_logp=torch.full((2, 4), -3.0),
        tbrm_u_prox=torch.tensor([[0.0, 2.0, 4.0, 0.0], [1.0, 3.0, 0.0, 0.0]]),
        tbrm_u_ref=torch.tensor([[0.0, 1.0, 1.0, 0.0], [1.0, 2.0, 0.0, 0.0]]),
        loss_mask=mask,
    )
    anchor = StateValues(torch.full((2, 4), 0.25))
    rewards = torch.tensor([1.0, 0.0])
    result = prepare_sao_token_clipped_value_batch(
        data, anchor, mask, rewards, beta=beta
    )
    assert "sao_u_grad" not in result
    assert all(not x.requires_grad for x in result.values())
    old_expected = torch.zeros(2, 4)
    old_expected[0, 1] = 0.25 + beta * 1.0
    old_expected[0, 2] = 0.25 + beta * 3.0
    old_expected[1, 0] = 0.25 + beta * 0.0
    old_expected[1, 1] = 0.25 + beta * 1.0
    torch.testing.assert_close(result["sao_v_old"], old_expected)
    torch.testing.assert_close(result["tbrm_v_reward"], torch.where(mask, 0.25, 0.0))
    target_expected = torch.zeros(2, 4)
    target_expected[0, 1:3] = 1.0
    torch.testing.assert_close(result["sao_v_target"], target_expected)
    torch.testing.assert_close(
        result["advantages"], target_expected - old_expected
    )
    empty_row_mask = torch.tensor([[0, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
    with pytest.raises(ValueError, match="action"):
        prepare_sao_token_clipped_value_batch(
            data, anchor, empty_row_mask, rewards, beta=beta
        )
    with pytest.raises(ValueError, match="beta"):
        prepare_sao_token_clipped_value_batch(data, anchor, mask, rewards, beta=0.0)


def test_clipped_value_loss_matches_ppo_critic_clipping_and_gradient():
    mask = torch.tensor([[1, 1]], dtype=torch.bool)
    u = torch.tensor([[0.9, 0.5]], requires_grad=True)
    data = dict(
        loss_mask=mask,
        tbrm_v_reward=torch.zeros(1, 2),
        tbrm_u_ref=torch.zeros(1, 2),
        sao_v_old=torch.full((1, 2), 0.5),
        sao_v_target=torch.ones(1, 2),
    )
    loss, stats = sao_clipped_value_loss(u, data, beta=1.0, eps_clip=0.2)
    # Token 0: new=0.9 -> clipped=0.7, clipped loss .09 > unclipped .01.
    # Token 1: new=0.5 inside band; clipped == unclipped loss .25.
    torch.testing.assert_close(loss, torch.tensor(0.17))
    assert stats["clip_mask"].tolist() == [[True, False]]
    torch.testing.assert_close(stats["raw_loss"], 0.13)
    torch.testing.assert_close(stats["clipped_loss"], 0.17)
    loss.backward()
    torch.testing.assert_close(u.grad, torch.tensor([[0.0, -0.5]]))
    with pytest.raises(ValueError, match="eps_clip"):
        sao_clipped_value_loss(u, data, beta=1.0, eps_clip=0.0)
    with pytest.raises(ValueError, match="sao_v_old"):
        sao_clipped_value_loss(u, {"loss_mask": mask, "tbrm_v_reward": torch.zeros(1, 2),
                                   "tbrm_u_ref": torch.zeros(1, 2)}, beta=1.0)


def test_value_only_policy_ratio_clip_penalty_and_gradient():
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    prox = torch.full((1, 4), -2.0)
    # log ratios: 0 (ratio 1 inside), log 1.4 (outside high), log 0.7 (outside low), masked.
    current = torch.tensor(
        [[-2.0, -2.0 + 0.3364722366, -2.0 - 0.3566749439, 0.0]],
        requires_grad=True,
    )
    penalty, stats = sao_policy_ratio_clip_loss(current, prox, mask, eps=0.2)
    upper_log = math.log(1.2)
    lower_log = math.log(0.8)
    over = 0.3364722366 - upper_log
    under = lower_log - (-0.3566749439)
    expected = (over**2 + under**2) / 3
    torch.testing.assert_close(penalty, torch.tensor(expected))
    assert stats["clip_mask"].tolist() == [[False, True, True, False]]
    assert stats["cap_mask"].tolist() == [[False, False, False, False]]
    penalty.backward()
    grad = current.grad
    torch.testing.assert_close(grad[0, 0], torch.tensor(0.0))
    torch.testing.assert_close(grad[0, 3], torch.tensor(0.0))
    torch.testing.assert_close(grad[0, 1], torch.tensor(2 * over / 3), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad[0, 2], torch.tensor(-2 * under / 3), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="eps"):
        sao_policy_ratio_clip_loss(current, prox, mask, eps=1.0)
    with pytest.raises(ValueError, match="max_log_violation"):
        sao_policy_ratio_clip_loss(current, prox, mask, eps=0.2, max_log_violation=0.0)


def test_value_only_policy_ratio_clip_huber_caps_per_token_gradient():
    mask = torch.ones(1, 2, dtype=torch.bool)
    prox = torch.zeros(1, 2)
    current = torch.tensor([[5.0, 0.0]], requires_grad=True)
    penalty, stats = sao_policy_ratio_clip_loss(
        current, prox, mask, eps=0.2, max_log_violation=1.0
    )
    over = 5.0 - math.log(1.2)
    expected_single = 1.0 * (2.0 * over - 1.0)  # Huber tail
    torch.testing.assert_close(penalty, torch.tensor(expected_single / 2))
    assert stats["clip_mask"].tolist() == [[True, False]]
    assert stats["cap_mask"].tolist() == [[True, False]]
    penalty.backward()
    # Bounded per-token gradient: 2*cap / 2 = 1 for the outlier; zero inside band.
    torch.testing.assert_close(current.grad, torch.tensor([[1.0, 0.0]]))
