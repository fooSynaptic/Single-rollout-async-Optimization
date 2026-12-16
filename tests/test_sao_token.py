import pytest
import torch

from sao.tbrm import sao_partition_loss, sao_token_advantages


def test_sao_token_uses_each_suffix_for_ppo_value_and_partition_gradients():
    generator = torch.Generator().manual_seed(15)
    beta = 0.17
    mask = torch.tensor([[0, 1, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    logits = torch.randn(2, 6, 7, generator=generator, requires_grad=True)
    ref_logits = torch.randn(2, 6, 7, generator=generator, requires_grad=True)
    values = torch.randn(2, 6, generator=generator, requires_grad=True)
    rewards = torch.tensor([1.0, -0.5], requires_grad=True)
    logp = logits.log_softmax(-1)[..., 2]
    partition = logits.logsumexp(-1)
    ref_logp = ref_logits.log_softmax(-1)[..., 2]
    ref_u = ref_logits.logsumexp(-1)
    data = dict(
        values=values, prox_logp=logp, tbrm_u_prox=partition,
        ref_logp=ref_logp, tbrm_u_ref=ref_u, loss_mask=mask,
    )
    targets = sao_token_advantages(data, mask, rewards, beta=beta)
    assert all(not x.requires_grad for x in targets.values())
    assert all(torch.count_nonzero(x[~mask]) == 0 for x in targets.values())
    data.update(targets)
    terms = []
    for i, t in mask.nonzero().tolist():
        future = mask[i, t:]
        ratio = (logp[i, t:] - ref_logp[i, t:].detach())[future].sum()
        correction = partition[i, t] - ref_u[i, t].detach()
        target = rewards[i].detach() - beta * (correction + ratio)
        torch.testing.assert_close(data["returns"][i, t], target)
        terms.append((values[i, t] - target).square())
    joint = torch.stack(terms).mean() / 2
    expected_v, expected_u = torch.autograd.grad(joint, (values, partition), retain_graph=True)
    torch.testing.assert_close(-data["advantages"] / mask.sum(), expected_v)
    torch.testing.assert_close(data["sao_u_grad"] / mask.sum(), expected_u)

    ratio = (logp - data["prox_logp"].detach()).exp()
    policy_loss = -(ratio * data["advantages"])[mask].mean()
    packed = {key: x.flatten() for key, x in data.items()}
    actor_loss = policy_loss + sao_partition_loss(partition.flatten(), packed)
    expected_actor = (logp * expected_v + partition * expected_u).sum()
    expected_logits, = torch.autograd.grad(expected_actor, logits, retain_graph=True)
    actor_loss.backward()
    torch.testing.assert_close(logits.grad, expected_logits)
    assert values.grad is None
    value_loss = (values - data["returns"])[mask].square().mean() / 2
    value_loss.backward()
    torch.testing.assert_close(values.grad, expected_v)
    assert torch.count_nonzero(values.grad) == mask.sum()
    torch.testing.assert_close(logits.grad, expected_logits)
    assert ref_logits.grad is None and rewards.grad is None


def test_masked_suffix_and_u_gradient_survive_advantage_normalization():
    mask = torch.tensor([[1, 1, 0, 1, 0]], dtype=torch.bool)
    u = torch.ones(1, 5, requires_grad=True)
    data = dict(
        values=torch.zeros_like(u), prox_logp=torch.tensor([[-2., -3., 99., -1., 99.]]),
        ref_logp=torch.full_like(u, -1.), tbrm_u_prox=u, tbrm_u_ref=u.detach(),
        loss_mask=mask,
    )
    data.update(sao_token_advantages(data, mask, torch.tensor([1.]), beta=0.5))
    torch.testing.assert_close(data["returns"], torch.tensor([[2.5, 2., 0., 1., 0.]]))
    torch.testing.assert_close(data["advantages"], torch.tensor([[2.5, 2., 0., 1., 0.]]))
    torch.testing.assert_close(data["kl_rewards"], torch.tensor([[0.5, 1., 0., 0., 0.]]))
    data["advantages"].zero_()
    sao_partition_loss(u, data).backward()
    torch.testing.assert_close(u.grad, torch.tensor([[-1.25, -1., 0., -0.5, 0.]]) / 3)


def test_equal_policies_preserve_value_units():
    mask = torch.tensor([[0, 1, 1, 0]], dtype=torch.bool)
    x = torch.ones_like(mask, dtype=torch.float32)
    data = dict(values=x * 0.25, prox_logp=x, ref_logp=x, tbrm_u_prox=x, tbrm_u_ref=x)
    result = sao_token_advantages(data, mask, torch.tensor([1.]), beta=0.002)
    torch.testing.assert_close(result["returns"], mask.float())
    torch.testing.assert_close(result["advantages"], torch.tensor([[0., 0.75, 0.75, 0.]]))
    with pytest.raises(ValueError, match="action"):
        sao_token_advantages(data, ~x.bool(), torch.tensor([1.]), beta=0.002)
