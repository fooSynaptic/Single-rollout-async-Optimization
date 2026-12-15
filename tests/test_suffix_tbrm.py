import pytest
import torch

from sao.tbrm import ri_tbrm_valid_sequence_count, suffix_tbrm_loss


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("correct", [True, False])
def test_suffix_matches_explicit_residuals_and_gradients(packed, correct):
    beta = 0.125
    mask = torch.tensor([[0, 1, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    generator = torch.Generator().manual_seed(81)
    tensors = [torch.randn(2, 6, generator=generator, requires_grad=True) for _ in range(5)]
    logp, u, ref_logp, ref_u, anchor = tensors
    rewards = torch.tensor([[0., 0., 0.25, 0., 1., 0.], [-0.4, 0., 0., 0., 0., 0.]],
                           requires_grad=True)
    data = dict(loss_mask=mask, ref_logp=ref_logp, tbrm_u_ref=ref_u,
                tbrm_v_reward=anchor, tbrm_reward=rewards)

    def layout(x):
        return torch.cat([x[0], x[1, :2]]) if packed else x

    if packed:
        data = {k: layout(v) for k, v in data.items()}
        data["cu_seqlens"] = torch.tensor([0, 6, 8], dtype=torch.int32)
        assert ri_tbrm_valid_sequence_count(data).item() == 2
    loss, metrics = suffix_tbrm_loss(
        layout(logp), layout(u), data, beta=beta, learn_value_correction=correct
    )
    residuals = torch.zeros_like(logp)
    for row, t in mask.nonzero().tolist():
        future = mask[row, t:]
        ratio = (logp[row, t:] - ref_logp[row, t:].detach())[future].sum()
        delta = u[row, t] - ref_u[row, t].detach() if correct else 0
        target = rewards[row, t:].detach()[future].sum()
        residuals[row, t] = anchor[row, t].detach() + beta * (delta + ratio) - target
    expected = 0.5 * (residuals.square().sum(1) / mask.sum(1)).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics["residual_reward"], layout(residuals))
    expected_grads = torch.autograd.grad(expected, (logp, u), allow_unused=True)
    loss.backward()
    torch.testing.assert_close(logp.grad, expected_grads[0])
    torch.testing.assert_close(u.grad, expected_grads[1])
    assert all(x.grad is None for x in (anchor, ref_logp, ref_u, rewards))
    torch.testing.assert_close(metrics["logp_grad_first_abs"], logp.grad[[0, 1], [1, 0]].abs() * 2)
    torch.testing.assert_close(metrics["logp_grad_last_abs"], logp.grad[[0, 1], [4, 0]].abs() * 2)


@pytest.mark.parametrize("beta", [0.002, 0.5])
def test_same_policy_uses_reward_units_and_every_suffix_sees_terminal_reward(beta):
    mask = torch.tensor([0, 1, 1, 1, 0, 0], dtype=torch.bool)
    logp = torch.zeros(6, requires_grad=True)
    u = torch.ones(6, requires_grad=True)
    data = dict(
        cu_seqlens=torch.tensor([0, 5, 6]),
        loss_mask=mask,
        ref_logp=logp.detach(),
        tbrm_u_ref=u.detach(),
        tbrm_v_reward=torch.tensor([99., 0.125, 0.5, 1., 99., 99.]),
        tbrm_reward=torch.tensor([0., 0., 0., 1., 0., 0.]),
    )
    loss, metrics = suffix_tbrm_loss(logp, u, data, beta=beta)
    errors = torch.tensor([0., -0.875, -0.5, 0., 0., 0.])
    torch.testing.assert_close(metrics["residual_reward"], errors)
    torch.testing.assert_close(loss, errors.square().sum() / 6)
    assert ri_tbrm_valid_sequence_count(data) == 1
    mask.zero_()
    empty_loss, _ = suffix_tbrm_loss(logp, u, data, beta=beta)
    empty_loss.backward()
    assert empty_loss == 0
    assert torch.count_nonzero(logp.grad) == torch.count_nonzero(u.grad) == 0


def test_packed_suffix_rejects_prompt_anchors_and_missing_boundaries():
    x = torch.ones(5)
    data = dict(loss_mask=x, ref_logp=x, tbrm_u_ref=x, tbrm_v_reward=x, tbrm_reward=x)
    with pytest.raises(ValueError, match="cu_seqlens"):
        suffix_tbrm_loss(x, x, data, beta=0.1)
    data["cu_seqlens"] = torch.tensor([0, 2, 5])
    data["tbrm_v_reward"] = torch.ones(2)
    with pytest.raises(ValueError, match="tbrm_v_reward"):
        suffix_tbrm_loss(x, x, data, beta=0.1)
