from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

areal = pytest.importorskip("areal")

from areal.api.cli_args import NormConfig, RejectionSamplingConfig  # noqa: E402
from areal.utils.data import Normalization  # noqa: E402
from areal.utils.functional import apply_rejection_sampling  # noqa: E402


@pytest.mark.integration
def test_sao_token_aligns_actions_and_uses_frozen_value_predictions() -> None:
    from areal.trainer.ppo.actor import PPOActor

    class Anchor(torch.nn.Module):
        def forward(self, ids, attention):
            return attention.float() * 0.25

    actor = SimpleNamespace(
        value_model=Anchor(),
        config=SimpleNamespace(
            sao_token=True, overlong_reward_penalty=False, use_decoupled_loss=True
        ),
        ri_tbrm_enabled=False, reward_bias=0.0, reward_scaling=1.0,
        reward_clip=10.0, reward_norm=None, kl_ctl=0.5,
        adv_norm=Normalization(NormConfig(mean_level="batch", std_level=None)),
    )
    x = torch.zeros(1, 6)
    data = dict(
        input_ids=x.long(), rewards=torch.ones(1),
        attention_mask=torch.tensor([[1, 1, 1, 1, 1, 0]]),
        loss_mask=torch.tensor([[0, 0, 1, 0, 1, 1]]),
        logprobs=x - 7, prox_logp=torch.tensor([[-9., -2., -9., -4., -9., -9.]]),
        ref_logp=x - 1, tbrm_u_prox=x + 1, tbrm_u_ref=x,
    )
    result = PPOActor._compute_advantages(actor, data)
    valid = result["loss_mask"].bool()
    assert valid.tolist() == [[False, True, False, True, False, False]]
    torch.testing.assert_close(result["advantages"][valid], torch.tensor([0.25, -0.25]))
    assert "returns" not in result and "values" not in result
    torch.testing.assert_close(result["tbrm_v_reward"][valid], torch.tensor([0.25, 0.25]))
    torch.testing.assert_close(result["tot_rewards"][valid], torch.tensor([2.5, 2.]))
    torch.testing.assert_close(result["sao_u_grad"][valid], torch.tensor([-1.125, -0.875]))


@pytest.mark.integration
def test_sao_token_dis_rejection_preserves_each_partition_gradient() -> None:
    from areal.trainer.ppo.actor import grpo_loss_fn

    logp = torch.tensor([-1., -2., -3.], requires_grad=True)
    u = torch.tensor([2., 3., 4.], requires_grad=True)
    data = dict(
        loss_mask=torch.tensor([True, True, False]), logprobs=torch.tensor([-5., -2., 0.]),
        prox_logp=logp.detach(), advantages=torch.tensor([1., -1., 0.]),
        sao_u_grad=torch.tensor([-0.2, 0.3, 0.]), tbrm_u_ref=torch.zeros_like(u),
        cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
    )
    loss = grpo_loss_fn(
        logp, torch.zeros_like(logp), data, eps_clip=0.3, eps_clip_higher=5.0,
        c_clip=None, rejection_sampling=RejectionSamplingConfig(lower=0.3, upper=5.0),
        use_decoupled_loss=True, log_partition=u,
    )
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([0., 0.5, 0.]))
    torch.testing.assert_close(u.grad, torch.tensor([-0.1, 0.15, 0.]))


@pytest.mark.integration
def test_running_mean_uses_previous_batches_as_baseline() -> None:
    norm = Normalization(
        NormConfig(mean_level="running", std_level=None, running_window=2)
    )
    first = norm(torch.tensor([1.0, 3.0]))
    second = norm(torch.tensor([5.0, 7.0]))
    assert torch.allclose(first, torch.tensor([-1.0, 1.0]))
    assert torch.allclose(second, torch.tensor([3.0, 5.0]))


@pytest.mark.integration
def test_dis_masks_out_of_band_tokens() -> None:
    loss_mask = torch.ones(1, 3, dtype=torch.bool)
    result = apply_rejection_sampling(
        proximal_logprobs=torch.log(torch.tensor([[0.5, 1.0, 7.0]])),
        old_logprobs=torch.zeros(1, 3),
        loss_mask=loss_mask,
        cu_seqlens=None,
        config=RejectionSamplingConfig(
            level="token",
            metric="ratio",
            action="mask",
            # 0.5 is below the lower bound and 7.0 is above the upper bound;
            # 1.0 is the only in-band token.
            lower=0.6,
            upper=5.0,
        ),
    )
    assert result.loss_mask.tolist() == [[False, True, False]]
    assert result.filtered_fraction == pytest.approx(2 / 3)


@pytest.mark.integration
def test_sao_token_clipped_value_advantages_use_pure_u_and_raw_reward() -> None:
    from areal.trainer.ppo.actor import PPOActor

    class Anchor(torch.nn.Module):
        def forward(self, ids, attention):
            return attention.float() * 0.25

    actor = SimpleNamespace(
        value_model=Anchor(),
        config=SimpleNamespace(
            sao_token=True,
            sao_token_clipped_value=True,
            overlong_reward_penalty=False,
            use_decoupled_loss=True,
        ),
        ri_tbrm_enabled=False,
        reward_bias=0.0,
        reward_scaling=1.0,
        reward_clip=10.0,
        reward_norm=None,
        kl_ctl=0.5,
        adv_norm=None,
    )
    x = torch.zeros(1, 6)
    data = dict(
        input_ids=x.long(),
        rewards=torch.ones(1),
        attention_mask=torch.tensor([[1, 1, 1, 1, 1, 0]]),
        loss_mask=torch.tensor([[0, 0, 1, 0, 1, 1]]),
        logprobs=x - 7,
        prox_logp=torch.full((1, 6), -2.0),
        ref_logp=torch.full((1, 6), -1.0),
        tbrm_u_prox=torch.full((1, 6), 1.0),
        tbrm_u_ref=torch.zeros(1, 6),
    )
    result = PPOActor._compute_advantages(actor, data)
    valid = result["loss_mask"].bool()
    assert valid.tolist() == [[False, True, False, True, False, False]]
    expected_old = torch.tensor([0.75, 0.75])
    torch.testing.assert_close(result["sao_v_old"][valid], expected_old)
    torch.testing.assert_close(result["sao_v_target"][valid], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(result["advantages"][valid], torch.tensor([0.25, 0.25]))
    assert "sao_u_grad" not in result
    assert "sao_v_old" in result and "sao_v_target" in result


@pytest.mark.integration
def test_sao_clipped_value_loss_weight_and_gradient_in_actor_loss() -> None:
    from areal.trainer.ppo.actor import grpo_loss_fn

    logp = torch.zeros(1, 2, requires_grad=True)
    u = torch.tensor([[0.9, 0.5]], requires_grad=True)
    data = dict(
        loss_mask=torch.tensor([[True, True]]),
        logprobs=torch.zeros(1, 2),
        prox_logp=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        tbrm_v_reward=torch.zeros(1, 2),
        tbrm_u_ref=torch.zeros(1, 2),
        sao_v_old=torch.full((1, 2), 0.5),
        sao_v_target=torch.ones(1, 2),
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
    )
    loss = grpo_loss_fn(
        logp,
        torch.zeros_like(logp),
        data,
        eps_clip=0.3,
        eps_clip_higher=5.0,
        c_clip=None,
        rejection_sampling=None,
        use_decoupled_loss=True,
        log_partition=u,
        sao_value_beta=1.0,
        sao_value_eps_clip=0.2,
        sao_value_loss_weight=2.0,
    )
    torch.testing.assert_close(loss, torch.tensor(0.34))
    loss.backward()
    torch.testing.assert_close(u.grad, torch.tensor([[0.0, -1.0]]))
