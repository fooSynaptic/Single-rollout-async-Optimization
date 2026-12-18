from pathlib import Path

import pytest
import torch

from sao.frozen_critic import FrozenSAOValue
from sao.tbrm import prepare_sao_token_batch, sao_partition_loss, suffix_tbrm_loss

transformers = pytest.importorskip("transformers", minversion="4.51")


@pytest.fixture(params=["token_classifier", "head_with_bias", "head_without_bias"])
def checkpoint(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[torch.nn.Module, torch.nn.Linear | None]:
    config = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_labels=1 if request.param == "token_classifier" else 2,
    )
    if request.param == "token_classifier":
        model = transformers.AutoModelForTokenClassification.from_config(config)
        head = None
    else:
        model = transformers.AutoModel.from_config(config)
        head = torch.nn.Linear(config.hidden_size, 1, bias=request.param == "head_with_bias")
        torch.save(
            {"head": head.state_dict(), "mode": "sao", "output_units": "reward", "beta": 0.002},
            tmp_path / "value_head.pt",
        )
    model.eval().save_pretrained(tmp_path)
    return model, head


def test_frozen_sao_matches_every_prefix_in_reward_units(tmp_path: Path, checkpoint) -> None:
    model, head = checkpoint
    critic = FrozenSAOValue(tmp_path)
    ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 0, 0]])
    mask = ids.ne(0)
    values = critic(ids, mask)
    assert values.shape == ids.shape
    assert values.dtype == torch.float32
    assert not values.requires_grad
    assert all(not module.training for module in critic.modules())
    assert all(not parameter.requires_grad for parameter in critic.parameters())
    with torch.no_grad():
        for row, length in enumerate(mask.sum(-1).tolist()):
            for end in range(1, length + 1):
                prefix = model(input_ids=ids[row : row + 1, :end], use_cache=False)
                expected = prefix.logits if head is None else head(prefix.last_hidden_state)
                torch.testing.assert_close(values[row, end - 1], expected[0, -1, 0])


def test_frozen_sao_keeps_tbrm_partition_gradient(tmp_path: Path, checkpoint) -> None:
    critic = FrozenSAOValue(tmp_path)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    mask = torch.tensor([[False, True, True, True, False]])
    x = torch.zeros_like(ids, dtype=torch.float32)
    u = torch.tensor([[0., 0.5, -0.25, 1., 0.]], requires_grad=True)
    data = dict(
        input_ids=ids, attention_mask=ids.ne(0), loss_mask=mask,
        prox_logp=torch.tensor([[0., -1., -2., -0.5, 0.]]), ref_logp=x - 1,
        tbrm_u_prox=u, tbrm_u_ref=x, tbrm_reward=mask.float() * ids.eq(4),
    )
    before = critic(ids, ids.ne(0))
    data.update(prepare_sao_token_batch(data, critic, mask, torch.ones(1), beta=0.2))
    torch.testing.assert_close(data["tbrm_v_reward"], before * mask)
    loss, _ = suffix_tbrm_loss(data["prox_logp"], u, data, beta=0.2)
    expected, = torch.autograd.grad(loss, u)
    sao_partition_loss(u, data).backward()
    torch.testing.assert_close(u.grad, expected)
    assert torch.count_nonzero(u.grad) == mask.sum()
    assert all(p.grad is None and not p.requires_grad for p in critic.parameters())


def test_rejects_critic_in_scaled_units(tmp_path: Path) -> None:
    torch.save({"mode": "sao", "output_units": "reward/beta"}, tmp_path / "value_head.pt")
    with pytest.raises(ValueError, match="reward units"):
        FrozenSAOValue(tmp_path)
