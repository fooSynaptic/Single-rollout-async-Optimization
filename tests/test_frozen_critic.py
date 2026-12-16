from pathlib import Path

import pytest
import torch

from sao.frozen_critic import FrozenSAOValue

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


def test_export_token_classifier_preserves_values_and_source(tmp_path: Path, checkpoint) -> None:
    critic = FrozenSAOValue(tmp_path)
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
    mask = ids.ne(0)
    values = critic(ids, mask)
    original_config = critic.model.config.to_dict()
    target = tmp_path / "hf"
    critic.export_token_classifier(target)

    assert not (target / "value_head.pt").exists()
    model, info = transformers.AutoModelForTokenClassification.from_pretrained(
        target, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert model.config.num_labels == 1
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
    torch.testing.assert_close(logits.squeeze(-1), values)
    if critic.head is not None and critic.head.bias is None:
        assert model.score.bias.item() == 0
    assert critic.model.config.to_dict() == original_config
    assert all(not parameter.requires_grad for parameter in critic.parameters())
    torch.testing.assert_close(critic(ids, mask), values, rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        critic.export_token_classifier(tmp_path)


def test_rejects_critic_in_scaled_units(tmp_path: Path) -> None:
    torch.save({"mode": "sao", "output_units": "reward/beta"}, tmp_path / "value_head.pt")
    with pytest.raises(ValueError, match="reward units"):
        FrozenSAOValue(tmp_path)
