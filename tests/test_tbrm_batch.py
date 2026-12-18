from copy import deepcopy
from pathlib import Path

import pytest
import torch

from sao.frozen_critic import FrozenSAOValue
from sao.tbrm import (
    PromptMeanValue,
    prepare_ri_tbrm_batch,
    ri_tbrm_packed_loss,
    suffix_tbrm_loss,
    tbrm_log_partition,
)


def test_prompt_table_still_uses_trajectory_objective():
    ids = torch.tensor([[1, 2, 3, 4, 0]])
    table = PromptMeanValue(keys=[[1, 2]], counts=[2], values=[150.])
    data = prepare_ri_tbrm_batch(
        dict(
            input_ids=ids,
            loss_mask=torch.tensor([[0, 0, 1, 1, 0]]),
            attention_mask=ids.ne(0),
            logprobs=torch.tensor([[0., 0., -2., -3., 0.]]),
            ref_logp=torch.zeros_like(ids),
            tbrm_u_ref=torch.ones_like(ids),
            rewards=torch.tensor([1.]),
        ),
        table,
    )
    assert "tbrm_v_reward" not in data
    assert data["logprobs"].tolist() == [[0., -2., -3., 0., 0.]]
    assert data["tbrm_v"].tolist() == [[0., 150., 0., 0., 0.]]
    packed = {key: x.flatten() for key, x in data.items()}
    packed["cu_seqlens"] = torch.tensor([0, 5])
    loss, _ = ri_tbrm_packed_loss(torch.zeros(5), torch.ones(5), packed, beta=0.002)
    assert loss.item() == pytest.approx(0.49)


def test_sao_training_step_with_unequal_responses(tmp_path: Path):
    hf = pytest.importorskip("transformers", minversion="4.51")
    torch.manual_seed(5)
    config = hf.Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_labels=1,
    )
    actor = hf.AutoModelForCausalLM.from_config(config).eval()
    ref = deepcopy(actor).requires_grad_(False)
    hf.AutoModelForTokenClassification.from_config(config).save_pretrained(tmp_path)
    critic = FrozenSAOValue(tmp_path)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 0, 0, 0]])
    attention = ids.ne(0)
    response = torch.tensor([[0, 0, 1, 1, 0, 1], [0, 0, 1, 0, 0, 0]])
    mask = torch.tensor([[0, 1, 1, 0, 1, 0], [0, 1, 0, 0, 0, 0]], dtype=torch.bool)

    def policy(model):
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
        u = tbrm_log_partition(logits)
        return logits.gather(-1, ids.roll(-1, 1).unsqueeze(-1)).squeeze(-1) - u, u

    ref_logp, ref_u = policy(ref)
    values = critic(ids, attention)
    data = prepare_ri_tbrm_batch(
        dict(
            input_ids=ids, attention_mask=attention, loss_mask=response,
            ref_logp=ref_logp, tbrm_u_ref=ref_u, logprobs=ref_logp.roll(1, 1),
            rewards=torch.tensor([1., -0.5]),
        ),
        critic,
    )
    assert torch.equal(data["loss_mask"].bool(), mask)
    torch.testing.assert_close(data["tbrm_v_reward"][mask], values[mask])
    torch.testing.assert_close(data["tbrm_u_ref"][mask], ref_u[mask])
    torch.testing.assert_close(data["logprobs"][mask], ref_logp[mask])
    assert data["tbrm_reward"].tolist() == [[0., 0., 0., 0., 1., 0.], [0., -0.5, 0., 0., 0., 0.]]
    packed = {k: x[attention] for k, x in data.items() if x.shape == ids.shape}
    packed["cu_seqlens"] = torch.tensor([0, 6, 9])
    optimizer = torch.optim.SGD(actor.parameters(), lr=0.01)
    losses = []
    for _ in range(2):
        logp, u = policy(actor)
        loss, _ = suffix_tbrm_loss(logp[attention], u[attention], packed, beta=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[1] < losses[0]
    torch.testing.assert_close(critic(ids, attention), values, rtol=0, atol=0)
    torch.testing.assert_close(policy(ref)[0], ref_logp, rtol=0, atol=0)
    assert all(p.grad is None for m in (ref, critic) for p in m.parameters())
