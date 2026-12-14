#!/usr/bin/env python3
"""Controlled RI-TBRM fixture smoke; never claims to be real-model training.

The fixture uses a tiny randomly initialized causal scorer, synthetic prompts,
and synthetic rewards.  It verifies the exact loss, gradient routing, reference
anchor, frozen offline value checkpoint, and a real optimizer-driven actor/value
update.  Real assets and commands are documented in docs/ri-tbrm.md.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn

from sao.tbrm import (
    PromptValueConfig,
    PromptValueModel,
    load_prompt_value_model,
    ri_tbrm_components,
    tbrm_log_partition,
    write_json,
)


class TinyPolicy(nn.Module):
    def __init__(self, vocab_size: int = 97, hidden_size: int = 24):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.output(self.embedding(input_ids))


def _sequence_logprobs(logits: torch.Tensor, input_ids: torch.Tensor, temperature: float):
    labels = torch.roll(input_ids, shifts=-1, dims=-1)
    logprobs = torch.log_softmax(logits.float() / temperature, dim=-1)
    selected = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return selected, tbrm_log_partition(logits, temperature)


def prepare_fixture(output_dir: Path, seed: int) -> Path:
    generator = torch.Generator().manual_seed(seed)
    beta = 0.002
    rows = []
    for index in range(96):
        split = "valid" if index >= 80 else "train"
        length = 5 + index % 5
        prompt = torch.randint(1, 10, (length,), generator=generator).tolist()
        # Synthetic fixture target: deliberately simple and prompt-conditioned.
        target = 2.0 + 0.3 * prompt[0] + 0.05 * sum(prompt) / length
        noise = 0.01 * ((index % 7) - 3)
        rows.append(
            {
                "fixture": True,
                "prompt_id": f"fixture-{index}",
                "split": split,
                "rollout_id": f"fixture-rollout-{index}",
                "prompt_token_ids": prompt,
                "reward": beta * (target + noise),
                "beta": beta,
                "reference_model": "controlled-fixture/no-model",
                "reference_revision": "fixture",
                "sampling_temperature": 0.7,
            }
        )
    path = output_dir / "fixture_rollouts.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _fit_fixture_value(rollouts: Path, checkpoint: Path) -> dict:
    train_rows = [json.loads(line) for line in rollouts.read_text().splitlines() if json.loads(line).get("split", "train") == "train"]
    model = PromptValueModel(PromptValueConfig(dim=128, hash_seed=17))
    targets = [row["reward"] / row["beta"] for row in train_rows]
    metrics = model.fit([row["prompt_token_ids"] for row in train_rows], targets, ridge=1e-3)
    model.save_checkpoint(
        checkpoint,
        {
            "fixture": True,
            "source_rollouts": str(rollouts.resolve()),
            "target": "reward / beta",
            "frozen": True,
            "trainer_optimizer_includes_value": False,
        },
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ri_tbrm_smoke"))
    parser.add_argument("--value-checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=734)
    parser.add_argument("--prepare-fixture-only", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    output_dir = args.output_dir.resolve()
    rollouts = prepare_fixture(output_dir, args.seed)
    if args.prepare_fixture_only:
        print(json.dumps({"fixture_rollouts": str(rollouts), "fixture": True}, indent=2))
        return

    checkpoint = args.value_checkpoint or output_dir / "value.pt"
    if not checkpoint.exists():
        fit_metrics = _fit_fixture_value(rollouts, checkpoint)
    else:
        fit_metrics = {"loaded_existing": True}
    value_model, value_metadata = load_prompt_value_model(checkpoint)
    value_model.assert_frozen()

    batch, prompt_len, response_len, vocab = 8, 5, 6, 97
    generator = torch.Generator().manual_seed(args.seed + 1)
    input_ids = torch.randint(1, vocab, (batch, prompt_len + response_len), generator=generator)
    response_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    response_mask[:, prompt_len:] = True
    shifted_mask = torch.roll(response_mask.float(), shifts=-1, dims=-1).bool()
    prompt_mask = ~response_mask
    beta = 0.002
    temperature = 0.7

    actor = TinyPolicy(vocab)
    reference = copy.deepcopy(actor).requires_grad_(False)
    reference.eval()
    baseline = value_model(input_ids, prompt_mask).detach()
    rewards = beta * (
        baseline
        + torch.tensor([-0.8, -0.4, -0.1, 0.2, 0.5, 0.9, 1.3, 1.8])
    )

    with torch.no_grad():
        ref_logprobs, ref_partition = _sequence_logprobs(reference(input_ids), input_ids, temperature)
    actor.load_state_dict(reference.state_dict())

    # Anchor invariant: theta=ref implies U_theta-U_ref=0 and D=0, hence V=v(x).
    anchor_logprobs, anchor_partition = _sequence_logprobs(actor(input_ids), input_ids, temperature)
    anchor_loss, anchor = ri_tbrm_components(
        anchor_logprobs,
        anchor_partition,
        ref_logprobs,
        ref_partition,
        rewards,
        beta,
        baseline,
        shifted_mask,
    )
    torch.testing.assert_close(anchor["value"], baseline)
    torch.testing.assert_close(anchor["u_theta"] - anchor["u_ref"], torch.zeros_like(baseline))
    torch.testing.assert_close(anchor["sequence_log_ratio"], torch.zeros_like(baseline))
    zero_loss, zero = ri_tbrm_components(
        anchor_logprobs,
        anchor_partition,
        ref_logprobs,
        ref_partition,
        beta * baseline,
        beta,
        baseline,
        shifted_mask,
    )
    torch.testing.assert_close(zero["residual"], torch.zeros_like(baseline))
    torch.testing.assert_close(zero_loss, torch.zeros_like(zero_loss))

    # Gradient routing through both current-actor terms.
    grad_logprobs, grad_partition = torch.autograd.grad(
        anchor_loss, (anchor_logprobs, anchor_partition), retain_graph=True
    )
    grad_logprobs_norm = float(grad_logprobs.norm())
    grad_partition_norm = float(grad_partition.norm())
    assert grad_logprobs_norm > 0 and grad_partition_norm > 0
    assert torch.count_nonzero(grad_logprobs[~shifted_mask]) == 0

    # The loss is now in reward units (~beta^2 smaller than the old scaled
    # loss); use a proportionally smaller Adam lr for this tiny fixture.
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.003)
    initial_actor = copy.deepcopy(actor.state_dict())
    initial_reference = copy.deepcopy(reference.state_dict())
    initial_baseline = baseline.clone()
    losses = []
    values = []
    for _ in range(args.steps):
        optimizer.zero_grad()
        logprobs, partition = _sequence_logprobs(actor(input_ids), input_ids, temperature)
        loss, metrics = ri_tbrm_components(
            logprobs,
            partition,
            ref_logprobs,
            ref_partition,
            rewards,
            beta,
            baseline,
            shifted_mask,
        )
        losses.append(float(loss.detach()))
        values.append(metrics["value"].detach().clone())
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logprobs, final_partition = _sequence_logprobs(actor(input_ids), input_ids, temperature)
        _, final_metrics = ri_tbrm_components(
            final_logprobs,
            final_partition,
            ref_logprobs,
            ref_partition,
            rewards,
            beta,
            baseline,
            shifted_mask,
        )
    actor_delta = torch.cat(
        [(actor.state_dict()[key] - initial_actor[key]).reshape(-1) for key in actor.state_dict()]
    ).norm()
    reference_delta = torch.cat(
        [(reference.state_dict()[key] - initial_reference[key]).reshape(-1) for key in reference.state_dict()]
    ).norm()
    value_delta = (final_metrics["value"] - values[0]).norm()
    baseline_delta = (baseline - initial_baseline).norm()
    assert actor_delta > 0
    assert reference_delta == 0
    assert baseline_delta == 0
    assert value_delta > 0
    assert losses[-1] < losses[0]

    result = {
        "fixture": True,
        "warning": "Synthetic prompts/rewards and a tiny random model; not real-model training evidence.",
        "seed": args.seed,
        "steps": args.steps,
        "rollouts": str(rollouts),
        "value_checkpoint": str(checkpoint.resolve()),
        "value_fit": fit_metrics,
        "value_metadata": value_metadata,
        "gradients": {
            "sequence_logprob_norm": grad_logprobs_norm,
            "log_partition_norm": grad_partition_norm,
            "masked_token_gradient_count": int(torch.count_nonzero(grad_logprobs[~shifted_mask])),
            "reference_gradient": False,
            "offline_value_gradient": False,
        },
        "anchor": {
            "value_equals_baseline_max_error": float((anchor["value"] - baseline).abs().max()),
            "u_difference_max_error": float((anchor["u_theta"] - anchor["u_ref"]).abs().max()),
            "sequence_log_ratio_max_error": float(anchor["sequence_log_ratio"].abs().max()),
            "zero_residual_loss": float(zero_loss),
        },
        "optimizer": {
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "best_loss": min(losses),
            "actor_parameter_delta_norm": float(actor_delta),
            "reference_parameter_delta_norm": float(reference_delta),
            "offline_value_delta_norm": float(baseline_delta),
            "value_estimate_delta_norm": float(value_delta),
            "loss_history": losses,
        },
    }
    write_json(output_dir / "metrics.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
