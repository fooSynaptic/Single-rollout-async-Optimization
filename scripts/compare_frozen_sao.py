"""Offline paired actor updates with exactly the same frozen SAO critic."""

import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM

from sao.frozen_critic import FrozenSAOValue
from sao.tbrm import prepare_ri_tbrm_batch, suffix_tbrm_loss


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "artifacts"
    source = root / "ri_tbrm_real/reference_rollouts_rescored.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    train = [r for r in rows if r["split"] == "train" and r["rollout_id"].endswith("-1")]
    valid = [r for r in rows if r["split"] == "valid"]
    model_path = train[0]["reference_model"]
    beta = train[0]["beta"]
    temperature = train[0]["sampling_temperature"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    critic = FrozenSAOValue(root / "value_budget_g1/sao").to(device)

    def policy():
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float32, attn_implementation="sdpa"
        )
        return model.to(device).eval()

    def forward(model, batch):
        ids = batch["input_ids"]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=ids, attention_mask=batch["attention_mask"], use_cache=False).logits
        logits = logits.float() / temperature
        partition = logits.logsumexp(-1)
        selected = logits.gather(-1, ids.roll(-1, dims=1).unsqueeze(-1)).squeeze(-1)
        return selected - partition, partition

    @torch.no_grad()
    def batches(samples, reference):
        result = []
        for i in range(0, len(samples), 4):
            group = samples[i : i + 4]
            tokens = [
                torch.tensor(r["prompt_token_ids"] + r["response_token_ids"], device=device)
                for r in group
            ]
            ids = pad_sequence(tokens, batch_first=True)
            positions = torch.arange(ids.size(1), device=device)
            lengths = torch.tensor([t.numel() for t in tokens], device=device)
            prompts = torch.tensor([len(r["prompt_token_ids"]) for r in group], device=device)
            batch = {
                "input_ids": ids,
                "attention_mask": positions < lengths[:, None],
                "loss_mask": positions >= prompts[:, None],
                "rewards": torch.tensor([r["reward"] for r in group], device=device),
            }
            batch["ref_logp"], batch["tbrm_u_ref"] = forward(reference, batch)
            result.append(prepare_ri_tbrm_batch(batch, critic))
        return result

    ref = policy()
    training = batches(train, ref)
    evaluation = batches(valid, ref)
    del ref
    dest = root / "frozen_sao_comparison"
    dest.mkdir(exist_ok=True)
    results = {}
    for mode in ("fixed", "correction"):
        actor = policy()
        optimizer = torch.optim.Adam(actor.parameters(), lr=1e-6)

        def score(batch):
            return suffix_tbrm_loss(
                *forward(actor, batch), batch, beta=beta, learn_value_correction=mode == "correction"
            )

        @torch.no_grad()
        def summary():
            losses = []
            changes = []
            for batch in evaluation:
                _, metrics = score(batch)
                losses.append(metrics["trajectory_loss"])
                delta = metrics["value_reward"] - batch["tbrm_v_reward"]
                changes.append(delta[batch["loss_mask"].bool()].abs())
            return {
                "suffix_loss": torch.cat(losses).mean().item(),
                "value_change_abs_mean": torch.cat(changes).mean().item(),
            }

        before = summary()
        for batch in training:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = score(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1)
            optimizer.step()
        after = summary()
        anchor_delta = 0.0
        for batch in evaluation:
            values = critic(batch["input_ids"], batch["attention_mask"])
            error = (values - batch["tbrm_v_reward"])[batch["loss_mask"].bool()]
            anchor_delta = max(anchor_delta, error.abs().max().item())
        assert anchor_delta == 0
        assert (after["value_change_abs_mean"] == 0) == (mode == "fixed")
        results[mode] = dict(before=before, after=after, anchor_delta=anchor_delta, steps=len(training))
        actor.save_pretrained(dest / mode)
        del optimizer, actor, loss
    results["train_ids"] = [r["rollout_id"] for r in train]
    results["response_tokens"] = sum(len(r["response_token_ids"]) for r in train)
    (dest / "metrics.json").write_text(json.dumps(results, indent=2))
    print(results["fixed"], results["correction"], results["response_tokens"])


if __name__ == "__main__":
    main()
