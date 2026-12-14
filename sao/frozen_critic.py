"""Read a trained SAO backbone and its reward-unit scalar head as a frozen anchor."""
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class FrozenSAOValue(nn.Module):
    def __init__(self, directory, beta):
        super().__init__()
        from transformers import AutoModel, AutoModelForTokenClassification

        if beta <= 0:
            raise ValueError("beta must be positive")
        self.token_critic = None
        if not (Path(directory) / "value_head.pt").exists():
            self.token_critic, info = AutoModelForTokenClassification.from_pretrained(
                directory, num_labels=1, output_loading_info=True
            )
            if info["missing_keys"] or info.get("mismatched_keys"):
                raise ValueError(f"Incomplete SAO critic checkpoint: {info}")
        else:
            data = torch.load(Path(directory) / "value_head.pt", map_location="cpu", weights_only=True)
            if data["mode"] != "sao" or data["output_units"] != "reward":
                raise ValueError("Expected a SAO critic in reward units")
            self.backbone = AutoModel.from_pretrained(directory, torch_dtype=torch.float32)
            # AReaL's AutoModelForTokenClassification value head has a bias
            # parameter.  Earlier manual checkpoints used a bias-free head, so
            # accept both formats without silently dropping the trained bias.
            self.head = nn.Linear(
                self.backbone.config.hidden_size,
                1,
                bias="bias" in data["head"],
            )
            self.head.load_state_dict(data["head"])
        self.beta = beta
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, input_ids, prompt_mask):
        prompts = [row[mask.bool()] for row, mask in zip(input_ids, prompt_mask)]
        lengths = torch.tensor([p.numel() for p in prompts], device=input_ids.device)
        if (lengths == 0).any():
            raise ValueError("Cannot evaluate an empty prompt")
        ids = pad_sequence(prompts, batch_first=True)
        mask = torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
        if self.token_critic is not None:
            logits = self.token_critic(input_ids=ids, attention_mask=mask).logits
            return logits[torch.arange(len(prompts), device=ids.device), lengths - 1, 0].float() / self.beta
        hidden = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(prompts), device=ids.device), lengths - 1]
        return self.head(last).squeeze(-1).float() / self.beta
