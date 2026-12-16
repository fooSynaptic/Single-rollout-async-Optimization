"""Read a trained SAO backbone and its reward-unit scalar head as a frozen anchor."""
from pathlib import Path

import torch
from torch import nn


class FrozenSAOValue(nn.Module):
    def __init__(self, directory: str | Path) -> None:
        super().__init__()
        from transformers import AutoModel, AutoModelForTokenClassification

        head_path = Path(directory) / "value_head.pt"
        self.head: nn.Linear | None = None
        if not head_path.exists():
            self.model, info = AutoModelForTokenClassification.from_pretrained(
                directory, num_labels=1, output_loading_info=True
            )
        else:
            data = torch.load(head_path, map_location="cpu", weights_only=True)
            if data["mode"] != "sao" or data["output_units"] != "reward":
                raise ValueError("Expected a SAO critic in reward units")
            self.model, info = AutoModel.from_pretrained(directory, output_loading_info=True)
            self.head = nn.Linear(self.model.config.hidden_size, 1, bias="bias" in data["head"])
            self.head.load_state_dict(data["head"])
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete SAO critic checkpoint: {info}")
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        if self.head is None:
            return output.logits.squeeze(-1).float()
        hidden = output.last_hidden_state.to(self.head.weight.dtype)
        return self.head(hidden).squeeze(-1).float()
