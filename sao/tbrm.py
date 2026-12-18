"""Reference-improved Trajectory Bellman Residual Minimization (RI-TBRM).

The reference TBRM actor uses the first response-position log partition as its
prompt-value correction.  RI-TBRM keeps a frozen, offline prompt-value baseline
``v(x)`` and writes the prompt value as::

    V(x) = v(x) + U_theta(x) - U_ref(x)

where ``U`` is the TBRM log partition ``logsumexp(logits / temperature)`` at the
first response prediction position.  With the frozen baseline interpreted as a
reference reward, ``reward_ref = beta * v(x)``, the optimized residual is
written in reward units::

    D = log(pi_theta / pi_ref)                    # sequence log-ratio
    residual = reward_ref + beta * (U_theta - U_ref) - reward + beta * D
    loss = mean(residual ** 2)

This is the reward-scale form of ``beta * (V + D - reward / beta)``.  Only
current-policy logits/log-probabilities receive gradients.  The reference
policy, reference log partition, reward, and offline value baseline are treated
as constants.

The frozen baseline can be either a :class:`PromptValueModel` fitted by ridge
regression or a :class:`PromptMeanValue` table containing the per-prompt mean
of ``reward / beta`` from the reference rollouts.  ``load_prompt_value_model``
dispatches on the checkpoint ``kind`` field, so both formats share the same
training path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .frozen_critic import FrozenSAOValue

_FORMAT_VERSION = 1
_MEAN_FORMAT_VERSION = 1
_VALUE_KIND_PROMPT_MODEL = "prompt_value_model"
_VALUE_KIND_PROMPT_MEAN = "prompt_mean_table"
_MASK64 = (1 << 64) - 1


def _mix64(value: int) -> int:
    """SplitMix64 finalizer, stable across processes (unlike ``hash``)."""

    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _hash_index(token: int, seed: int, dim: int, kind: int) -> tuple[int, float]:
    material = (int(token) << 2) | int(kind)
    hashed = _mix64(material ^ int(seed))
    # Reserve disjoint feature spaces for unigrams and bigrams.  Without the
    # offset, a frequent bigram can cancel the only unigram that identifies a
    # prompt property such as its first token.
    half = max(1, dim // 2)
    index = hashed % half
    if kind:
        index += half
    return index % dim, 1.0 if (hashed >> 63) else -1.0


def _hash_bigram(left: int, right: int, seed: int, dim: int) -> tuple[int, float]:
    material = (int(left) << 17) ^ int(right)
    hashed = _mix64(material ^ int(seed) ^ 0xD6E8FEB86659FD93)
    half = max(1, dim // 2)
    return half + (hashed % half), 1.0 if (hashed >> 63) else -1.0


def prompt_features(
    input_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    dim: int = 512,
    hash_seed: int = 17,
    normalize: bool = True,
) -> torch.Tensor:
    """Dense signed-hash unigram/bigram features for prompt tokens.

    Parameters
    ----------
    input_ids:
        ``[B, S]`` token ids.  Only positions selected by ``prompt_mask`` count.
    prompt_mask:
        Boolean ``[B, S]`` mask.  It should exclude generated response tokens.
    dim:
        Feature dimension stored in the value checkpoint.
    hash_seed:
        Stable seed for feature hashing.
    normalize:
        L2-normalize the signed count vector.  This keeps ridge fitting stable
        across prompt lengths.
    """

    if input_ids.ndim != 2 or prompt_mask.shape != input_ids.shape:
        raise ValueError("input_ids and prompt_mask must both have shape [B, S]")
    if dim < 1:
        raise ValueError("dim must be positive")

    device = input_ids.device
    mask = prompt_mask.bool()
    features = torch.zeros((input_ids.shape[0], dim), dtype=torch.float32, device=device)

    rows, cols = mask.nonzero(as_tuple=True)
    if rows.numel() == 0:
        return features
    tokens = input_ids[rows, cols].detach().cpu()
    for row, token in zip(rows.tolist(), tokens.tolist()):
        index, sign = _hash_index(token, hash_seed, dim, kind=0)
        features[row, index] += sign

    bigram_mask = mask[:, :-1] & mask[:, 1:]
    rows, cols = bigram_mask.nonzero(as_tuple=True)
    if rows.numel():
        left = input_ids[rows, cols].detach().cpu()
        right = input_ids[rows, cols + 1].detach().cpu()
        for row, lhs, rhs in zip(rows.tolist(), left.tolist(), right.tolist()):
            index, sign = _hash_bigram(lhs, rhs, hash_seed, dim)
            features[row, index] += 0.5 * sign

    if normalize:
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1.0)
    return features


@dataclass(frozen=True)
class PromptValueConfig:
    dim: int = 512
    hash_seed: int = 17
    normalize: bool = True


class PromptValueModel(nn.Module):
    """Frozen ridge-regression value baseline ``v(x)`` over prompt features."""

    def __init__(self, config: PromptValueConfig | None = None):
        super().__init__()
        self.config = config or PromptValueConfig()
        self.weight = nn.Parameter(torch.zeros(self.config.dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def features(self, input_ids: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        return prompt_features(
            input_ids,
            prompt_mask,
            dim=self.config.dim,
            hash_seed=self.config.hash_seed,
            normalize=self.config.normalize,
        )

    def forward(self, input_ids: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(device=input_ids.device, dtype=torch.float32)
        bias = self.bias.to(device=input_ids.device, dtype=torch.float32)
        return self.features(input_ids, prompt_mask) @ weight + bias

    @torch.no_grad()
    def fit(
        self,
        prompts: Sequence[Sequence[int]],
        targets: Sequence[float] | torch.Tensor,
        *,
        ridge: float = 1.0,
    ) -> dict[str, float]:
        """Fit prompt features to independent reference targets with ridge regression."""

        if len(prompts) == 0:
            raise ValueError("cannot fit PromptValueModel on an empty dataset")
        if ridge <= 0:
            raise ValueError("ridge must be positive")
        max_len = max(1, max(len(prompt) for prompt in prompts))
        input_ids = torch.zeros((len(prompts), max_len), dtype=torch.long)
        prompt_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, prompt in enumerate(prompts):
            if len(prompt) == 0:
                raise ValueError(f"prompt {i} is empty")
            input_ids[i, : len(prompt)] = torch.tensor(prompt, dtype=torch.long)
            prompt_mask[i, : len(prompt)] = True
        target = torch.as_tensor(targets, dtype=torch.float32).reshape(-1)
        if target.numel() != len(prompts):
            raise ValueError("targets and prompts must have the same length")
        if not torch.isfinite(target).all():
            raise ValueError("targets must be finite")

        features = self.features(input_ids, prompt_mask)
        design = torch.cat([features, torch.ones(len(prompts), 1)], dim=1)
        normal = design.T @ design
        regularizer = torch.eye(design.shape[1], dtype=normal.dtype)
        regularizer[-1, -1] = 0.0
        coef = torch.linalg.solve(normal + ridge * regularizer, design.T @ target)
        self.weight.copy_(coef[:-1])
        self.bias.copy_(coef[-1])
        pred = design @ coef
        mse = torch.mean((pred - target) ** 2)
        var = torch.var(target, unbiased=False)
        r2 = 1.0 - mse / var.clamp_min(1e-12)
        return {
            "n": float(len(prompts)),
            "mae": float(torch.mean(torch.abs(pred - target))),
            "rmse": float(torch.sqrt(mse)),
            "r2": float(r2),
        }

    @torch.no_grad()
    def predict_prompts(self, prompts: Sequence[Sequence[int]]) -> torch.Tensor:
        max_len = max(1, max(len(prompt) for prompt in prompts))
        input_ids = torch.zeros((len(prompts), max_len), dtype=torch.long)
        prompt_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, prompt in enumerate(prompts):
            input_ids[i, : len(prompt)] = torch.tensor(prompt, dtype=torch.long)
            prompt_mask[i, : len(prompt)] = True
        return self(input_ids, prompt_mask)

    def freeze(self) -> None:
        self.eval()
        self.requires_grad_(False)

    def assert_frozen(self) -> None:
        if self.training or any(parameter.requires_grad for parameter in self.parameters()):
            raise RuntimeError("PromptValueModel must be in eval mode with no gradients")

    @torch.no_grad()
    def save_checkpoint(self, path: str | os.PathLike[str], metadata: Mapping[str, Any]) -> None:
        """Atomically save a portable value checkpoint plus provenance."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": _FORMAT_VERSION,
            "kind": _VALUE_KIND_PROMPT_MODEL,
            "config": asdict(self.config),
            "state_dict": {
                "weight": self.weight.detach().cpu(),
                "bias": self.bias.detach().cpu(),
            },
            "metadata": dict(metadata),
        }
        fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
        os.close(fd)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], path: str | os.PathLike[str]
    ) -> tuple["PromptValueModel", dict[str, Any]]:
        if payload.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported RI-TBRM value checkpoint: {path}")
        model = cls(PromptValueConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
        model.freeze()
        model.assert_frozen()
        return model, dict(payload.get("metadata", {}))

    @classmethod
    def from_checkpoint(
        cls, path: str | os.PathLike[str], *, map_location: str | torch.device = "cpu"
    ) -> tuple["PromptValueModel", dict[str, Any]]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"unsupported RI-TBRM value checkpoint: {path}")
        return cls._from_payload(payload, path)

    @torch.no_grad()
    def checkpoint_sha256(self, path: str | os.PathLike[str]) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


@dataclass(frozen=True)
class PromptMeanValueConfig:
    """Configuration for the per-prompt mean-reward value table.

    ``fallback`` describes how unseen prompts are handled.  The actual fallback
    scalar is stored in the checkpoint so lookup is independent of the training
    process; ``global_mean`` documents that it came from the weighted mean of
    the fitted prompt values, while ``zero`` is the safe zero baseline.
    """

    fallback: str = "global_mean"


def _prompt_keys(
    input_ids: torch.Tensor, prompt_mask: torch.Tensor
) -> list[tuple[int, ...]]:
    """Extract exact prompt token sequences from a padded batch."""

    if input_ids.ndim != 2 or prompt_mask.shape != input_ids.shape:
        raise ValueError("input_ids and prompt_mask must both have shape [B, S]")
    mask = prompt_mask.bool()
    keys: list[tuple[int, ...]] = []
    for row, row_mask in zip(input_ids, mask):
        tokens = row[row_mask].detach().cpu().tolist()
        keys.append(tuple(int(token) for token in tokens))
    return keys


class PromptMeanValue(nn.Module):
    """Frozen ``v(x) = mean(reward / beta)`` lookup table over prompt tokens.

    This is an alternative to :class:`PromptValueModel`: instead of fitting a
    ridge regressor on hashed prompt features, it stores the empirical
    reference-policy value for every prompt seen during offline data
    collection.  Prompts absent from the table fall back to a single frozen
    scalar, which makes the model safe to use with a shuffled training dataset
    or a prompt whose chat template tokenization changed.
    """

    def __init__(
        self,
        config: PromptMeanValueConfig | None = None,
        *,
        keys: Sequence[Sequence[int]] = (),
        values: Sequence[float] = (),
        counts: Sequence[int] = (),
        fallback: float = 0.0,
    ):
        super().__init__()
        self.config = config or PromptMeanValueConfig()
        if self.config.fallback not in ("global_mean", "zero"):
            raise ValueError("fallback must be 'global_mean' or 'zero'")

        table_keys = [tuple(int(token) for token in key) for key in keys]
        if any(not key for key in table_keys):
            raise ValueError("prompt keys must be non-empty")
        if len(table_keys) != len(values) or len(table_keys) != len(counts):
            raise ValueError("keys, values, and counts must have the same length")
        if len(set(table_keys)) != len(table_keys):
            raise ValueError("prompt keys must be unique")

        self.keys = table_keys
        self._index = {key: index for index, key in enumerate(table_keys)}
        self.register_buffer(
            "values", torch.as_tensor(list(values), dtype=torch.float32)
        )
        self.register_buffer(
            "counts", torch.as_tensor(list(counts), dtype=torch.float32)
        )
        self.register_buffer("fallback", torch.tensor(float(fallback), dtype=torch.float32))

    def _lookup(self, keys: Sequence[Sequence[int]], device: torch.device) -> torch.Tensor:
        normalized = [tuple(int(token) for token in key) for key in keys]
        if self.values.numel() == 0:
            return self.fallback.to(device).expand(len(normalized)).clone()
        indices = [self._index.get(key, -1) for key in normalized]
        index_tensor = torch.tensor(indices, dtype=torch.long, device=device)
        valid = index_tensor >= 0
        values = self.values.to(device)
        selected = values.index_select(0, index_tensor.clamp_min(0))
        return torch.where(valid, selected, self.fallback.to(device))

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        return self._lookup(_prompt_keys(input_ids, prompt_mask), input_ids.device)

    @torch.no_grad()
    def predict_prompts(self, prompts: Sequence[Sequence[int]]) -> torch.Tensor:
        if len(prompts) == 0:
            return torch.empty(0, dtype=torch.float32)
        return self._lookup(prompts, self.fallback.device)

    def freeze(self) -> None:
        self.eval()
        self.requires_grad_(False)

    def assert_frozen(self) -> None:
        if self.training or any(parameter.requires_grad for parameter in self.parameters()):
            raise RuntimeError("PromptMeanValue must be in eval mode with no gradients")

    @torch.no_grad()
    def save_checkpoint(
        self, path: str | os.PathLike[str], metadata: Mapping[str, Any]
    ) -> None:
        """Atomically save the prompt-to-value table and provenance."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": _MEAN_FORMAT_VERSION,
            "kind": _VALUE_KIND_PROMPT_MEAN,
            "config": asdict(self.config),
            "keys": [list(key) for key in self.keys],
            "state_dict": {
                "values": self.values.detach().cpu(),
                "counts": self.counts.detach().cpu(),
                "fallback": self.fallback.detach().cpu(),
            },
            "metadata": dict(metadata),
        }
        fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
        os.close(fd)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], path: str | os.PathLike[str]
    ) -> tuple["PromptMeanValue", dict[str, Any]]:
        if payload.get("kind") != _VALUE_KIND_PROMPT_MEAN:
            raise ValueError(f"not a RI-TBRM prompt-mean checkpoint: {path}")
        if payload.get("format_version") != _MEAN_FORMAT_VERSION:
            raise ValueError(f"unsupported RI-TBRM prompt-mean checkpoint: {path}")
        state = payload["state_dict"]
        model = cls(
            PromptMeanValueConfig(**payload["config"]),
            keys=payload["keys"],
            values=state["values"].tolist(),
            counts=state["counts"].tolist(),
            fallback=float(state["fallback"]),
        )
        model.freeze()
        model.assert_frozen()
        return model, dict(payload.get("metadata", {}))

    @classmethod
    def from_checkpoint(
        cls, path: str | os.PathLike[str], *, map_location: str | torch.device = "cpu"
    ) -> tuple["PromptMeanValue", dict[str, Any]]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"unsupported RI-TBRM prompt-mean checkpoint: {path}")
        return cls._from_payload(payload, path)

    @torch.no_grad()
    def checkpoint_sha256(self, path: str | os.PathLike[str]) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


def load_prompt_value_model(
    path: str | os.PathLike[str], *, map_location: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Load either the ridge prompt model or the prompt-mean lookup table.

    Checkpoints written before the ``kind`` field existed are treated as
    :class:`PromptValueModel`, preserving compatibility with existing
    ``value.pt`` files.
    """

    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"unsupported RI-TBRM value checkpoint: {path}")
    kind = payload.get("kind", _VALUE_KIND_PROMPT_MODEL)
    if kind == _VALUE_KIND_PROMPT_MEAN:
        return PromptMeanValue._from_payload(payload, path)
    if kind == _VALUE_KIND_PROMPT_MODEL:
        return PromptValueModel._from_payload(payload, path)
    raise ValueError(f"unknown RI-TBRM value checkpoint kind {kind!r}: {path}")


def tbrm_log_partition(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """TBRM ``U(x) = logsumexp(logits / temperature)``.

    ``logits`` may have any leading shape and a vocabulary dimension of ``-1``.
    The reference implementation divides logits by temperature before taking
    ``logsumexp``; keeping that convention makes ``U`` and sequence log-ratios
    live in the same log-probability units.
    """

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return torch.logsumexp(logits.float() / float(temperature), dim=-1)


def _first_response_indices_padded(loss_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if loss_mask.ndim != 2:
        raise ValueError("loss_mask must have shape [B, S]")
    mask = loss_mask.bool()
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    first = torch.where(mask, positions, torch.full_like(positions, mask.shape[1])).min(dim=1).values
    valid = first < mask.shape[1]
    return first.clamp_max(mask.shape[1] - 1), valid


@torch.no_grad()
def _first_response_indices_packed(
    loss_mask: torch.Tensor, cu_seqlens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if loss_mask.ndim != 1 or cu_seqlens.ndim != 1:
        raise ValueError("packed loss_mask and cu_seqlens must be one-dimensional")
    cu = cu_seqlens.to(device=loss_mask.device, dtype=torch.long)
    if cu.numel() < 2 or int(cu[0]) != 0 or int(cu[-1]) != loss_mask.numel():
        raise ValueError("cu_seqlens must span the packed loss_mask")
    lengths = cu[1:] - cu[:-1]
    if torch.any(lengths <= 0):
        raise ValueError("packed sequences must be non-empty")
    batch = lengths.numel()
    seq_ids = torch.repeat_interleave(torch.arange(batch, device=loss_mask.device), lengths)
    token_positions = torch.arange(loss_mask.numel(), device=loss_mask.device)
    masked_positions = torch.where(loss_mask.bool(), token_positions, loss_mask.numel())
    first_global = torch.full((batch,), loss_mask.numel(), device=loss_mask.device, dtype=torch.long)
    first_global.scatter_reduce_(0, seq_ids, masked_positions, reduce="amin", include_self=True)
    valid = first_global < loss_mask.numel()
    return first_global.clamp_max(loss_mask.numel() - 1), valid


@torch.no_grad()
def _frozen_values(
    value_model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    value_model.to(input_ids.device)
    return torch.cat([
        value_model(ids, keep)
        for ids, keep in zip(input_ids.split(4), attention_mask.split(4), strict=True)
    ]).float()


@torch.no_grad()
def prepare_ri_tbrm_batch(
    data: dict[str, Any], value_model: nn.Module
) -> dict[str, Any]:
    attention = data["attention_mask"].bool()
    actions = data["loss_mask"].bool() & attention
    mask = torch.nn.functional.pad(actions[:, 1:], (0, 1)) & attention
    first, valid = _first_response_indices_padded(mask)
    if not valid.all():
        raise ValueError("RI-TBRM requires at least one response token per trajectory")
    rewards = data["rewards"].detach().float().reshape(-1)
    if rewards.numel() != mask.size(0):
        raise ValueError("RI-TBRM requires one reward per trajectory")
    for key in ("ref_logp", "tbrm_u_ref", "input_ids"):
        if key not in data or data[key].shape != mask.shape:
            raise ValueError(f"RI-TBRM requires token-aligned {key}")

    use_sao = isinstance(value_model, FrozenSAOValue)
    value_mask = attention if use_sao else attention & ~actions
    values = _frozen_values(value_model, data["input_ids"], value_mask)
    data["loss_mask"] = mask.float()
    if "logprobs" in data:
        data["logprobs_raw"] = data["logprobs"].float()
        data["logprobs"] = data["logprobs_raw"].roll(-1, dims=1).masked_fill(~mask, 0)
    data["ref_logp"] = data["ref_logp"].float().masked_fill(~mask, 0)
    data["tbrm_u_ref"] = data["tbrm_u_ref"].float().masked_fill(~mask, 0)
    zeros = torch.zeros_like(data["loss_mask"])
    if use_sao:
        data["tbrm_v_reward"] = values.masked_fill(~mask, 0)
        reward_position = mask.size(1) - 1 - mask.flip(1).int().argmax(dim=1)
    else:
        data["tbrm_v"] = zeros.scatter(1, first[:, None], values[:, None])
        reward_position = first
    data["tbrm_reward"] = zeros.scatter(1, reward_position[:, None], rewards[:, None])
    data["traj_reward"] = rewards
    for key in ("advantages", "returns", "kl_rewards", "tot_rewards"):
        data[key] = zeros
    return data


def _suffix_sum(steps: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
    if lengths is None:
        return steps.flip(1).cumsum(1).flip(1)
    return torch.cat([
        trajectory.flip(0).cumsum(0).flip(0)
        for trajectory in steps.split(lengths.tolist())
    ])


@torch.no_grad()
def prepare_sao_token_batch(
    data: Mapping[str, torch.Tensor],
    value_model: nn.Module,
    loss_mask: torch.Tensor,
    reward_score: torch.Tensor,
    *,
    beta: float,
) -> dict[str, torch.Tensor]:
    mask = loss_mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("SAO token requires at least one action per trajectory")
    ratio = (data["prox_logp"].float() - data["ref_logp"].float()).masked_fill(~mask, 0)
    correction = data["tbrm_u_prox"].float() - data["tbrm_u_ref"].float()
    targets = reward_score.float().reshape(-1, 1) - beta * (correction + _suffix_sum(ratio))
    targets = targets.masked_fill(~mask, 0)
    attention = data["attention_mask"].bool()
    if isinstance(value_model, (PromptMeanValue, PromptValueModel)):
        # Prompt-level reward_ref baseline: v(x) is stored in reward/beta
        # units; convert to reward units and broadcast over each response.
        original_response = data["loss_mask"].bool() & attention
        prompt_mask = attention & ~original_response
        raw_values = value_model(data["input_ids"], prompt_mask).float()
        if raw_values.ndim != 1:
            raise ValueError("prompt-level value model must return one value per prompt")
        values = (float(beta) * raw_values)[:, None].expand_as(mask.float())
    else:
        values = _frozen_values(value_model, data["input_ids"], attention)
    values = values.masked_fill(~mask, 0)
    advantages = targets - values
    return {
        "advantages": advantages,
        "tbrm_v_reward": values,
        "sao_u_grad": -beta * advantages,
        "kl_rewards": -beta * ratio,
        "tot_rewards": targets,
    }


@torch.no_grad()
def _sao_token_anchor_values(
    data: Mapping[str, torch.Tensor],
    value_model: nn.Module,
    mask: torch.Tensor,
    *,
    beta: float,
) -> torch.Tensor:
    """Return frozen reward-unit anchor values broadcast/masked over actions."""
    attention = data["attention_mask"].bool()
    if isinstance(value_model, (PromptMeanValue, PromptValueModel)):
        original_response = data["loss_mask"].bool() & attention
        prompt_mask = attention & ~original_response
        raw_values = value_model(data["input_ids"], prompt_mask).float()
        if raw_values.ndim != 1:
            raise ValueError("prompt-level value model must return one value per prompt")
        values = (float(beta) * raw_values)[:, None].expand_as(mask.float())
    else:
        values = _frozen_values(value_model, data["input_ids"], attention)
    return values.masked_fill(~mask, 0)


@torch.no_grad()
def prepare_sao_token_clipped_value_batch(
    data: Mapping[str, torch.Tensor],
    value_model: nn.Module,
    loss_mask: torch.Tensor,
    reward_score: torch.Tensor,
    *,
    beta: float,
) -> dict[str, torch.Tensor]:
    """Prepare strict pure-U expert value targets and old-value anchors.

    The value is parameterized without a canceling local log-ratio term::

        V_theta(s_t) = reward_ref(x) + beta * (U_theta(s_t) - U_ref(s_t))

    ``sao_v_old`` is computed from the proximal forward pass available at the
    start of the batch and stays fixed as the clipping anchor for all value
    updates in that batch. Policy advantages use ``target - sao_v_old``.
    """
    mask = loss_mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("SAO token requires at least one action per trajectory")
    if not math.isfinite(float(beta)) or float(beta) <= 0:
        raise ValueError("SAO token requires a positive finite beta")
    anchor = _sao_token_anchor_values(data, value_model, mask, beta=float(beta))
    correction = data["tbrm_u_prox"].float() - data["tbrm_u_ref"].float()
    v_old = (anchor + float(beta) * correction).masked_fill(~mask, 0)
    target = (
        reward_score.float()
        .reshape(-1, 1)
        .expand_as(mask.float())
        .masked_fill(~mask, 0)
    )
    advantages = target - v_old
    ratio = (data["prox_logp"].float() - data["ref_logp"].float()).masked_fill(
        ~mask, 0
    )
    return {
        "advantages": advantages,
        "tbrm_v_reward": anchor,
        "sao_v_old": v_old,
        "sao_v_target": target,
        "kl_rewards": -float(beta) * ratio,
        "tot_rewards": target,
    }


def sao_clipped_value_loss(
    log_partition: torch.Tensor,
    input_data: Mapping[str, torch.Tensor],
    *,
    beta: float,
    eps_clip: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """SAO critic-style clipped value MSE for pure-U SAO token values.

    New value: ``reward_ref + beta * (U_theta - U_ref)``.
    Old value: fixed ``sao_v_old`` from the proximal forward at batch start.
    The clipped value is clipped around the old anchor, and the loss is the
    max of unclipped and clipped squared errors (same as PPO critic clipping).
    """
    mask = input_data["loss_mask"].bool()
    if log_partition is None:
        raise RuntimeError("SAO token clipped value loss requires log_partition")
    if not math.isfinite(float(eps_clip)) or float(eps_clip) <= 0:
        raise ValueError("eps_clip must be positive and finite")
    if "sao_v_old" not in input_data or "sao_v_target" not in input_data:
        raise ValueError("SAO token clipped value loss requires sao_v_old/sao_v_target")
    anchor = input_data["tbrm_v_reward"].detach().float()
    u_ref = input_data["tbrm_u_ref"].detach().float()
    v_old = input_data["sao_v_old"].detach().float().masked_fill(~mask, 0)
    target = input_data["sao_v_target"].detach().float().masked_fill(~mask, 0)
    if log_partition.shape != mask.shape:
        raise ValueError("log_partition and loss_mask must be aligned")
    v_new = anchor + float(beta) * (log_partition.float() - u_ref)
    v_new = v_new.masked_fill(~mask, 0)
    delta = (v_new - v_old).clamp(-float(eps_clip), float(eps_clip))
    v_clipped = v_old + delta
    loss_unclipped = (v_new - target).square()
    loss_clipped = (v_clipped - target).square()
    loss_tokens = torch.maximum(loss_unclipped, loss_clipped).masked_fill(~mask, 0)
    denom = mask.sum().clamp_min(1)
    loss = loss_tokens.sum() / denom
    with torch.no_grad():
        clip_mask = (loss_clipped > loss_unclipped) & mask
        stats = {
            "valid": mask,
            "loss": loss_tokens.detach(),
            "clip_mask": clip_mask,
            "v_new": v_new.detach(),
            "v_old": v_old.detach(),
            "v_clipped": v_clipped.detach(),
            "target": target.detach(),
            "abs_delta": (v_new - v_old).abs().detach(),
            "raw_loss": float((loss_unclipped[mask].sum() / denom).detach()),
            "clipped_loss": float((loss_clipped[mask].sum() / denom).detach()),
        }
    return loss, stats


def sao_policy_ratio_clip_loss(
    logprobs: torch.Tensor,
    prox_logp: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    eps: float = 0.2,
    max_log_violation: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token clipped trust-region penalty for pi_theta / pi_old.

    Used only during value-only updates whose gradients pass through the shared
    actor parameters. ``prox_logp`` is the batch-start (old) policy logprob and
    is treated as a constant.

    The band is ``ratio in [1-eps, 1+eps]``. Violations are measured in log-ratio
    space. Each token's squared violation is clipped by a C1 Huber cap
    ``max_log_violation``: for violation ``v <= cap`` the penalty is ``v^2``;
    for ``v > cap`` it is ``cap * (2v - cap)`` so the per-token gradient
    magnitude saturates at ``2 * cap`` and outlier tokens cannot dominate the
    batch update.
    """
    if not math.isfinite(float(eps)) or not (0.0 < float(eps) < 1.0):
        raise ValueError("ratio clip eps must be in (0, 1)")
    if not math.isfinite(float(max_log_violation)) or float(max_log_violation) <= 0:
        raise ValueError("max_log_violation must be positive and finite")
    mask = loss_mask.bool()
    if logprobs.shape != mask.shape or prox_logp.shape != mask.shape:
        raise ValueError("logprobs, prox_logp and loss_mask must be aligned")
    log_ratio = (logprobs.float() - prox_logp.detach().float()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    lower = 1.0 - float(eps)
    upper = 1.0 + float(eps)
    lower_log = math.log(lower)
    upper_log = math.log(upper)
    over = (log_ratio - upper_log).clamp_min(0.0)
    under = (lower_log - log_ratio).clamp_min(0.0)
    cap = float(max_log_violation)

    def _per_token_huber(v: torch.Tensor) -> torch.Tensor:
        return torch.where(v <= cap, v.square(), cap * (2.0 * v - cap))

    denom = mask.sum().clamp_min(1)
    penalty_tokens = (_per_token_huber(over) + _per_token_huber(under)).masked_fill(
        ~mask, 0
    )
    penalty = penalty_tokens.sum() / denom
    with torch.no_grad():
        outside = ((ratio > upper) | (ratio < lower)) & mask
        cap_mask = ((over > cap) | (under > cap)) & mask
        stats = {
            "ratio": ratio.detach(),
            "clip_mask": outside,
            "cap_mask": cap_mask,
            "penalty": penalty.detach(),
            "penalty_tokens": penalty_tokens.detach(),
        }
    return penalty, stats


def sao_partition_loss(
    log_partition: torch.Tensor,
    input_data: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    mask = input_data["loss_mask"].bool()
    coefficient = input_data["sao_u_grad"].detach()
    correction = log_partition.float() - input_data["tbrm_u_ref"].detach().float()
    return (coefficient * correction).masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def suffix_tbrm_loss(
    logprobs: torch.Tensor,
    log_partition: torch.Tensor,
    input_data: Mapping[str, torch.Tensor],
    *,
    beta: float,
    learn_value_correction: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mask = input_data["loss_mask"].bool()
    if beta <= 0:
        raise ValueError("beta must be positive")
    if logprobs.shape != mask.shape or log_partition.shape != mask.shape:
        raise ValueError("Actor outputs and loss_mask must have the same shape")
    for key in ("ref_logp", "tbrm_u_ref", "tbrm_v_reward", "tbrm_reward"):
        if input_data[key].shape != mask.shape:
            raise ValueError(f"{key} must be aligned with loss_mask")
    if mask.ndim == 2:
        batch, width = mask.shape
        cu = torch.arange(batch + 1, device=mask.device) * width
    elif mask.ndim == 1 and "cu_seqlens" in input_data:
        cu = input_data["cu_seqlens"].to(device=mask.device, dtype=torch.long)
    else:
        raise ValueError("Expected [batch, tokens] or packed tokens with cu_seqlens")
    first, valid = _first_response_indices_packed(mask.flatten(), cu)
    lengths = cu.diff()
    counts = torch.segment_reduce(mask.float().flatten(), "sum", lengths=lengths).clamp_min(1)
    ratio = logprobs.float() - input_data["ref_logp"].detach().float()
    rewards = input_data["tbrm_reward"].detach().float()
    steps = torch.stack((ratio, rewards), dim=-1).masked_fill(~mask.unsqueeze(-1), 0)
    suffixes = _suffix_sum(steps, lengths if mask.ndim == 1 else None)
    suffix_log_ratio, returns = suffixes.unbind(-1)
    anchor = input_data["tbrm_v_reward"].detach().float()
    correction: torch.Tensor | float = 0.0
    if learn_value_correction:
        correction = log_partition.float() - input_data["tbrm_u_ref"].detach().float()
    residual = anchor + beta * (correction + suffix_log_ratio) - returns
    residual = residual.masked_fill(~mask, 0)
    squared = torch.segment_reduce(residual.square().flatten(), "sum", lengths=lengths)
    trajectory_loss = 0.5 * squared / counts
    loss = trajectory_loss.sum() / valid.sum().clamp_min(1)
    with torch.no_grad():
        flat = residual.flatten()
        grad_scale = beta / counts
        metrics = {
            "valid": valid,
            "trajectory_loss": trajectory_loss.detach(),
            "value_reward": (anchor + beta * correction).masked_fill(~mask, 0),
            "residual_reward": residual,
            "suffix_log_ratio": suffix_log_ratio.masked_fill(~mask, 0),
            "logp_grad_first_abs": flat[first].abs() * grad_scale * valid,
            "logp_grad_last_abs": torch.segment_reduce(flat, "sum", lengths=lengths).abs()
            * grad_scale,
        }
    return loss, metrics


def ri_tbrm_components(
    logprobs: torch.Tensor,
    log_partition: torch.Tensor,
    ref_logprobs: torch.Tensor,
    ref_log_partition: torch.Tensor,
    rewards: torch.Tensor,
    beta: float,
    value_baseline: torch.Tensor,
    loss_mask: torch.Tensor,
    learn_value_correction: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute padded per-sequence RI-TBRM values, residuals, and loss.

    All tensors use ``[B, S]`` except scalar-per-sequence ``rewards`` and
    ``value_baseline``.  ``loss_mask`` is the trainer-aligned response mask (the
    mask already shifted onto next-token prediction positions).
    """

    if logprobs.shape != loss_mask.shape or log_partition.shape != loss_mask.shape:
        raise ValueError("logprobs, log_partition, and loss_mask must have the same shape")
    if ref_logprobs.shape != logprobs.shape or ref_log_partition.shape != logprobs.shape:
        raise ValueError("reference tensors must match current-policy tensors")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if rewards.ndim != 1 or value_baseline.ndim != 1:
        raise ValueError("rewards and value_baseline must be one-dimensional")
    if rewards.numel() != logprobs.shape[0] or value_baseline.numel() != rewards.numel():
        raise ValueError("rewards and value_baseline must match batch size")

    mask = loss_mask.bool()
    first, valid = _first_response_indices_padded(mask)
    batch_index = torch.arange(logprobs.shape[0], device=logprobs.device)
    u_theta = log_partition[batch_index, first].float()
    # Explicit detach is intentional: reference and offline value are anchors,
    # never optimization targets.
    u_ref = ref_log_partition[batch_index, first].float().detach()
    v = value_baseline.float().detach()
    ref_logp = ref_logprobs.detach()
    sequence_log_ratio = ((logprobs.float() - ref_logp.float()) * mask).sum(dim=-1)
    value = v + (u_theta - u_ref) if learn_value_correction else v
    reward = rewards.float().detach()

    # Loss written in reward units, as requested:
    #   reward_ref + beta * u_theta - beta * u_ref - reward
    #       + beta * log(pi_theta / pi_ref)
    # ``reward_ref = beta * v`` is the frozen reference-policy mean reward.
    reward_ref = float(beta) * v
    u_correction = (u_theta - u_ref) if learn_value_correction else torch.zeros_like(u_theta)
    residual_reward = (
        reward_ref + float(beta) * u_correction - reward
        + float(beta) * sequence_log_ratio
    )

    # Legacy beta-scaled residual retained for logging/backward compatibility.
    residual = value + sequence_log_ratio - reward / float(beta)
    denom = valid.sum().clamp_min(1)
    loss = (residual_reward.square() * valid).sum() / denom
    if not valid.any():
        loss = loss + (logprobs.sum() + log_partition.sum()) * 0.0
    metrics = {
        "valid": valid,
        "value": value,
        "residual": residual,
        "residual_reward": residual_reward,
        "reward_ref": reward_ref,
        "u_theta": u_theta,
        "u_ref": u_ref,
        "sequence_log_ratio": sequence_log_ratio,
        "value_baseline": v,
    }
    return loss, metrics


def _sequence_value(value: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """Select one scalar per packed sequence.

    Trainer splitting preserves token-aligned tensors but not 1-D per-sequence
    tensors.  The actor therefore stores anchors both as token-aligned tensors
    and, for backward compatibility/tests, this helper accepts either a
    ``[n_sequences]`` vector or a packed ``[n_tokens]`` tensor.
    """

    flat = value.float().detach().reshape(-1)
    if flat.numel() == first.numel():
        return flat
    return flat[first]


def ri_tbrm_packed_loss(
    logprobs: torch.Tensor,
    log_partition: torch.Tensor,
    input_data: Mapping[str, Any],
    *,
    beta: float,
    learn_value_correction: bool = True,
    dis_lower: float | None = None,
    dis_upper: float | None = None,
    dis_action: str = "mask",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Packed-token variant used by AReaL's FSDP/Megatron train engines.

    ``dis_lower``/``dis_upper`` optionally enable SAO-style DIS filtering on
    the token ratio ``pi_theta / pi_rollout`` (current training logprob over
    the rollout/behavior logprob).  Tokens outside the ratio range are removed
    from the trajectory log-ratio, and each sequence is weighted by the fraction
    of its response tokens that stayed inside the range.  This keeps the
    sequence-level RI-TBRM regression well-defined while applying the same
    trust region as SAO.
    """

    mask = input_data["loss_mask"].bool()
    cu_seqlens = input_data["cu_seqlens"]
    ref_logprobs = input_data["ref_logp"]
    rewards = input_data.get("tbrm_reward", input_data["rewards"])
    value_baseline = input_data["tbrm_v"]
    ref_log_partition = input_data["tbrm_u_ref"]
    first, valid = _first_response_indices_packed(mask, cu_seqlens)

    cu = cu_seqlens.to(device=logprobs.device, dtype=torch.long)
    lengths = cu[1:] - cu[:-1]
    seq_ids = torch.repeat_interleave(torch.arange(lengths.numel(), device=logprobs.device), lengths)

    dis_enabled = dis_lower is not None or dis_upper is not None
    if dis_enabled:
        if dis_lower is None or dis_upper is None:
            raise ValueError("dis_lower and dis_upper must both be set")
        if dis_lower <= 0 or dis_upper <= dis_lower:
            raise ValueError("DIS bounds must satisfy 0 < lower < upper")
        if dis_action not in ("mask", "clamp"):
            raise ValueError("RI-TBRM DIS action must be 'mask' or 'clamp'")
        rollout_logprobs = input_data.get("logprobs")
        if rollout_logprobs is None:
            raise ValueError("DIS requires input_data['logprobs'] (rollout behavior logp)")
        seq_count = torch.zeros(
            lengths.numel(), dtype=torch.float32, device=logprobs.device
        )
        seq_log_ratio = torch.zeros_like(seq_count)
        seq_count.index_add_(0, seq_ids, mask.float())
        with torch.no_grad():
            token_dis_log_ratio = (
                logprobs.detach().float() - rollout_logprobs.detach().float()
            ) * mask.float()
            seq_log_ratio.index_add_(0, seq_ids, token_dis_log_ratio)
            seq_ratio = torch.exp(seq_log_ratio / seq_count.clamp_min(1.0))
            seq_ratio = torch.where(valid, seq_ratio, torch.ones_like(seq_ratio))
            inside = (seq_ratio >= float(dis_lower)) & (seq_ratio <= float(dis_upper))
            if dis_action == "mask":
                seq_weight = (inside & valid).float()
            else:
                seq_weight = torch.where(
                    valid,
                    torch.clamp(seq_ratio, float(dis_lower), float(dis_upper)),
                    torch.zeros_like(seq_ratio),
                )
        # Keep the RI-TBRM trajectory log-ratio D intact; DIS only gates/weights
        # the whole sequence.  Masking individual tokens would bias D.
        token_log_ratio = (
            logprobs.float() - ref_logprobs.detach().float()
        ) * mask.float()
        dis_mask_ratio = 1.0 - (inside & valid).float().sum() / valid.float().sum().clamp_min(1.0)
        dis_ratio_mean = seq_ratio[valid].mean() if valid.any() else torch.ones((), device=logprobs.device)
        dis_keep_fraction = (inside & valid).float().sum() / valid.float().sum().clamp_min(1.0)
    else:
        seq_weight = torch.ones(
            lengths.numel(), dtype=torch.float32, device=logprobs.device
        )
        token_log_ratio = (
            logprobs.float() - ref_logprobs.detach().float()
        ) * mask.float()
        dis_mask_ratio = torch.zeros((), device=logprobs.device)
        dis_ratio_mean = torch.ones((), device=logprobs.device)
        dis_keep_fraction = torch.ones((), device=logprobs.device)

    sequence_log_ratio = torch.zeros(
        lengths.numel(), dtype=torch.float32, device=logprobs.device
    )
    sequence_log_ratio.index_add_(0, seq_ids, token_log_ratio)

    # Diagnostic: compare the unshifted and shifted rollout logprobs against
    # the current training logprobs.  At step 1 (actor == ref == base), the
    # correct alignment should give a sequence ratio near 1.
    logprobs_raw = input_data.get("logprobs_raw")
    if logprobs_raw is not None:
        raw = logprobs_raw.float().reshape(-1)
        seq_count_diag = torch.zeros(
            lengths.numel(), dtype=torch.float32, device=logprobs.device
        )
        seq_count_diag.index_add_(0, seq_ids, mask.float())
        raw_diff = (logprobs.detach().float() - raw) * mask.float()
        rolled_ref = input_data.get("logprobs")
        rolled_diff = (
            (logprobs.detach().float() - rolled_ref.detach().float()) * mask.float()
            if rolled_ref is not None
            else raw_diff
        )
        seq_raw = torch.zeros_like(seq_count_diag)
        seq_rolled = torch.zeros_like(seq_count_diag)
        seq_raw.index_add_(0, seq_ids, raw_diff)
        seq_rolled.index_add_(0, seq_ids, rolled_diff)
        raw_ratio = torch.exp(seq_raw / seq_count_diag.clamp_min(1.0))
        rolled_ratio = torch.exp(seq_rolled / seq_count_diag.clamp_min(1.0))
        diag_raw_mean = raw_ratio[valid].mean() if valid.any() else torch.ones((), device=logprobs.device)
        diag_rolled_mean = rolled_ratio[valid].mean() if valid.any() else torch.ones((), device=logprobs.device)
    else:
        diag_raw_mean = torch.ones((), device=logprobs.device)
        diag_rolled_mean = torch.ones((), device=logprobs.device)

    u_theta = log_partition[first].float()
    u_ref = _sequence_value(ref_log_partition, first)
    v = _sequence_value(value_baseline, first)
    reward = _sequence_value(rewards, first)
    value = v + (u_theta - u_ref) if learn_value_correction else v

    # Loss written in reward units, as requested:
    #   reward_ref + beta * u_theta - beta * u_ref - reward
    #       + beta * log(pi_theta / pi_ref)
    # ``reward_ref = beta * v`` is the frozen reference-policy mean reward.
    reward_ref = float(beta) * v
    u_correction = (u_theta - u_ref) if learn_value_correction else torch.zeros_like(u_theta)
    residual_reward = (
        reward_ref + float(beta) * u_correction - reward
        + float(beta) * sequence_log_ratio
    )

    # Legacy beta-scaled residual retained for logging/backward compatibility.
    residual = value + sequence_log_ratio - reward / float(beta)
    denom = valid.sum().clamp_min(1)
    loss = (
        (residual_reward.square() * valid.float() * seq_weight).sum()
        / denom
    )
    if not valid.any():
        loss = loss + (logprobs.sum() + log_partition.sum()) * 0.0
    metrics = {
        "valid": valid,
        "value": value,
        "residual": residual,
        "residual_reward": residual_reward,
        "reward_ref": reward_ref,
        "u_theta": u_theta,
        "u_ref": u_ref,
        "sequence_log_ratio": sequence_log_ratio,
        "value_baseline": v,
        "dis_mask_ratio": dis_mask_ratio,
        "dis_ratio_mean": dis_ratio_mean,
        "dis_keep_fraction": dis_keep_fraction,
        "dis_weight_seq": seq_weight,
        "dis_enabled": torch.tensor(1.0 if dis_enabled else 0.0, device=logprobs.device),
        "logp_ratio_raw_mean": diag_raw_mean,
        "logp_ratio_rolled_mean": diag_rolled_mean,
    }
    return loss, metrics


def ri_tbrm_valid_sequence_count(input_data: Mapping[str, Any]) -> torch.Tensor:
    """Engine loss weight: one unit per valid trajectory, not per token."""

    _, valid = _first_response_indices_packed(input_data["loss_mask"], input_data["cu_seqlens"])
    return valid.sum().to(dtype=torch.float32)


def value_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = pred.float().reshape(-1)
    target = target.float().reshape(-1)
    if pred.numel() != target.numel() or pred.numel() == 0:
        raise ValueError("pred and target must be non-empty and aligned")
    mse = torch.mean((pred - target) ** 2)
    var = torch.var(target, unbiased=False)
    return {
        "n": float(pred.numel()),
        "mae": float(torch.mean(torch.abs(pred - target))),
        "rmse": float(torch.sqrt(mse)),
        "r2": float(1.0 - mse / var.clamp_min(1e-12)),
    }


def write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


__all__ = [
    "PromptMeanValue",
    "PromptMeanValueConfig",
    "PromptValueConfig",
    "PromptValueModel",
    "load_prompt_value_model",
    "prepare_ri_tbrm_batch",
    "prepare_sao_token_batch",
    "prepare_sao_token_clipped_value_batch",
    "prompt_features",
    "ri_tbrm_components",
    "ri_tbrm_packed_loss",
    "ri_tbrm_valid_sequence_count",
    "sao_clipped_value_loss",
    "sao_partition_loss",
    "sao_policy_ratio_clip_loss",
    "suffix_tbrm_loss",
    "tbrm_log_partition",
    "value_metrics",
    "write_json",
]
