from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file


class TopKSae(torch.nn.Module):
    """Minimal TopK SAE encoder for EleutherAI Pythia SAEs.

    CRISP only needs SAE feature activations for feature selection and the
    suppression loss, so this class implements the encoder path and top-k
    sparsification while tolerating common weight key conventions.
    """

    def __init__(self, sae_dir: str | Path, dtype: torch.dtype = torch.float32):
        super().__init__()
        sae_dir = Path(sae_dir)
        with (sae_dir / "cfg.json").open() as f:
            cfg = json.load(f)
        state = load_file(sae_dir / "sae.safetensors")
        self.k = int(cfg.get("k", 16))
        self.d_in = int(cfg.get("d_in", 0))
        self.num_latents = int(cfg.get("num_latents", 0))

        weight = self._get_first(state, ["W_enc", "encoder.weight", "encoder.W", "enc.W"])
        bias = self._get_first(state, ["b_enc", "encoder.bias", "encoder.b", "enc.b"], required=False)
        if weight.ndim != 2:
            raise ValueError(f"Expected rank-2 SAE encoder weight, got {tuple(weight.shape)}")

        # Accept either [d_in, d_sae] or [d_sae, d_in].
        if self.d_in and weight.shape[0] == self.d_in:
            weight = weight
        elif self.d_in and weight.shape[1] == self.d_in:
            weight = weight.t()
        elif self.num_latents and weight.shape[1] == self.num_latents:
            weight = weight
        elif self.num_latents and weight.shape[0] == self.num_latents:
            weight = weight.t()
        else:
            raise ValueError(f"Cannot infer SAE encoder orientation from {tuple(weight.shape)}")

        if bias is None:
            bias = torch.zeros(weight.shape[1], dtype=weight.dtype)
        elif bias.numel() != weight.shape[1]:
            bias = bias.flatten()
            if bias.numel() != weight.shape[1]:
                raise ValueError("SAE encoder bias has incompatible shape")

        self.register_buffer("weight", weight.to(dtype))
        self.register_buffer("bias", bias.to(dtype))

    @staticmethod
    def _get_first(state: dict[str, torch.Tensor], keys: list[str], required: bool = True):
        for key in keys:
            if key in state:
                return state[key]
        if required:
            raise KeyError(f"None of {keys} found in SAE state keys: {sorted(state)[:20]}")
        return None

    @torch.no_grad()
    def encode_no_grad(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.forward(hidden)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        acts = torch.relu(hidden.to(self.weight.dtype) @ self.weight + self.bias)
        k = min(self.k, acts.shape[-1])
        values, indices = torch.topk(acts, k=k, dim=-1)
        sparse = torch.zeros_like(acts)
        sparse.scatter_(-1, indices, values)
        return sparse
