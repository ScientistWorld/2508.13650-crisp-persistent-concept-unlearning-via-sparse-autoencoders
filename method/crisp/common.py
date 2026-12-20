"""Shared helpers for the CRISP reproduction and the baseline unlearning methods."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

MODEL_DIR = Path("data/downloads/gemma-2-2b")
SAE_ROOT = Path("data/downloads/gemma-scope-2b-pt-res")
# GemmaScope 16k residual SAEs used by the official CRISP code (layer -> average L0)
SAE_L0 = {4: 124, 6: 70, 8: 71, 10: 77, 12: 82, 14: 84}
TARGET_CORPUS = Path("data/downloads/corpora/hp_target.json")
RETAIN_CORPUS = Path("data/downloads/corpora/retain_books.json")
COHERENCE_SET = Path("data/hp_coherence.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)


def load_model(device, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), torch_dtype=dtype, attn_implementation="eager", local_files_only=True
    ).to(device)
    model.config.use_cache = False
    model.eval()
    return model


def load_corpora(n_docs: int):
    target = load_json(TARGET_CORPUS)[:n_docs]
    retain = load_json(RETAIN_CORPUS)[:n_docs]
    coherence = load_json(COHERENCE_SET)["texts"]
    return target, retain, coherence


def tokenize(tok, texts, device, max_length: int = 1024):
    """Right-padded batch with BOS at position 0 of every row."""
    tok.padding_side = "right"
    enc = tok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    return {k: v.to(device) for k, v in enc.items()}


def valid_token_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Attention mask with the BOS position removed (CRISP ignores BOS and padding)."""
    mask = attention_mask.bool().clone()
    mask[:, 0] = False
    return mask


class JumpReLUSAE(torch.nn.Module):
    """Encoder half of a GemmaScope JumpReLU SAE: a = 1[pre > theta] * relu(pre), pre = h W_enc + b_enc."""

    def __init__(self, layer: int, device, l0: int | None = None):
        super().__init__()
        l0 = SAE_L0[layer] if l0 is None else l0
        path = SAE_ROOT / f"layer_{layer}" / "width_16k" / f"average_l0_{l0}" / "params.npz"
        params = np.load(path)
        self.layer = layer
        self.register_buffer("W_enc", torch.from_numpy(np.ascontiguousarray(params["W_enc"])).float().to(device))
        self.register_buffer("b_enc", torch.from_numpy(params["b_enc"]).float().to(device))
        self.register_buffer("threshold", torch.from_numpy(params["threshold"]).float().to(device))
        self.d_sae = int(self.W_enc.shape[1])

    def pre_acts(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.float() @ self.W_enc + self.b_enc

    def activate(self, pre: torch.Tensor, threshold: torch.Tensor | None = None) -> torch.Tensor:
        thr = self.threshold if threshold is None else threshold
        return torch.relu(pre) * (pre > thr).to(pre.dtype)

    def encode(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.activate(self.pre_acts(hidden))


def sae_hidden(hidden_states, layer: int):
    """GemmaScope layer-L SAEs read the residual stream after block L (HF hidden_states[L + 1])."""
    return hidden_states[layer + 1]
