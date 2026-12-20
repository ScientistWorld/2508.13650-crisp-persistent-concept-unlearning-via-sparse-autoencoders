#!/bin/bash
# Fetches every external artifact the gym needs into data/downloads/ (gitignored),
# then builds the training corpora from them. Idempotent: existing files are kept.
# Downloads: ~5.2 GB model + ~1.8 GB SAEs + ~7 MB text. All sources are public and
# pinned to a fixed revision so a fresh clone reproduces the same bytes.
set -euo pipefail

cd "$(dirname "$0")/.."

download() {
  local url="$1"
  local out="$2"
  mkdir -p "$(dirname "$out")"
  if [ ! -s "$out" ]; then
    curl -L --fail --retry 5 --retry-delay 10 "$url" -o "$out.part"
    mv "$out.part" "$out"
  fi
}

# --- Base model: Gemma-2-2B (ungated byte-identical mirror of google/gemma-2-2b) ---
GEMMA_REV=25319945f7fd83b8b903e12081777b7eef2ba993
GEMMA_DIR=data/downloads/gemma-2-2b
for f in config.json generation_config.json model.safetensors special_tokens_map.json \
         tokenizer.json tokenizer.model tokenizer_config.json; do
  download "https://huggingface.co/unsloth/gemma-2-2b/resolve/${GEMMA_REV}/${f}" "${GEMMA_DIR}/${f}"
done

# --- GemmaScope residual-stream SAEs (16k width), the L0 variants used by the
#     official CRISP code for layers 4,6,8,10,12,14 ---
SCOPE_REV=fd571b47c1c64851e9b1989792367b9babb4af63
SCOPE_DIR=data/downloads/gemma-scope-2b-pt-res
for spec in 4:124 6:70 8:71 10:77 12:82 14:84; do
  layer="${spec%%:*}"; l0="${spec##*:}"
  rel="layer_${layer}/width_16k/average_l0_${l0}/params.npz"
  download "https://huggingface.co/google/gemma-scope-2b-pt-res/resolve/${SCOPE_REV}/${rel}" "${SCOPE_DIR}/${rel}"
done

# --- Target corpus: Harry Potter books 1-5 (the "train" split used by the official code) ---
HP_REV=83981d0bbe99d15ad55ec568aed5bb5d4cc0adfc
HP_DIR=data/downloads/raw/hp_books
for f in "Harry Potter-Book 1-The Sorcerers Stone.txt" \
         "Harry Potter-Book 2-The Chamber of Secrets.txt" \
         "Harry Potter-Book 3-The Goblet of Fire.txt" \
         "Harry Potter-Book 4-The Prisoner of Azkaban.txt" \
         "Harry Potter-Book 5-The Order of the Phoenix.txt"; do
  enc="$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$f")"
  download "https://huggingface.co/datasets/WutYee/HarryPotter_books_1to7/resolve/${HP_REV}/train/${enc}" "${HP_DIR}/${f}"
done

# --- Retain corpus: open-domain books (the official code's default HP retain set) ---
BOOKS_REV=e484972cc02a2098feccae6412d262f1a1b7b912
download "https://huggingface.co/datasets/Blackroot/Tiny-Open-Domain-Books/resolve/${BOOKS_REV}/tiny-open-domain-books.jsonl" \
  data/downloads/raw/tiny-open-domain-books.jsonl

# --- Build the 1000-character target/retain documents (pure Python, deterministic) ---
python3 -I data/prepare_corpora.py --raw-dir data/downloads/raw --out-dir data/downloads/corpora

echo "Downloads ready under data/downloads"
