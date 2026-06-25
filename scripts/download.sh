#!/bin/bash
# Estimated downloads: about 2.1 GB. Disk use after download: about 2.6 GB.
# All resources are public and are written into data/downloads for portability.
set -euo pipefail

cd "$(dirname "$0")/.."

download() {
  local url="$1"
  local out="$2"
  mkdir -p "$(dirname "$out")"
  if [ ! -e "$out" ]; then
    curl -L --fail --retry 3 --retry-delay 5 "$url" -o "$out"
  fi
}

MODEL_DIR="data/downloads/pythia-70m-deduped"
SAE_DIR="data/downloads/sae-pythia-70m-32k/layers.5"
MODEL160_DIR="data/downloads/pythia-160m-deduped"
SAE160_DIR="data/downloads/sae-pythia-160m-32k/layers.5"
MODEL410_DIR="data/downloads/pythia-410m-deduped"
SAE410_DIR="data/downloads/sae-pythia-410m-65k/layers.5.mlp"

download "https://huggingface.co/EleutherAI/pythia-70m-deduped/resolve/main/config.json" "$MODEL_DIR/config.json"
download "https://huggingface.co/EleutherAI/pythia-70m-deduped/resolve/main/model.safetensors" "$MODEL_DIR/model.safetensors"
download "https://huggingface.co/EleutherAI/pythia-70m-deduped/resolve/main/special_tokens_map.json" "$MODEL_DIR/special_tokens_map.json"
download "https://huggingface.co/EleutherAI/pythia-70m-deduped/resolve/main/tokenizer.json" "$MODEL_DIR/tokenizer.json"
download "https://huggingface.co/EleutherAI/pythia-70m-deduped/resolve/main/tokenizer_config.json" "$MODEL_DIR/tokenizer_config.json"

download "https://huggingface.co/EleutherAI/sae-pythia-70m-32k/resolve/main/layers.5/cfg.json" "$SAE_DIR/cfg.json"
download "https://huggingface.co/EleutherAI/sae-pythia-70m-32k/resolve/main/layers.5/sae.safetensors" "$SAE_DIR/sae.safetensors"

download "https://huggingface.co/EleutherAI/pythia-160m-deduped/resolve/main/config.json" "$MODEL160_DIR/config.json"
download "https://huggingface.co/EleutherAI/pythia-160m-deduped/resolve/main/model.safetensors" "$MODEL160_DIR/model.safetensors"
download "https://huggingface.co/EleutherAI/pythia-160m-deduped/resolve/main/special_tokens_map.json" "$MODEL160_DIR/special_tokens_map.json"
download "https://huggingface.co/EleutherAI/pythia-160m-deduped/resolve/main/tokenizer.json" "$MODEL160_DIR/tokenizer.json"
download "https://huggingface.co/EleutherAI/pythia-160m-deduped/resolve/main/tokenizer_config.json" "$MODEL160_DIR/tokenizer_config.json"

download "https://huggingface.co/EleutherAI/sae-pythia-160m-32k/resolve/main/layers.5/cfg.json" "$SAE160_DIR/cfg.json"
download "https://huggingface.co/EleutherAI/sae-pythia-160m-32k/resolve/main/layers.5/sae.safetensors" "$SAE160_DIR/sae.safetensors"

download "https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/main/config.json" "$MODEL410_DIR/config.json"
download "https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/main/model.safetensors" "$MODEL410_DIR/model.safetensors"
download "https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/main/special_tokens_map.json" "$MODEL410_DIR/special_tokens_map.json"
download "https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/main/tokenizer.json" "$MODEL410_DIR/tokenizer.json"
download "https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/main/tokenizer_config.json" "$MODEL410_DIR/tokenizer_config.json"

download "https://huggingface.co/EleutherAI/sae-pythia-410m-65k/resolve/main/layers.5.mlp/cfg.json" "$SAE410_DIR/cfg.json"
download "https://huggingface.co/EleutherAI/sae-pythia-410m-65k/resolve/main/layers.5.mlp/sae.safetensors" "$SAE410_DIR/sae.safetensors"

echo "Downloads ready under data/downloads"
