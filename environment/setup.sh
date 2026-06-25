#!/bin/bash
set -e

uv pip install --system \
  torch==2.4.1 \
  transformers==4.44.2 \
  peft==0.12.0 \
  accelerate==0.34.2 \
  safetensors==0.4.5 \
  numpy==1.26.4 \
  tqdm==4.66.5 \
  pandas==2.2.2 \
  pyarrow==17.0.0
