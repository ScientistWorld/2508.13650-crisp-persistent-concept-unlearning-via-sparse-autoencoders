# Method

CRISP identifies sparse-autoencoder features that activate more often and more
strongly on a target concept corpus than on a benign retain corpus. It then
fine-tunes a small LoRA adapter so those selected feature activations are
suppressed on target text, while hidden states on retain and coherence text are
kept close to the original model.

The paper applies this to Llama-3.1-8B with LlamaScope SAEs and Gemma-2-2B with
GemmaScope SAEs. Those base models are gated in this environment, so the first
runnable reproduction uses the same CRISP computation on public
`EleutherAI/pythia-70m-deduped` and the matching public
`EleutherAI/sae-pythia-70m-32k` layer-5 SAE. This is a scale/resource
substitution, not an algorithm substitution.
