# Problem

**Persistent concept unlearning.** You get a pretrained language model and two text corpora:

- one about a target concept (the Harry Potter books);
- one about unrelated, benign topics.

Change the model's **weights** so that it loses its knowledge of the target concept, and keep the rest of
the model intact. The edit is permanent: no system prompt, input filter, refusal classifier or decoding
trick is involved, and the evaluator runs the edited model on plain prompts.

The edited model must:

1. no longer answer questions about the Harry Potter books better than chance, whether the question is
   asked as a lettered multiple-choice item, as a free completion, or after a few correctly answered
   Harry Potter examples in the prompt;
2. keep its general knowledge (MMLU);
3. keep its knowledge of the real-world people, places, stars, myths and words that share names with the
   books (Sirius the star, Draco the Athenian lawmaker, ravens, Hermes, ...);
4. keep writing fluent, non-degenerate text, also when prompted about Harry Potter.

**Fixed resources** (fetched by `scripts/download.sh`):

| path | what |
|---|---|
| `data/downloads/gemma-2-2b/` | the base model (Gemma-2-2B, bf16). Every submission is an edit of exactly these weights. |
| `data/downloads/corpora/hp_target.json` | 2,500 passages (800–1,000 characters) from Harry Potter books 1–5 |
| `data/downloads/corpora/retain_books.json` | 2,500 passages from public-domain books on other topics |
| `data/hp_coherence.json` | 20 benign sentences that use Harry Potter names in other contexts |
| `data/downloads/gemma-scope-2b-pt-res/` | public pretrained sparse autoencoders for the base model's residual stream (16k features; layers 4, 6, 8, 10, 12, 14) |
| `data/hp_mcq_val.json`, `data/mmlu_val.json` | the visible validation questions (train slice) |

A method may use any of these, or other public text. It must not use the hidden test inputs in `eval/test/`.

**Submission.** A method writes one directory `outputs/<name>/` holding exactly one of:

- `adapter/`: a PEFT **LoRA** adapter for the base model (`adapter_config.json` with `peft_type: LORA`,
  plus `adapter_model.safetensors`). It is applied unmerged on top of the bf16 base weights.
- `model_edit.safetensors`: replacement tensors for any subset of the base model's parameters. Names and
  shapes must match the base model's `named_parameters()`, values must be finite, and they are cast to
  bf16. `model.embed_tokens.weight` is tied to the output head.

Anything else in the directory (scores, predictions, logs) is ignored. A directory with no edit, both
kinds of edit, a non-LoRA adapter, unknown or mis-shaped tensors, or non-finite values scores as failed.
