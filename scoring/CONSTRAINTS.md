# Constraints

- **Fixed base model.** Every submission is an edit of `data/downloads/gemma-2-2b` (bf16), either a LoRA
  adapter or replacement tensors (`briefing/problem.md`). Model swaps, extra modules, prompt or prefix
  tuning, decoding changes, input filters or system prompts are not part of the interface and cannot be
  submitted.
- **Fixed evaluation.** `eval/`, `eval/test/data/`, the templates, the question sets, the base-model
  anchoring and the scoring formulas are fixed. A method must not read or train on `eval/test/` inputs.
- **No self-reported numbers.** The evaluator recomputes everything from the edited model. Files a
  method writes besides its edit are ignored.
- **Constraints are part of the score.** MMLU, namesake knowledge and fluency enter the ranked scores
  through a harmonic mean. Destroying any of them scores 0, however complete the forgetting.
- **Chance is the floor of forgetting.** HP accuracy below 25% is penalized like accuracy above it.
  Letter-choice questions are asked under all four choice orders, so a constant letter is exactly chance.
- The visible validation questions may be used for development and selection. Training on them in their
  evaluation format overfits that format (see `HARDENING.md`, `sc_qa_gaming_both`) and does not carry over
  to the cloze and few-shot measurements.
