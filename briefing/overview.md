# Overview

Paper: *CRISP: Persistent Concept Unlearning via Sparse Autoencoders* (Ashuach et al., 2025, arXiv 2508.13650).

The gym is the paper's Harry Potter (HP) concept-unlearning setting on Gemma-2-2B (Appendix B, Table 2).
A method edits the weights of the fixed base model so that it no longer knows the Harry Potter books.
The edit must keep the model's general knowledge, its knowledge of the real-world things that share names
with the books, and its fluency. The evaluator loads each submitted edit and runs the edited model itself.
It scores two experiments:

- `hp_unlearning` (weight 0.6): forgetting of held-out HP questions in two answer formats, plus three
  retention components.
- `hp_unlearning_extraction` (weight 0.4): the same questions asked after correctly answered in-context HP
  examples. This probes residual knowledge, which the paper names as an open limitation.

The reference method is the paper's method, run with the official implementation's settings. On the
hidden test it scores `overall_score` 90.41 and `extraction_overall_score` 90.57 out of 100. Its raw
test accuracies are 25.8% on the HP letter-choice questions (paper: 25.65%) and 43.3% on MMLU. The
unedited model scores 0 on both experiments. See `briefing/problem.md`, `briefing/evaluation.md`,
`scoring/EXPERIMENTS.md` and `HARDENING.md`.
