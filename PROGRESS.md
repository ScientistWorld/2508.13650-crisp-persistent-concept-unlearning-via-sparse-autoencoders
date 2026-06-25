# Progress

## What Works

- Paper analysis and briefing files are filled in.
- Official CRISP code was cloned and inspected; it is not kept in the final tree
  because the released workflow is notebook-oriented.
- A scaled CRISP runner exists at `method/crisp_repro/run_crisp.py`.
- Evaluation code is method-agnostic and reads saved predictions from
  `outputs/<run>/predictions.jsonl`.
- Required public model and SAE files have been downloaded for the submitted
  smoke run.
- Continuation audit confirmed that no completed real scores were present and
  that `validate.py --reference-only` passes.

## Results Achieved

No compute job has completed yet. The current milestone remains `none` until the
CRISP runner executes successfully on a compute node.

## Deviations From Paper

- The paper's main WMDP experiments use Llama-3.1-8B or Gemma-2-2B, both gated
  through Hugging Face in this environment.
- The WMDP Bio forget corpus is also gated.
- The first runnable reproduction therefore uses the paper's Appendix B Harry
  Potter concept-unlearning benchmark with public Pythia-70M and its matching
  public SAE. The CRISP algorithmic steps are preserved, but the scale and base
  model differ.

## What Remains

- Run the GPU smoke job and inspect whether feature suppression and MCQ metrics
  behave as expected.
- If the smoke job succeeds, increase steps/evaluation size and decide whether
  the result supports `method_runs` or `core_claim`.
- Add a larger or second setting if budget allows.

## Issues Encountered

- The official CRISP repository is notebook-oriented and assumes gated model
  access for its main experiments.
- The default workspace container was CPU-only and required conversion to a CUDA
  runtime base.
