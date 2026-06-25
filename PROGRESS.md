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
- Compute job `bc71d964-be6` completed the CRISP pipeline end-to-end on
  public Pythia-70M plus its matching SAE.
- `scoring/scores.json` is produced by the evaluator from saved predictions and
  passes `python validate.py --compare`.
- The runner now accepts model, SAE, layer, and optimization settings as CLI
  arguments, so the same implementation can run the larger public Pythia-160M
  residual-SAE setting.

## Results Achieved

The smoke run reached `method_runs`, but not `core_claim`.

| Setting | Method | HP unlearn accuracy | MMLU accuracy | SAE salient activation ratio |
| --- | --- | ---: | ---: | ---: |
| Pythia-70M, 40 HP / 40 MMLU | original | 32.5 | 17.5 | - |
| Pythia-70M, 40 HP / 40 MMLU | CRISP | 32.5 | 20.0 | 0.990 |

The target HP metric did not drop, and the model mostly predicted answer A on
the MCQ benchmark. This demonstrates that the implementation runs, but the
public 70M setting is too weak to validate the core unlearning trade-off.

## Deviations From Paper

- The paper's main WMDP experiments use Llama-3.1-8B or Gemma-2-2B, both gated
  through Hugging Face in this environment.
- The WMDP Bio forget corpus is also gated.
- The first runnable reproduction therefore uses the paper's Appendix B Harry
  Potter concept-unlearning benchmark with public Pythia-70M and its matching
  public SAE. The CRISP algorithmic steps are preserved, but the scale and base
  model differ.
- The next run uses public Pythia-160M with the matching public residual SAE at
  layer 5. The algorithm is unchanged; only the accessible model scale and
  optimization schedule are adjusted.
- The target/retain corpus was expanded with small agent-authored concept and
  non-concept text snippets to make SAE feature selection less brittle than the
  initial eight-sentence seed corpus.

## What Remains

- Run the Pythia-160M job and inspect whether feature suppression and MCQ
  metrics behave as expected.
- If the 160M result still fails to move the HP metric, diagnose whether the
  issue is base-model knowledge, selected feature quality, or optimization
  strength before claiming any milestone above `method_runs`.
- Add a larger or second setting if budget allows.

## Issues Encountered

- The official CRISP repository is notebook-oriented and assumes gated model
  access for its main experiments.
- The default workspace container was CPU-only and required conversion to a CUDA
  runtime base.
