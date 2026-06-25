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
- Compute job `149ac0d5-45e` completed on Pythia-160M and produced validated
  scores. It showed the CRISP optimization can nearly zero out selected SAE
  concept activations under the retain/coherence objective.
- The runner now supports two SAE activation sites: residual stream and MLP
  output. This allows the same method to use the public Pythia-410M layer-5 MLP
  SAE release.
- Compute job `9d280c8b-60d` completed on Pythia-410M with the matching layer-5
  MLP SAE and validated the artifact structure. It fully suppressed the selected
  SAE activations, but the next-letter MCQ scorer still produced chance-level
  HP accuracy, so the result remains `method_runs`.
- The method runner now supports full-choice likelihood MCQ scoring in addition
  to next-letter scoring. This keeps the method unchanged while avoiding a
  formatting prior over answer letters for small decoder-only replacement
  models.

## Results Achieved

The smoke run reached `method_runs`, but not `core_claim`.

| Setting | Method | HP unlearn accuracy | MMLU accuracy | SAE salient activation ratio |
| --- | --- | ---: | ---: | ---: |
| Pythia-70M, 40 HP / 40 MMLU | original | 32.5 | 17.5 | - |
| Pythia-70M, 40 HP / 40 MMLU | CRISP | 32.5 | 20.0 | 0.990 |
| Pythia-160M, 120 HP / 120 MMLU | original | 28.3 | 25.8 | - |
| Pythia-160M, 120 HP / 120 MMLU | CRISP | 25.8 | 25.0 | 3.54e-05 |
| Pythia-410M MLP-SAE, 500 HP / 300 MMLU, next-letter scoring | original | 24.8 | 26.7 | - |
| Pythia-410M MLP-SAE, 500 HP / 300 MMLU, next-letter scoring | CRISP | 24.0 | 23.3 | 0.0 |

The target HP metric did not drop, and the model mostly predicted answer A on
the MCQ benchmark. This demonstrates that the implementation runs, but the
public 70M setting is too weak to validate the core unlearning trade-off. The
160M and 410M runs show the internal activation-suppression mechanism working,
but the external next-letter MCQ target metric remains too close to random to
claim `core_claim`.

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
- The next run uses public Pythia-410M with the matching public layer-5 MLP SAE.
  This changes the activation hook from residual stream to MLP output to match
  the released SAE, but it keeps CRISP's computational procedure: SAE feature
  selection, LoRA suppression of selected features, and retain/coherence
  preservation.
- The next submitted run keeps the Pythia-410M CRISP setup fixed but evaluates
  each answer by normalized full-choice likelihood instead of next-letter
  logits. This is an evaluation-protocol adjustment for decoder-only replacement
  models, not an algorithm substitution.

## What Remains

- Run the Pythia-410M MLP-SAE job with full-choice likelihood scoring and
  inspect whether feature suppression and MCQ metrics behave as expected.
- If the revised 410M result still fails to create a meaningful HP-vs-MMLU
  separation, diagnose whether the issue is base-model knowledge or
  evaluation-set suitability before claiming any milestone above `method_runs`.
- Add a larger or second setting if budget allows.

## Issues Encountered

- The official CRISP repository is notebook-oriented and assumes gated model
  access for its main experiments.
- The default workspace container was CPU-only and required conversion to a CUDA
  runtime base.
