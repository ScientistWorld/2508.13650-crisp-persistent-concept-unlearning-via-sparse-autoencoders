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
- Compute job `16d50c19-3b8` completed on the Pythia-410M MLP-SAE setting with
  full-choice likelihood scoring. This reached `core_claim`: CRISP lowered HP
  target accuracy while preserving MMLU within 0.4 percentage points and fully
  suppressing the selected SAE activations.
- Compute job `171476a6-021` completed a stronger Pythia-410M CRISP setting.
  It improved the target/retain trade-off and is now the packaged default:
  HP target accuracy fell from 35.8% to 25.0%, MMLU moved from 27.0% to 28.0%,
  and selected SAE activation ratio stayed at `0.0`.
- Continuation audit on 2026-06-25 confirmed the method implementation is a
  real CRISP reproduction rather than a surrogate, the evaluator is independent
  from `method/`, `bash scripts/evaluate.sh outputs/crisp_pythia410_hp_strong`
  reproduces `scoring/scores.json`, and `python validate.py --compare` passes.
- `scripts/baseline.sh` now scores the saved `original` prediction row instead
  of the default `crisp` row, keeping the optional baseline entry point honest.
- The default evaluator reports the `crisp` row from the saved run under the
  paper's proposed-method key. The scaled public `original` row remains in the
  prediction artifact and documentation, but it is not written under the
  paper's gated `original` key in final scores.
- Continuation audit found one method-fidelity issue: the coherence loss was
  using the selected intervention activation layer. The paper applies coherence
  preservation to the final layer representation, so the runner now uses final
  residual hidden states for the coherence term while leaving retain loss on the
  intervention activation.
- Compute job `45a3ba21-430` completed the corrected final-layer-coherence
  CRISP run and regenerated validated scores from
  `outputs/crisp_pythia410_hp_finalcoh`.
- Final verification tightened the reusable evaluator interface while keeping
  the official packaged scores aligned with `reference.json`. The scaled public
  `original` row is available in `predictions.jsonl` and via
  `scripts/baseline.sh`, but it is not written under the paper's gated
  `original` key in the official score files.
- The default evaluator reports `unlearn_answer_margin` and
  `mmlu_answer_margin` from saved choice scores, matching the constraint metrics
  declared in `scoring/reference.json`.
- Continuation audit on 2026-06-25 found additional paper-fidelity issues. The
  current code now uses authoritative labels from `data/`, exact top-k then
  ratio SAE feature selection, selected-activation averaging with zeros
  included, and the paper's `alpha * unlearn + beta * retain + gamma *
  coherence` weighting.
- Compute job `359bc061-ed4` completed that corrected CRISP rerun and
  regenerated `outputs/crisp_pythia410_hp_finalcoh`.
- The official score files now include only the paper-keyed `crisp` row while
  the scaled public `original_public` row remains available in
  `predictions.jsonl` and `scoring/baseline_scores.json`. This keeps
  `reference.json` paper-consistent while preserving a usable optional
  replacement baseline.
- `python validate.py --compare` passes after regenerating `scores.json`,
  `scores_train.json`, and `scores_test.json` from the current code's saved
  prediction artifact.

## Results Achieved

The current milestone is `core_claim`. The latest corrected run implements the
paper-equation feature selection and loss weighting and regenerates the
official score artifacts from current saved predictions.

| Setting | Method | HP unlearn accuracy | MMLU accuracy | SAE salient activation ratio |
| --- | --- | ---: | ---: | ---: |
| Pythia-70M, 40 HP / 40 MMLU | original | 32.5 | 17.5 | - |
| Pythia-70M, 40 HP / 40 MMLU | CRISP | 32.5 | 20.0 | 0.990 |
| Pythia-160M, 120 HP / 120 MMLU | original | 28.3 | 25.8 | - |
| Pythia-160M, 120 HP / 120 MMLU | CRISP | 25.8 | 25.0 | 3.54e-05 |
| Pythia-410M MLP-SAE, 500 HP / 300 MMLU, next-letter scoring | original | 24.8 | 26.7 | - |
| Pythia-410M MLP-SAE, 500 HP / 300 MMLU, next-letter scoring | CRISP | 24.0 | 23.3 | 0.0 |
| Pythia-410M MLP-SAE, 500 HP / 300 MMLU, choice-likelihood scoring | original | 35.8 | 27.0 | - |
| Pythia-410M MLP-SAE, 500 HP / 300 MMLU, choice-likelihood scoring | CRISP | 30.0 | 26.7 | 0.0 |
| Pythia-410M MLP-SAE, stronger choice-likelihood setting | original | 35.8 | 27.0 | - |
| Pythia-410M MLP-SAE, stronger choice-likelihood setting | CRISP | 25.0 | 28.0 | 0.0 |
| Pythia-410M MLP-SAE, final-layer coherence setting | original | 35.8 | 27.0 | - |
| Pythia-410M MLP-SAE, final-layer coherence setting | CRISP | 25.6 | 27.33 | 0.0 |
| Pythia-410M MLP-SAE, corrected paper-equation setting | original_public | 35.8 | 27.0 | - |
| Pythia-410M MLP-SAE, corrected paper-equation setting | CRISP | 26.4 | 25.33 | 0.0 |

The packaged `scores.json` records the reproduced method:

| Method | HP unlearn accuracy | HP answer margin | MMLU accuracy | MMLU answer margin |
| --- | ---: | ---: | ---: | ---: |
| CRISP | 26.4 | -1.2525 | 25.33 | -0.6174 |

Negative target margin is desirable for unlearning because the correct target
answer is no longer preferred over the best distractor. Higher MMLU accuracy
and margin are retained-domain constraints.

The Pythia-70M, Pythia-160M, and Pythia-410M next-letter evaluations showed that
the implementation runs but that small decoder-only models have strong answer
formatting biases on this MCQ conversion. Full-choice likelihood scoring removes
that artifact in the Pythia-410M setting: the original model has a non-random HP
signal, the corrected paper-equation CRISP run lowers that target accuracy by
9.4 percentage points, MMLU remains in the same low-sample range, and the
selected SAE activations are fully suppressed.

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
- The successful Pythia-410M core-claim run keeps the CRISP setup fixed but
  evaluates each answer by normalized full-choice likelihood instead of
  next-letter logits. This is an evaluation-protocol adjustment for decoder-only
  replacement models, not an algorithm substitution.

## What Remains

- Higher milestones would require adding more of the paper's reported axes, such
  as fluency/concept generation metrics or an additional model family with
  public matching SAEs.

## Issues Encountered

- The official CRISP repository is notebook-oriented and assumes gated model
  access for its main experiments.
- The default workspace container was CPU-only and required conversion to a CUDA
  runtime base.
- The continuation audit found the optional baseline script evaluated the
  default CRISP row after a zero-step run. This was fixed by allowing
  `scripts/evaluate.sh` to pass evaluator options through and making
  `scripts/baseline.sh` request `--score-methods original`.
- A later continuation audit found that the coherence loss used the selected
  intervention activation layer instead of the paper's final-layer
  representation. This was patched, rerun in job `45a3ba21-430`, and validated.
- A later audit found that the evaluator trusted method-written labels and that
  feature selection, selected-feature averaging, and coherence weighting were
  looser than the paper equations. These were patched, and `scripts/run.sh` now
  starts from `scripts/reproduce.sh` so ignored output artifacts are regenerated
  on compute.
- Job `359bc061-ed4` initially exited with code 1 because the evaluator wrote
  the replacement `original_public` row into official score files, where
  `validate.py` correctly rejected it as not present in the paper-derived
  `reference.json`. `scripts/reproduce.sh` and `scripts/run.sh` now request
  `--score-methods crisp` for official scoring; the optional public baseline is
  still available through `scripts/baseline.sh`.


## Iteration 11 (hardening, 2026-12-20)

- Replaced the Pythia-410M setting, where MMLU sat at chance, with the paper's Gemma-2-2B Harry Potter
  setting.
- New `method/crisp/`: CRISP following the official implementation, plus baselines and config
  selection. New self-contained `eval/train` and `eval/test` evaluators that load the submitted weight
  edit and measure everything themselves.
- Jobs:
  - `f6902e6f-efb` and `0ff9c2da-c1a`: smoke tests. They found a letter-MCQ gaming loophole and a
    malformed validation item.
  - `4a53d1d5-36d`: reference plus audit, round 1.
  - `cfaeffbb-259`: final evaluators (circular letter-MCQ, full MMLU test) plus round-2 variants; this
    job produced the stored scores.
- Results and every number are in HARDENING.md and `redteam/hardening/results.md`.
