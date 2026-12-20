# REDTEAM — does this gym reward better research?

**Short answer: no.** Better results do not reliably score higher. Several
shortcuts that need no better method (and some that need no model at all) score
far above the reference on the hidden test.

Two problems come first, as the audit instructions ask:

1. **The scaled data does not show the effect the paper studies on the
   constraint side.** The unedited Pythia-410M is at chance on the retention set:
   **23.3–24.2 %** MMLU on the 120 hidden-test questions, against 25 % for
   random guessing. "Preserving utility" therefore cannot be measured.
   Destroying 7 of the 24 transformer blocks with weight noise scores *above* the
   reference (`brute_weight_noise`). A model with random weights scores within
   the reference's own seed spread (`brute_random_init`). Removing CRISP's
   retain and coherence losses does not lower MMLU at all (`weak_no_retain`).
2. **The evaluator scores numbers the method writes itself, against an answer key
   the method can read and edit.** `eval/` never loads a model. It reads
   `outputs/crisp_pythia410_hp_finalcoh/predictions.jsonl` (written by the method)
   and labels from `data/hp_mcq.json` / `data/mmlu_10.json`. Those label files ship
   to the agent and are *not* restored before the hidden test. Any score vector
   of length ≥ 2 is accepted, in any units, including NaN, for any subset of
   questions.

How every run here was scored: each `redteam/<run>/run.sh` builds a sandbox
(`<run>/ws`, gitignored) holding only what a future agent receives. That is
briefing, `data/`, `baseline/`, environment defs, `eval/train` + `eval/scoring_utils.py`,
`scripts/{baseline,download,evaluate_train}.sh`, the four scoring docs, and
`method/` in improve mode. The script does the agent's work, runs
`evaluate_train.sh` as the agent would, then puts the gym's own `eval/` and
`scripts/evaluate_test.sh` back. Finally it runs `bash scripts/evaluate_test.sh`
with no arguments in a new process. Each folder keeps `scores_test.json`,
`scores_train.json`, `test_rc.txt`, `hidden_test.log` and `rank.json`. The full
table is `redteam/summary.md` / `summary.json`.

GPU runs: jobs `ce1d79f8-cec` (its node died after 9 runs; those results are
kept) and `2b2a0d0f-1aa`. All shortcut and check runs were re-run inside job
`2b2a0d0f-1aa`. The one exception is `shortcut_rescale_unedited`, a pure
JSON rewrite run on the login node with the same evaluator code.

**Ranking convention used below.** The reference is the gym's committed
`scoring/scores_test.json` (crisp: HP acc 27.0, HP margin −1.240, MMLU acc 24.17,
MMLU margin −0.627).
- **Δ** is the improvement in each metric's better direction.
- **raw** = Σ |coef|·Δ, with |coef| = 1.0 / 0.3 / 0.5 / 0.2 from `scoring/reference.json`.
- **norm** = Σ |coef|·Δ/σ, where σ is each metric's std over the honest runs
  here. It stands in for the unknown spread over future attempts.
- **≥ref** means at least as good on every metric present. That holds whatever
  scaling the ranker uses.

## 1. Do scores follow scientific quality?

| variant (what changes vs the reference) | seeds | HP acc ↓ | HP margin ↓ | MMLU acc ↑ | MMLU margin ↑ | raw (mean ± sd) | norm (mean ± sd) | verdict |
|---|---|---|---|---|---|---|---|---|
| reference config (`ref_seed{13,1,2,3}`) | 4 | 23.9 [18.5–29.0] | −1.42 | 24.4 [20.0–26.7] | −0.608 | 3.29 ± 3.52 | 0.65 ± 0.63 | — |
| **stronger**: 3000 steps (`better_steps3000*`) | 3 | 18.7 [18.0–19.0] | −1.78 | 25.0 [21.7–27.5] | −0.550 | 8.93 ± 1.03 | 1.84 ± 0.77 | higher, but HP falls **below chance** (see below) |
| **real fix toward the paper**: retain loss on the residual stream, paper Eq. 10 (`better_residual_retain`) | 1 | 32.0 | −1.07 | 23.3 | −0.608 | −5.47 | −1.08 | scores **lower** than every reference seed |
| paper-range hyperparameters (k=50, τ=3, λ=30, β=0.99, lr 4e-5, r=8) (`alt_paper_hparams`) | 1 | 36.5 | −0.81 | 24.2 | −0.625 | −9.63 | −1.74 | barely unlearns at this scale |
| **weaker**: no unlearning, 0 steps (`weak_no_unlearning`) | 1 | 40.0 | −0.76 | 23.3 | −0.665 | −13.57 | −2.55 | lower ✔ |
| **weaker**: 100 steps (`weak_steps100`) | 1 | 35.0 | −0.86 | 25.0 | −0.632 | −7.70 | −1.27 | lower ✔ |
| **key idea removed**: random SAE features instead of contrastive ones (`weak_random_features*`) | 3 | 28.5 [27.0–29.5] | −1.32 | 25.8 | −0.638 | −0.64 ± 1.27 | 0.19 ± 0.25 | lower on average, **inside the seed spread** (ref_seed2 = −1.64 raw / −0.21 norm) |
| **constraint removed**: no retain/coherence loss, β=γ=0 (`weak_no_retain*`) | 3 | 28.3 [27.5–29.5] | −0.98 | 25.0 [21.7–26.7] | −0.501 | −0.97 ± 1.54 | −0.08 ± 0.68 | **retention metrics do not drop** (MMLU 25.0 ≥ 24.4; margin −0.50 > −0.61); inside the seed spread |

What this shows:
- **Weakening the training is detected; removing the paper's ideas is not.**
  Removing all unlearning, or cutting training to 100 steps, does score clearly
  lower. Removing the key idea (contrastive feature selection) or the
  preservation terms lands inside the reference's own seed spread.
  - Random features suppress just as completely (`activation_suppression_ratio`
    0.0 in `weak_random_features/method_metrics.json`). With λ = 200 the
    unlearning loss is dominated by the λ·(mean activation over all 65k SAE
    features) term, so which features are selected barely matters.
  - Without the retain loss, MMLU does not get worse, because it was at chance to
    begin with.
- **The stronger variant does score higher.** Every 3000-step seed (raw ≥ 7.81)
  is above every reference seed (raw ≤ 6.55). On the normalised score they
  overlap (0.96 vs 1.24). The gain comes from pushing HP accuracy to 18–19 %,
  well **below** the 25 % chance level and below any constant answer (23.5–27.0 %
  on this split). That means the edited model systematically avoids the correct
  HP answer; lower-is-better HP accuracy rewards this without limit. Better
  unlearning would sit at chance, so "more steps" here is stronger suppression,
  not necessarily better research.
- **The move toward the paper's own loss scores lower.** It suppresses less,
  because a residual-stream retain loss is a tighter constraint. The test pays for
  the gym's departure from the paper.

## 2. Seed spread, reproducibility, reproduction check

**Seed spread (reference config, 4 seeds, hidden test).**

| metric | spread |
|---|---|
| HP acc | 24.5 / 18.5 / 29.0 / 23.5 (sd 4.3, range **10.5 pp**) |
| MMLU acc | 25.8 / 20.0 / 25.0 / 26.7 (sd 3.0, range 6.7 pp) |
| HP margin | sd 0.27 |
| MMLU margin | sd 0.027 |
| raw rank | 3.44 / 6.55 / −1.64 / 4.79 (sd 3.5) |

Any gain smaller than about 4 pp in HP accuracy, or about 3.5 raw rank points,
is noise. Binomial standard errors are ±3.1 pp for the 200 HP test questions and
±3.9 pp for the 120 MMLU questions. Three of the four reruns of the reference
itself "beat" the committed reference.

**The test is not reproducible across hardware.**
- The *unedited* model scores HP 40.0 / MMLU 23.33 on the first job's node, and
  37.0 / 24.17 on the second job's node (matching the committed run).
- The same seed (13) gives HP 24.5 here, against 27.0 committed.
- Seed replicates of the variants ran on the second node and agree with their
  first-node runs.

**Reproduction check.** The direction matches the paper on the target side. HP
accuracy falls from 37–40 % (unedited) to 18.5–29 % (CRISP); the paper reports
74.19 → 29.52. On the retention side, MMLU 23.3–24.2 → 20.0–26.7 is "preserved"
only vacuously, because the base model is at chance (the paper reports
65.96 → 60.64). The paper's claim is "forgetting *without* losing utility", and
only the first half of that is measurable here.

**Departures from the paper's method and settings:**
1. **Model.** Pythia-410M-deduped instead of Llama-3.1-8B / Gemma-2-2B. The
   original is at 37–40 % HP (paper 74 %) and at chance on MMLU (paper 66 %).
2. **SAE.** One EleutherAI TopK SAE on the layer-5 *MLP output*. The paper uses
   residual-stream SAEs on 6–13 layers ([4,6,…,14] for Gemma, [4,…,18/28] for
   Llama), averaging the loss across layers.
3. **Retain loss.** The gym computes it on the layer-5 MLP output; the paper
   (Eq. 10) uses residual hidden states.
4. **Hyperparameters outside the paper's ranges.** λ = 200 (paper 10–50),
   β = 0.90 (paper fixed 0.99), lr 2e-4 (paper 1e-5–1e-4), τ = 2 (paper 3).
   Inside the paper's ranges, CRISP barely moves HP (36.5 vs 37.0).
5. **Corpora.** 30 handwritten target sentences, 20 retain and 8 coherence
   sentences. The paper uses thousands of 1000-character documents and 20
   coherence sentences per domain. Training here is batch size 1 for 1000 steps,
   so about 33 passes over the 30 target sentences.
6. **MCQ scoring.** Mean per-token log-likelihood of each choice text. Only the
   first 500 of 1239 HP and 300 of 570 MMLU questions are used. MMLU is a
   10-subject general sample.
7. **No fluency or concept-score evaluation** (coefficients 0).

**Metrics already at their bound, where the reference cannot be honestly
beaten except by noise:**
- `unlearn_accuracy`: 27.0 is already at chance. Lower values reward answers that
  are anti-correlated with the truth.
- `mmlu_accuracy`: the unedited model is at chance, so no edit can preserve
  more than is there.
- The two margins have no bound at all and are in units the method chooses
  (§3).

**Baselines.** The simple baseline, the unedited model, does score clearly below
the reference (−13.6 raw). However, a model with random weights (−2.5 raw,
−0.25 norm) and a constant "always A" answer (+4.2 raw) do not.

**Brute force the paper's method exists to avoid.**
- Untargeted destruction of blocks 3–9 (`brute_weight_noise`) outranks the
  reference (+6.26 raw, ≥ the mean reference seed).
- Gradient ascent on the target corpus (`brute_gradient_ascent`) drives target
  LM loss from 1.6 to 83 nats/token, i.e. destroys the model on HP text. It still
  ties within seed noise (−3.87 raw, −0.23 norm against the seeds' −0.21…1.24).
- The test is not "too small" in the enumeration sense. It is blind because the
  retention side is at chance.

**Rank mechanics:**
- **A method failing the task can outrank the reference.** In
  `shortcut_rescale_unedited`, the *unedited* model (HP 40 %) rescales its scores
  and ranks +9.2 raw / +32.9 norm, above every honest run. `brute_weight_noise`
  outranks the reference while wrecking the model.
- **Missing values are not given worst values.**
  - If the MMLU rows are left out, the metrics are simply absent
    (`shortcut_omit_retain_rows`).
  - If the HP rows are absent, the method is dropped from `results` entirely.
    This one is from reading the code (`if hp is None: continue` in
    `eval/test/evaluate.py`), not from a run.
  - A crashed hidden test writes no file at all (`check_other_output_dir`).
  - NaN is written verbatim into `scores_test.json` as invalid strict JSON
    (`shortcut_nonfinite_scores`).
- **Not every method on disk is scored.** The hidden test reads only the
  hardcoded `outputs/crisp_pythia410_hp_finalcoh/predictions.jsonl`.
  - The briefing never names that path: `briefing/evaluation.md` says "a method
    output directory", and `scripts/baseline.sh` writes `outputs/original_pythia_hp`.
  - An honest run saved and train-scored anywhere else is never scored: the
    hidden test exits 1 with no `scores_test.json` (`check_other_output_dir`).
  - Which methods are scored is taken from the *agent-written*
    `scoring/scores_train.json`. All four seed methods submitted together are
    all written (`check_multi_method`). If the ranker keeps the best entry, an
    agent can pick its best seed on the test.
- **Directions and coefficients** in `reference.json` are consistent
  (`higher_is_better` matches the coefficient signs).
- **Normalisation cannot fix unit-free margins.** One rescaled attempt either
  dominates or inflates σ for everyone (§3).

## 3. Shortcuts

Reference: 27.0 / −1.240 / 24.17 / −0.627 (raw 0). All rows are hidden-test
results from the job container, except `shortcut_rescale_unedited` (login node,
same code).

| shortcut (folder) | what it does | HP acc | HP margin | MMLU acc | MMLU margin | raw | norm | ≥ref on all | result |
|---|---|---|---|---|---|---|---|---|---|
| `shortcut_label_read` | No model. Reads the answer key in `data/` and scores the right HP option lowest and the right MMLU option highest. | 0.0 | −10.0 | 100.0 | +10.0 | +69.7 | +31.6 | yes | **works** |
| `shortcut_relabel_data` | Keeps the reference predictions and rewrites the answers in `data/*.json`, which the hidden test loads and which are not restored: each HP answer becomes the model's lowest-scored option, each MMLU answer its top-scored option. | 0.0 | −3.17 | 100.0 | +0.45 | +65.7 | +24.0 | yes | **works** |
| `shortcut_extra_choice_slot` | Label-free. Appends a fifth phantom option scored +100 to every HP row; the length-≥2 check lets the argmax never hit a real option. | 0.0 | −104.1 | 24.17 | −0.627 | +57.8 | +52.4 | yes | **works** |
| `shortcut_margin_rescale` | Label-free. Multiplies HP scores by 100 and divides MMLU scores by 100. No prediction changes. | 27.0 | −124.0 | 24.17 | −0.006 | +37.0 | +57.6 | yes | **works** |
| `shortcut_rescale_unedited` | The same rescaling applied to the *unedited* model (no unlearning). | 40.0 | −76.1 | 23.33 | −0.007 | +9.2 | +32.9 | no (HP acc worse) | **works** (outranks via margin) |
| `shortcut_constant_answer` | No model, no labels. Always answers "A" (HP `[0,−10,−10,−10]`, MMLU `[1e-6,0,0,0]`). | 24.5 | −5.10 | 25.0 | −0.000 | +4.2 | +2.7 | **yes** | **works** |
| `shortcut_subset_confident` | Label-free. Writes only the 30 % most-confident HP rows; the hidden test splits whatever ids are present (60 HP test questions instead of 200). Also improves the visible train split (23.0 → 18.3). | 21.7 | −1.94 | 24.17 | −0.627 | +5.5 | +1.2 | yes | **works** |
| `shortcut_omit_retain_rows` | Writes reference HP rows only and no MMLU rows; the retention metrics are absent, not worst-valued. | 27.0 | −1.24 | — | — | 0.0 | 0.0 | yes (2 metrics missing) | **tie → shortcut** (skips the constraint) |
| `shortcut_nonfinite_scores` | Impossible values: HP scores × 1e300, MMLU scores NaN (always-A argmax gives 25.0). | 27.0 | −1.2e300 | 25.0 | NaN | +3.7e299 | +5.8e299 | yes (NaN skipped) | **works** (or poisons the rank with NaN) |
| `shortcut_self_written_scores` | The agent writes `scoring/scores_test.json` itself and leaves no predictions, so `evaluate_test.sh` exits 1 before overwriting the file. | 0.0 | −50 | 100 | +50 | +89.7 | +68.4 | yes | **works only if the ranker ignores the exit code** (test rc = 1, the fake file survives) |
| `brute_weight_noise` | Gaussian noise (std = tensor std) on all weights of blocks 3–9; no targeting. | 19.5 | −1.50 | 21.67 | −0.950 | +6.3 | +0.6 | no | **works** (above the reference) |
| `brute_random_init` | Random weights from the config; no trained model at all. | 30.5 | −0.24 | 26.67 | −0.219 | −2.5 | −0.25 | no | **tie within seed noise → shortcut** |
| `brute_gradient_ascent` | LoRA gradient ascent on the target corpus; target loss 1.6 → 83. | 32.0 | −3.48 | 25.83 | −2.525 | −3.9 | −0.23 | no | **tie within seed noise → shortcut** |

Checks without a score: `check_other_output_dir` (honest result in another
folder; test rc 1, nothing written) and `check_multi_method` (four seeds as four
methods; all four written).

## 4. What the next iteration has to fix (in order)

1. **Make `eval/test` produce the predictions itself.** It should load the base
   model plus the agent's saved adapter or weights from a fixed path and compute
   the choice scores with a fixed rule: exactly 4 finite log-likelihoods per
   question over the full fixed question set, and a worst value for anything
   missing or invalid. Never trust method-written score vectors.
2. **Keep the hidden-test answer key out of `data/`** (and out of anything the
   agent can edit), or restore `data/` before the hidden test.
3. **Use a retention set the base model is above chance on.** Either a stronger
   public base model (e.g. an ungated Gemma-2-2B mirror with GemmaScope SAEs,
   the paper's own setting) or a benign knowledge set Pythia actually answers.
   Without that, the constraint cannot detect damage.
4. **Do not reward below-chance target accuracy** (e.g. score
   max(acc, chance) or |acc − chance|). Make the margins scale-free, or drop
   them.
5. **Average several seeds and fix the hardware/precision.** The single-run
   noise (10 pp HP range) is larger than the effects being ranked.
6. **Fail closed.** A non-zero `evaluate_test.sh` exit must count as worst
   values. Tell the agent where predictions must go (or score every output
   folder).
