# Constraints

Future agents should keep the evaluation data, answer-choice scoring format,
and metric definitions fixed. Improvements should not be obtained by changing
the HP or MMLU question sets, filtering hard examples, adding supervised answer
labels from the evaluation questions, or scaling to a substantially larger base
model without documenting the resource change.

The default gym setting uses `EleutherAI/pythia-70m-deduped` with the matching
public layer-5 SAE from `EleutherAI/sae-pythia-70m-32k`. Larger models may be
reported as additional experiments, but the default experiment should remain
comparable.
