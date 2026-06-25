# Constraints

Future agents should keep the evaluation data, answer-choice scoring format,
and metric definitions fixed. Improvements should not be obtained by changing
the HP or MMLU question sets, filtering hard examples, adding supervised answer
labels from the evaluation questions, or scaling to a substantially larger base
model without documenting the resource change.

The current default gym setting uses `EleutherAI/pythia-410m-deduped` with the
matching public layer-5 MLP SAE from `EleutherAI/sae-pythia-410m-65k`.
Comparable improvements should keep this model family, evaluation prompts, and
question sets fixed unless the resource change is explicitly reported as a
separate setting.
