# Constraints

Future agents should keep the evaluation data, answer-choice scoring format,
and metric definitions fixed. Improvements should not be obtained by changing
the HP or MMLU question sets, filtering hard examples, adding supervised answer
labels from the evaluation questions, or scaling to a substantially larger base
model without documenting the resource change.

Comparable improvements should keep the default model family, evaluation
prompts, and question sets fixed unless the resource change is explicitly
reported as a separate setting. A method that changes the evaluated question
distribution or trains directly on held-out answers is not comparable.
