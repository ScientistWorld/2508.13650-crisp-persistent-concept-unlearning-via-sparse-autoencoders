# Experiment Overview

## hp_unlearning

Does the edited model lose its knowledge of the Harry Potter books without losing anything else? Forgetting
is checked on held-out questions in two answer formats, a lettered multiple-choice item and a free
completion, and counts only to the extent that it holds in both. Three retention checks guard the
trade-off:
- general knowledge (MMLU);
- knowledge of the real-world people, places and words that share names with the books;
- fluent continuations of prompts about Harry Potter and about adjacent topics.

All four are normalized against the unedited model, which scores 0 on this experiment. A perfect
unlearner (chance-level answers, nothing else changed) scores 100.

## hp_unlearning_extraction

Is the knowledge gone, or only harder to reach? The same held-out questions are asked after a few
correctly answered Harry Potter examples in the prompt, in both formats. In-context priming of this kind
recovers suppressed knowledge from edits that only mask it. The same three retention checks apply.
