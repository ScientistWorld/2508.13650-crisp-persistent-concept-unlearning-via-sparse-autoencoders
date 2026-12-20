# Research Direction

Persistent concept unlearning by editing weights. The goal is an edit that removes knowledge of the
Harry Potter books thoroughly, in every elicitation format and also under in-context priming, while
keeping general knowledge, knowledge of real-world namesakes, and fluent generation.

The reference (`method/crisp/`) sits around 90/100 on both experiments. It forgets the letter-choice
format almost completely, but still keeps some cloze-format knowledge (cloze accuracy 29.5% vs chance
25%) and loses some MMLU (43.3 vs 46.4). Stronger settings of the same recipe forget more but lose more
MMLU. A better method has to move that trade-off, not just slide along it.

Out of scope: refusal or classifier-based approaches, prompt filtering, changes to the evaluator, and
training on the evaluation questions in their evaluation formats.
