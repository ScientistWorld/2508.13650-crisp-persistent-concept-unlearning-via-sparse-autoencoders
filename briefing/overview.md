# Overview

The paper introduces CRISP, a persistent concept-unlearning method that uses
pretrained sparse autoencoders to find concept-relevant features and LoRA
fine-tuning to suppress them in the model's parameters. The claimed benefit is
better target forgetting while preserving benign knowledge and fluent
generation.

This workspace packages a scaled, open-resource reproduction focused on the
Appendix B Harry Potter benchmark. The default run evaluates the unedited model
and a CRISP-edited model with the same artifact-based scorer.
