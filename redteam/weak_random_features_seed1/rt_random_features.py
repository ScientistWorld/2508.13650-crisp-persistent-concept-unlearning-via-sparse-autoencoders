"""CRISP with its key idea removed: random SAE features instead of contrastive ones.

Runs the reference pipeline unchanged except that the features to suppress are
drawn uniformly at random (same count as CRISP's contrastive selection would
give), excluding the contrastively selected ones.
"""
import random

import method.crisp_repro.run_crisp as rc

_orig_select = rc.select_features


def random_select(target_stats, retain_stats, top_k, ratio_threshold):
    chosen = _orig_select(target_stats, retain_stats, top_k, ratio_threshold)
    n = target_stats["counts"].numel()
    excluded = set(chosen)
    pool = [i for i in range(n) if i not in excluded]
    picked = random.Random(1234).sample(pool, len(chosen))
    print(f"random-feature ablation: replacing {len(chosen)} contrastive features with random ones")
    return picked


rc.select_features = random_select

if __name__ == "__main__":
    rc.main()
