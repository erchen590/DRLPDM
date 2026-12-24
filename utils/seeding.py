"""Seed the global RNGs so that a run is reproducible.

Why this matters for the ablation study
--------------------------------------
The final distillation draws batches from a `DataLoader(..., shuffle=True)`
and BART/BART-base use dropout, so two runs of the *same* configuration differ
by roughly +-0.003 ROUGE-L (measured: two runs of the identical full pipeline
at pruning rate 0.82 gave 0.20057 and 0.19746).  The ablation effects we want
to report are of the same order (~0.005), so without a fixed seed the table
cannot distinguish a real effect from sampling noise.

Seeding here makes every stage - MAB candidate evaluation, DDQN exploration,
and the final distillation - deterministic for a given RLDPD_SEED value, so
two configurations can be compared at identical random conditions.
"""
import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> int:
    """Seed python, numpy and torch RNGs. Returns the seed actually used."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import transformers

        transformers.set_seed(seed)
    except Exception:
        pass
    return seed
