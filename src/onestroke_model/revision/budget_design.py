"""A nested label budget with identical per-update character exposure."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from onestroke_model.revision.render_groups import representatives

BUDGETS = (1, 4)


def limited_indices(ids, train, seed, budget):
    if budget not in BUDGETS:
        raise ValueError("Select one or four instances")
    groups = defaultdict(list)
    for i in train:
        groups[int(ids[i].split("/")[0])].append(i)
    chosen = []
    for char in sorted(groups):
        order = sorted(
            groups[char],
            key=lambda i: hashlib.sha256(f"budget-v1|{seed}|{ids[i]}".encode()).digest(),
        )
        # Keep the original first image, then skip members of a group already seen.
        indices = {ids[i]: i for i in order}
        order = [indices[sid] for sid in representatives(indices)]
        if len(order) < 4 or len(order) != len(set(order)):
            raise ValueError("Need at least four unique training examples per character")
        chosen.extend(order[:budget] * (4 // budget))
    return chosen
