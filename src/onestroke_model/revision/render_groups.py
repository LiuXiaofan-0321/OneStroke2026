"""Conservative sensitivity groups, not writer IDs or proven duplicate paths."""

from __future__ import annotations


def group(sid):
    c, i = map(int, sid.split("/"))
    if i in (19, 20):
        return f"{c}/19-20"
    if c >= 20 and i in (15, 16, 17):
        return f"{c}/15-17"
    return sid


def representatives(ordered):
    """Preserve the first element for each group in a preassigned order."""
    seen = set()
    for sid in ordered:
        g = group(sid)
        if g not in seen:
            seen.add(g)
            yield sid


def retained_pairs(rows, forbidden=()):
    """Maximum matching within each character, ordered by public pair ID.

    Cannot use a flagged group twice, even inside a pair. No rating, score
    or outcome determines the result. Each small stratum contains 2–4 pairs.
    """
    from collections import defaultdict
    from itertools import combinations

    by_char = defaultdict(list)
    for row in rows:
        by_char[row["char_id"]].append(row)
    retained = set()
    roles = ("candidate_instance_id", "reference_instance_id")
    for values in by_char.values():
        pairs = sorted(values, key=lambda row: row["pair_id"])
        for n in range(len(pairs), 0, -1):
            for subset in combinations(pairs, n):
                groups = {group(r[k]) for r in subset for k in roles}
                if len(groups) == 2 * n and not groups.intersection(forbidden):
                    retained.update(r["pair_id"] for r in subset)
                    break
            else:
                continue
            break
    return retained


def one_per_group(ids):
    """Select one member of each candidate group by an outcome-free hash."""
    import hashlib

    ranked = sorted(ids, key=lambda s: hashlib.sha256(("render-group-v1|" + s).encode()).digest())
    return set(representatives(ranked))
