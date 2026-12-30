"""Evaluate the six-party catalogue of holographic inequalities on all GHZ vectors.

Usage: python -I catalogue_check.py PATH/facets.json

The file is data/n=6/facets.json of github.com/SergioHC95/Holographic-Entropy-Cone
(commit 695490ac7799). Each data line holds the 63 integer coefficients c_X of an
inequality sum c_X S(X) >= 0, X running over the non-empty subsets of the parties
1..6 ordered by size and then lexicographically; party 0 is the purifier. The
program counts the superbalanced rows, those with a positive value on some GHZ
vector, and those lacking, for some party, a negative value on a four-party GHZ
vector through that party.
"""
import itertools
import sys

import numpy as np

PARTIES = range(1, 7)
SUBSETS = [set(c) for size in range(1, 7) for c in itertools.combinations(PARTIES, size)]
GHZ = [set(c) for size in range(2, 8) for c in itertools.combinations(range(7), size)]


def rows(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip().rstrip(",")
            if len(line) > 2 and line.startswith("["):
                values = [int(v) for v in line[1:-1].split(",")]
                if len(values) != len(SUBSETS):
                    raise ValueError(f"row of length {len(values)}")
                yield values


def main():
    matrix = np.array(
        [[1.0 if 0 < len(x & e) < len(e) else 0.0 for e in GHZ] for x in SUBSETS])
    table = np.fromiter(itertools.chain.from_iterable(rows(sys.argv[1])), dtype=np.int32)
    table = table.reshape(-1, len(SUBSETS))
    print("inequalities", len(table), "largest coefficient", int(np.abs(table).max()))
    pairs = [i for i, e in enumerate(GHZ) if len(e) == 2]
    fours = {p: [i for i, e in enumerate(GHZ) if len(e) == 4 and p in e] for p in range(7)}
    superbalanced = positive = without_strict = 0
    largest = None
    other = []
    for start in range(0, len(table), 8000):
        values = table[start:start + 8000].astype(np.float64) @ matrix
        values = np.rint(values).astype(np.int64)
        flat = (values[:, pairs] == 0).all(axis=1)
        superbalanced += int(flat.sum())
        other.extend(start + i for i in np.flatnonzero(~flat))
        chosen = values[flat]
        if len(chosen) == 0:
            continue
        positive += int((chosen.max(axis=1) > 0).sum())
        top = int(chosen.max())
        largest = top if largest is None else max(largest, top)
        strict = np.ones(len(chosen), dtype=bool)
        for p in range(7):
            strict &= chosen[:, fours[p]].min(axis=1) < 0
        without_strict += int((~strict).sum())
    print("superbalanced", superbalanced, "others", len(other))
    print("superbalanced with a positive GHZ value", positive, "largest value", largest)
    print("superbalanced lacking a negative four-party value for some party", without_strict)
    for index in other[:5]:
        row = table[index]
        print("  not superbalanced:", [(sorted(SUBSETS[i]), int(row[i])) for i in np.flatnonzero(row)][:8])


if __name__ == "__main__":
    main()
