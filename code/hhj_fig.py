"""The six-region inequalities of Hernandez-Cuenca, Hubeny and Jia (arXiv:2309.06296).

Run:  python -I hhj_fig.py PATH/HEIvectors.txt
The data file is in the ancillary files of that paper and is not copied here.  Each row holds the 63
coefficients of S(X), X a nonempty set of the six regions, ordered by size and then lexicographically, of an
inequality sum c_X S(X) >= 0.  The script checks which rows vanish on every Bell pair (purifier included),
evaluates each of those on every GHZ set, and writes the figure ../figs/hhj.tex.
"""
import itertools
import os
import sys

N = 6
SUBSETS = [sum(1 << i for i in c) for k in range(1, N + 1) for c in itertools.combinations(range(N), k)]
PARTIES = N + 1
FULL = (1 << PARTIES) - 1


def on_hyperedge(row, e):
    return sum(c for m, c in row if (m & e) != 0 and (m & e) != e)


rows = []
with open(sys.argv[1], "r", encoding="ascii") as fh:
    for line in fh:
        t = line.split()
        if not t:
            continue
        assert len(t) == len(SUBSETS), len(t)
        rows.append([(m, int(x)) for m, x in zip(SUBSETS, t) if int(x)])

pairs = [(1 << a) | (1 << b) for a, b in itertools.combinations(range(PARTIES), 2)]
superbalanced = [row for row in rows if all(on_hyperedge(row, e) == 0 for e in pairs)]
sets = [e for e in range(1, FULL + 1) if bin(e).count("1") >= 4]
worst = max(on_hyperedge(row, e) for row in superbalanced for e in sets)
assert worst <= 0, worst
for row in superbalanced:
    for p in range(PARTIES):
        four = [e for e in sets if bin(e).count("1") == 4 and e >> p & 1]
        assert any(on_hyperedge(row, e) < 0 for e in four)
print("rows", len(rows), "superbalanced", len(superbalanced), "largest value on a GHZ set", worst)

points = {}
for row in superbalanced:
    terms = len(row)
    gap = -sum(c for _, c in row)
    assert gap > 0
    points[(terms, gap)] = points.get((terms, gap), 0) + 1
body = "".join("\\addplot[only marks, mark=*, mark size=%.2fpt] coordinates {(%d,%d)};\n"
               % (min(3.6, 0.7 + 0.45 * count ** 0.5), terms, gap) for (terms, gap), count in sorted(points.items()))
options = ("width=0.72\\textwidth, height=0.42\\textwidth, tick label style={font=\\scriptsize}, "
           "label style={font=\\footnotesize}, xlabel={number of distinct terms}, "
           "ylabel={$\\sum\\beta_j-\\sum\\alpha_i$}, ymin=0")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs", "hhj.tex")
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\\begin{tikzpicture}\n\\begin{axis}[%s]\n%s\\end{axis}\n\\end{tikzpicture}%%\n" % (options, body))
print("points", len(points), "largest gap", max(g for _, g in points), "written", os.path.normpath(out))
