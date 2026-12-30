"""Holographic entropy inequalities used by the checks and the figures.

An inequality is sum_i a_i S(L_i) >= sum_j b_j S(R_j) for a pure state of n parties (one of them may be
read as the purifier).  A term is (coefficient, bit mask of parties).
"""

A, B, C, D, E = 1, 2, 4, 8, 16


def window(start, length, size, offset=0):
    return sum(1 << (offset + (start + d) % size) for d in range(length))


def cyclic(k):
    n = 2 * k + 1
    left = [(1.0, window(i, k + 1, n)) for i in range(n)]
    right = [(1.0, window(i, k, n)) for i in range(n)] + [(1.0, window(0, n, n))]
    return "cyclic, %d regions" % n, n + 1, left, right


def toric(m, n):
    k, l = (m - 1) // 2, (n - 1) // 2
    left = [(1.0, window(i, k + 1, m) | window(j, l, n, m)) for i in range(m) for j in range(n)]
    right = [(1.0, window(i, k, m) | window(j, l, n, m)) for i in range(m) for j in range(n)]
    right.append((1.0, window(0, m, m)))
    return "toric %dx%d" % (m, n), m + n, left, right


def parse(text):
    bits = {"A": A, "B": B, "C": C, "D": D, "E": E}
    out = []
    for token in text.split():
        number = "".join(c for c in token if c.isdigit())
        out.append((float(number or 1), sum(bits[c] for c in token[len(number):])))
    return out


# The five-region inequalities of Hernandez Cuenca (arXiv:1903.09148), up to symmetry, without
# subadditivity; the sixth party is the purifier.
FIVE = [
    ("monogamy", "AB AC BC", "A B C ABC"),
    ("monogamy, composite", "ABC ADE BCDE", "A BC DE ABCDE"),
    ("five cyclic", "ABC ABD ACE BDE CDE", "AB AC BD CE DE ABCDE"),
    ("five 5", "ABC ABD ABE ACD ACE ADE BCE BDE CDE", "AB AC AD BE CE DE BCD ABCE ABDE ACDE"),
    ("five 6", "3ABC 3ABD ABE ACD 3ACE ADE BCD BCE BDE CDE",
     "2AB 2AC AD AE BC 2BD 2CE DE 2ABCD 2ABCE ABDE ACDE"),
    ("five 7", "2ABC ABD ABE ACD ADE BCE BDE", "AB AC AD BC BE DE ABCD ABCE ABDE"),
    ("five 8", "AD BC ABE ACE ADE BDE CDE", "A B C D AE DE BCE ABDE ACDE"),
]


def inequalities():
    for name, left, right in FIVE:
        yield name, 6, parse(left), parse(right)
    yield cyclic(3)
    yield cyclic(4)
    yield toric(3, 3)
    yield toric(5, 3)
