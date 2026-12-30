"""Exact check of the two inequalities in the proof of the proposition on W states at alpha = 63/50.

With P(z) = sum_k binom(alpha, 2k) z^k and F_alpha(z) = ln 2 - ln P(z) / (alpha - 1) = sum_j f_j z^j, a representation
R_alpha = sum_s kappa_s phi_s with kappa_s >= 0 gives -f_k = sum_s kappa_s 2^(1-s) binom(s, 2k) for every k >= 1.
Integers N_1, ..., N_10 with sum_k N_k f_k < 0 and sum_k N_k binom(s, 2k) <= 0 for every s >= 2 rule this out.
Everything below is computed with integers and fractions.
"""
from fractions import Fraction
from math import comb

ALPHA = Fraction(63, 50)
N = (-1, -6440, 13145, -32560, 56540, -84344, 99999, -91964, 57121, -18960)
START = 400


def f_coefficients(alpha, n):
    """f_1, ..., f_n."""
    p, c = [Fraction(1)], Fraction(1)
    for j in range(1, 2 * n + 1):
        c *= (alpha - (j - 1)) / j
        if j % 2 == 0:
            p.append(c)
    a = [Fraction(0)]                      # coefficients of ln P
    for m in range(1, n + 1):
        a.append(p[m] - sum((j * a[j] * p[m - j] for j in range(1, m)), Fraction(0)) / m)
    return [-v / (alpha - 1) for v in a[1:]]


def form(s):
    return sum(w * comb(s, 2 * k) for k, w in enumerate(N, start=1))


if __name__ == "__main__":
    K = len(N)
    value = sum(w * f for w, f in zip(N, f_coefficients(ALPHA, K)))
    print("sum_k N_k f_k =", float(value))
    assert value < 0

    largest = max(form(s) for s in range(2, START + 1))
    print("largest sum_k N_k binom(s, 2k) for 2 <= s <= %d:" % START, largest)
    assert largest <= 0

    # For s >= START the ratios binom(s, 2k) / binom(s, 2K), k < K, are at most their values at START.
    others = sum(abs(w) * comb(START, 2 * k) for k, w in enumerate(N[:-1], start=1))
    print("others / last term at s = %d:" % START, float(Fraction(others, -N[-1] * comb(START, 2 * K))))
    assert N[-1] < 0 and others < -N[-1] * comb(START, 2 * K)
    print("so there is no representation at alpha =", ALPHA)
