"""Checks of the explicit GHZ weights of Dicke states and of photon-number states.

Run:  python verify_dicke.py
gamma(s, k) = C(k, s) * integral_0^1 t^(k-s) (1-t)^(s-1) / (-ln t) dt, evaluated exactly with Frullani's
formula as a signed sum of logarithms.
"""
import itertools
import math
import random
from decimal import Decimal, getcontext

import numpy as np

getcontext().prec = 80
random.seed(5)
FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILED.append(name)


def ln(n):
    return Decimal(n).ln()


def gamma(s, k):
    if k < s:
        return Decimal(0)
    total = sum((-1) ** (i + 1) * math.comb(s - 1, i) * ln(k - s + 1 + i) for i in range(s))
    return math.comb(k, s) * total


def q(s, m, M):
    return 1 - Decimal(math.comb(m, s) + math.comb(M - m, s)) / math.comb(M, s)


def compositions(m, limits):
    if len(limits) == 1:
        if m <= limits[0]:
            yield (m,)
        return
    for j in range(min(m, limits[0]) + 1):
        for rest in compositions(m - j, limits[1:]):
            yield (j,) + rest


def E_dicke(ks, m):
    M = sum(ks)
    total = 0
    out = Decimal(0)
    for js in compositions(m, ks):
        ways = math.prod(math.comb(k, j) for k, j in zip(ks, js))
        total += ways
        p = Decimal(ways) / math.comb(M, m)
        out -= p * p.ln()
    assert total == math.comb(M, m)
    return out


# 1. the binomial identity  ln C(M, m) = sum_s gamma(s, M) q_s(m)
worst = max(abs(ln(math.comb(M, m)) - sum(gamma(s, M) * q(s, m, M) for s in range(2, M + 1)))
            for M in range(2, 31) for m in range(M + 1))
check("ln C(M,m) = sum of gamma(s,M) q_s(m) for M <= 30", worst < Decimal("1e-50"), "largest error %.1e" % worst)

# 2. Dicke entropies with the explicit weights, and the weights are positive
cases = [(1, 1), (2, 1), (3, 1), (2, 2), (5, 3), (6, 6), (11, 1), (4, 4, 4), (3, 3, 3, 3), (1, 1, 1, 1, 1),
         (7, 2, 1), (9, 8, 5)]
for _ in range(40):
    cases.append(tuple(random.randint(1, 7) for _ in range(random.randint(2, 4))))
worst, smallest = Decimal(0), None
for ks in cases:
    M = sum(ks)
    c = {s: gamma(s, M) - sum(gamma(s, k) for k in ks) for s in range(2, M + 1)}
    smallest = min(c.values()) if smallest is None else min(smallest, min(c.values()))
    for m in range(M + 1):
        fit = sum(c[s] * q(s, m, M) for s in c)
        worst = max(worst, abs(E_dicke(ks, m) - fit))
check("Dicke: S(m) = sum of (gamma(s,M) - sum gamma(s,k_c)) q_s(m)", worst < Decimal("1e-50"),
      "%d states, largest error %.1e" % (len(cases), worst))
check("Dicke with two or more levels: every weight is positive", smallest > 0, "smallest %.3e" % smallest)

# 3. gamma(s, k) / k is nondecreasing in k and stays below 1 / (s (s-1))
ok = True
for s in range(2, 25):
    ratios = [gamma(s, k) / k for k in range(1, 61)]
    ok &= all(b >= a for a, b in zip(ratios, ratios[1:]))
    ok &= all(b > a for a, b in zip(ratios[s - 2:], ratios[s - 1:]))
    ok &= ratios[-1] < Decimal(1) / (s * (s - 1))
check("gamma(s,k)/k is nondecreasing, strictly from k = s-1 on, and below 1/(s(s-1))", ok)


# 4. the same states from the state vector (qubits), entropies of subsets of particles
def state_entropy(n_particles, weight, keep):
    vec = np.zeros((2,) * n_particles)
    for c in itertools.combinations(range(n_particles), weight):
        vec[tuple(1 if i in c else 0 for i in range(n_particles))] = 1
    vec /= np.linalg.norm(vec)
    rest = [i for i in range(n_particles) if i not in keep]
    m = np.transpose(vec, list(keep) + rest).reshape(2 ** len(keep), -1)
    pr = np.linalg.svd(m, compute_uv=False) ** 2
    pr = pr[pr > 1e-14]
    return float(-(pr * np.log(pr)).sum())


worst = 0.0
for n_particles, weight in [(3, 1), (4, 2), (6, 3), (7, 2), (8, 3)]:
    ks = (n_particles - weight, weight)
    c = {s: float(gamma(s, n_particles) - sum(gamma(s, k) for k in ks)) for s in range(2, n_particles + 1)}
    for size in range(n_particles + 1):
        for keep in itertools.islice(itertools.combinations(range(n_particles), size), 5):
            fit = sum(c[s] * float(q(s, size, n_particles)) for s in c)
            worst = max(worst, abs(state_entropy(n_particles, weight, keep) - fit))
check("Dicke: entropies of the state vector = sum with the explicit weights", worst < 1e-12,
      "largest error %.1e" % worst)


# 5. n photons in one port: weights n/(s(s-1)) - gamma(s,n)
def binomial_entropy(n, x):
    p = [math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(n + 1)]
    return -sum(a * math.log(a) for a in p if a > 0)


ok, worst = True, 0.0
for n in (1, 2, 3, 5, 9):
    smax = 160
    c = [Decimal(n) / (s * (s - 1)) - gamma(s, n) for s in range(2, smax + 1)]
    ok &= min(c) > 0
    for x in (0.17, 0.35, 0.5):
        series = sum(float(cs) * (1 - x ** s - (1 - x) ** s) for s, cs in zip(range(2, smax + 1), c))
        tail = n / smax        # the sum of n/(s(s-1)) over s > smax
        worst = max(worst, abs(series + tail - binomial_entropy(n, x)))
check("photons: weights n/(s(s-1)) - gamma(s,n) are positive", ok)
check("photons: H(Bin(n,x)) = sum of weights times (1 - x^s - (1-x)^s)", worst < 1e-10,
      "largest error %.1e" % worst)
ok = all(abs((gamma(s, 4000) - gamma(s, 3997) - gamma(s, 3))
             - (Decimal(3) / (s * (s - 1)) - gamma(s, 3))) < Decimal("2e-3") for s in range(2, 12))
check("photons are the limit of Dicke states with occupations (n, M-n)", ok)

print(len(FAILED), "checks failed")
