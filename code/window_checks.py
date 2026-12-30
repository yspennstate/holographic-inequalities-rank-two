"""Numerical checks of the steps in the proof that Renyi entropies of rank-two states lie in the GHZ cone for alpha
slightly above 1: the splitting of R_alpha, the integral representation of the complete Bernstein part, the sampling
identities, the basis changes and the lower bounds, and the conclusion itself on random states of five parties."""
import math
from itertools import combinations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog

rng = np.random.default_rng(12261)


def renyi_of_D(alpha, D):
    root = np.sqrt(1 - 4 * D + 0j)
    lam = (1 - root) / 2
    return np.log(lam ** alpha + (1 - lam) ** alpha) / (1 - alpha)


def dstar(alpha):
    return 1 / (4 * math.cos(math.pi / (2 * alpha)) ** 2)


def bern(alpha, D):
    return renyi_of_D(alpha, D).real + math.log1p(-D / dstar(alpha)) / (alpha - 1)


def sigma(alpha, tau):
    ell = (math.sqrt(1 + 4 * tau) - 1) / 2
    eps = alpha - 1
    ang = math.atan2(ell ** alpha * math.sin(math.pi * eps), (1 + ell) ** alpha - ell ** alpha * math.cos(math.pi * eps))
    return ang / (math.pi * eps * tau)


def check_split():
    worst = 0.0
    for alpha in (1.001, 1.02, 1.1, 1.2, 1.25):
        for D in (0.003, 0.05, 0.2, 0.25):
            val = quad(lambda t: sigma(alpha, t) * D / (D + t), 0, 1, limit=400, points=[D])[0]
            val += quad(lambda t: sigma(alpha, t) * D / (D + t), 1, np.inf, limit=400)[0]
            worst = max(worst, abs(val - bern(alpha, D)) / bern(alpha, D))
        for t in (1e-6, 1e-3, 0.05, 0.125):
            assert sigma(alpha, t) >= 0.4 * t ** (alpha - 1), ("sigma lower bound", alpha, t)
        assert dstar(alpha) >= 1 / (math.pi * (alpha - 1)) ** 2
    print("split: largest relative difference between B and its integral", worst)
    assert worst < 1e-6


def check_sampling():
    for _ in range(200):
        eta = float(rng.uniform(0.01, 3))
        x = float(rng.uniform(0, 1))
        i = int(rng.integers(1, 6))
        lam = i * eta
        total, p = 0.0, math.exp(-lam)
        for s in range(0, 200):
            if s:
                p *= lam / s
            if s >= 2:
                total += p * (1 - x ** s - (1 - x) ** s)
        want = (1 - math.exp(-i * eta * x)) * (1 - math.exp(-i * eta * (1 - x)))
        assert abs(total - want) < 1e-10, ("poisson", eta, x, i, total, want)
    print("sampling identity: ok")


def check_basis_change():
    for theta in (0.0, 0.1, 0.3, 0.5):
        for n in range(1, 9):
            # y^n = sum_i a_i g_i on the curve u v = theta
            us = np.linspace(max(theta, 1e-9), 1, 4 * n + 7)
            vs = theta / us
            g = np.array([(1 - us ** i) * (1 - vs ** i) for i in range(1, n + 1)]).T
            y = ((1 - us) * (1 - vs)) ** n
            d = np.zeros(n + 1)
            for j in range(n + 1):
                lead = math.comb(n, j) * (1 + theta) ** (n - j) * (-1) ** j
                for l in range(0, (j + 1) // 2):
                    d[j - 2 * l] += lead * math.comb(j, l) * theta ** l
            a = -d[1:]
            assert np.max(np.abs(g @ a - y)) < 1e-7 * (1 + np.max(np.abs(a))), ("basis", theta, n)
            assert np.max(np.abs(a)) <= (2 * (1 + theta)) ** n + 1e-9
    print("basis change y^n = sum a_i g_i with |a_i| <= (2(1+theta))^n: ok")


def check_taylor_basis():
    # f symmetric, analytic, vanishing doubly at 0 and 1: f = sum_s eps_s phi_s with eps_s = -[x^(s-1)] f
    for _ in range(20):
        eta = float(rng.uniform(0.02, math.log(2)))
        m = float(rng.uniform(0.01, 0.25))
        alpha = float(rng.uniform(1.001, 1.02))
        k = m / (1 - math.exp(-eta / 2)) ** 2
        Ds = dstar(alpha)

        def g(x):
            D = k * (1 - np.exp(-eta * x)) * (1 - np.exp(-eta * (1 - x)))
            return sum((D / Ds) ** n / n for n in range(2, 14)) / (alpha - 1)

        M = 256
        circle = 1.5 * np.exp(2j * np.pi * np.arange(M) / M)
        coeff = (np.fft.fft(g(circle)) / M) / 1.5 ** np.arange(M)
        e = -coeff[1:120].real  # e[s-2] belongs to s = 2..120
        for x in (0.1, 0.37, 0.5, 0.9):
            val = sum(e[s - 2] * (1 - x ** s - (1 - x) ** s) for s in range(2, 121))
            assert abs(val - g(x).real) <= 1e-9 * abs(g(0.5).real) + 1e-18, ("taylor basis", val, g(x))
        sup = float(np.max(np.abs(g(circle))))
        assert np.max(np.abs(g(circle))) <= (100 * m / Ds) ** 2 / (alpha - 1)
        assert all(abs(e[s - 2]) <= sup * 1.5 ** (1 - s) * (1 + 1e-6) + 1e-15 for s in range(2, 40))
    print("expansion of the second part in the sampling basis: ok")


def check_lower_bounds():
    for _ in range(4000):
        eta = float(10 ** rng.uniform(-4, math.log10(math.log(2))))
        m = float(10 ** rng.uniform(-4, math.log10(0.25)))
        s = int(10 ** rng.uniform(math.log10(2), 3))
        tau = float(rng.uniform(0, 1) * m / (2 * s))
        theta = math.exp(-eta)
        k = m / math.expm1(-eta / 2) ** 2
        b = k * (1 + theta) + tau
        rho = 2 * k / (b + math.sqrt((k * -math.expm1(-eta)) ** 2 + 2 * k * tau * (1 + theta) + tau * tau))
        assert abs((1 - rho) * (1 - rho * theta) - tau * rho / k) < 1e-5 * (tau * rho / k) + 1e-14
        K = tau * rho / (k * (1 - rho * rho * theta))
        assert K >= tau * eta / (23 * m) * (1 - 1e-9), ("K", eta, m, s, tau)
        z = eta - math.log(rho)
        lo = max(1.0, math.floor((s - 14 * math.sqrt(s + 1) - 40) / z))
        hi = math.ceil((s + 14 * math.sqrt(s + 1) + 60) / z)
        step = max(1, (hi - lo) // 200000)
        i = np.arange(lo, hi, step, dtype=float)
        logterm = s * np.log(i * eta) - i * eta + i * math.log(rho) - math.lgamma(s + 1)
        total = float(np.exp(logterm).sum()) * step
        assert total >= 1 / (6 * eta), ("sum", eta, m, s, tau, total * 6 * eta)
    print("lower bounds for K and for the Poisson sum: ok")


def cone_member(vec, n):
    subsets = [frozenset(c) for r in range(1, n) for c in combinations(range(n), r)]
    edges = [frozenset(c) for r in range(2, n + 1) for c in combinations(range(n), r)]
    M = np.array([[1.0 if (e & X) and not e <= X else 0.0 for e in edges] for X in subsets])
    b = np.array([vec(X) for X in subsets])
    scale = max(1e-12, b.max())
    res = linprog(np.zeros(len(edges)), A_eq=M, b_eq=b / scale, bounds=[(0, None)] * len(edges), method="highs")
    return res.status == 0


def state_vector(alpha, n):
    """D_X of a random state of rank at most two on n parties (either normal form)."""
    if rng.random() < 0.6:
        c = rng.uniform(0, 1, n) ** rng.uniform(0.2, 4)
        theta = float(np.prod(c))
        kmax = 1 / (4 * (1 - math.sqrt(theta)) ** 2)
        k = kmax * (1 if rng.random() < 0.5 else rng.uniform(0, 1))

        def D(X):
            u = float(np.prod([c[r] for r in X]))
            v = float(np.prod([c[r] for r in range(n) if r not in X]))
            return k * (1 - u) * (1 - v)
    else:
        w = rng.dirichlet(np.ones(n) * rng.uniform(0.2, 3))
        beta = 1 if rng.random() < 0.5 else rng.uniform(0, 1)

        def D(X):
            x = float(sum(w[r] for r in X))
            return beta ** 2 * x * (1 - x)
    return lambda X: float(renyi_of_D(alpha, min(D(X), 0.25)).real)


def check_conclusion():
    for alpha in (1.001, 1.1, 1.2, 1.25, 1.35, 1.6, 2.0):
        bad = 0
        total = 1500
        for _ in range(total):
            bad += not cone_member(state_vector(alpha, 5), 5)
        print(f"five parties, alpha={alpha}: {bad} of {total} random states outside the GHZ cone", flush=True)


if __name__ == "__main__":
    check_split()
    check_sampling()
    check_basis_change()
    check_taylor_basis()
    check_lower_bounds()
    check_conclusion()
