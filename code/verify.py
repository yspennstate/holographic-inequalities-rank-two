"""Numerical checks for "Holographic entropy inequalities are reversed on rank-two and Dicke states".

Needs numpy only.  Run:  python verify.py
Each line reports one statement of the paper on examples; the last line counts the failures.
Q below is (left side) - (right side), so a holographic state has Q >= 0 and "reversed" means Q <= 0.
"""
import itertools
import math

import numpy as np

from inequalities import inequalities

FAILS = []


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + ("    [" + detail + "]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def bit(m, r):
    return (m >> r) & 1


INEQ = list(inequalities())


# ---------------------------------------------------------------- superbalance
def distance(side, r, s):
    return sum(c for c, m in side if bit(m, r) != bit(m, s))


check("superbalance: every inequality vanishes on every Bell pair",
      all(abs(distance(L, r, s) - distance(R, r, s)) < 1e-12
          for _, n, L, R in INEQ for r, s in itertools.combinations(range(n), 2)))


# ---------------------------------------------------------------- graph models
def min_cut(weights, nb, mask):
    """weights: symmetric matrix, first nb vertices are boundary vertices with labels 0..nb-1."""
    ni = len(weights) - nb
    inner = np.array(list(itertools.product([0, 1], repeat=ni)), float).reshape(2 ** ni, ni)
    side = np.zeros((2 ** ni, nb + ni))
    side[:, :nb] = [bit(mask, r) for r in range(nb)]
    side[:, nb:] = inner
    return float(((side @ weights) * (1 - side)).sum(1).min())


def random_graph(rng, nb, ni, boundary_edges=True):
    n = nb + ni
    W = np.triu(rng.random((n, n)) * (rng.random((n, n)) < rng.choice([0.3, 0.6, 0.9])), 1)
    if not boundary_edges:
        W[:nb, :nb] = 0
    return W + W.T


def Q_graph(W, n, L, R):
    cache = {}

    def S(m):
        if m not in cache:
            cache[m] = min_cut(W, n, m)
        return cache[m]

    return sum(c * S(m) for c, m in L) - sum(c * S(m) for c, m in R)


rng = np.random.default_rng(1)
worst = min(Q_graph(random_graph(rng, n, int(rng.integers(1, 5))), n, L, R)
            for _, n, L, R in INEQ for _ in range(40))
check("the listed inequalities hold on random graph models", worst > -1e-9, "smallest Q %.1e" % worst)


# ---------------------------------------------------------------- majorization (two-party convex order)
def atoms(side, p, q, w, n):
    full = (1 << n) - 1
    out = []
    for c, m in side:
        if bit(m, p) != bit(m, q):
            V = m if bit(m, q) else full ^ m
            out.append((sum(w[r] for r in range(n) if bit(V, r)), c))
    return out


def hinge(at, t):
    return sum(c * max(0.0, v - t) for v, c in at)


gap, mass, mean = np.inf, 0.0, 0.0
for _, n, L, R in INEQ:
    for _ in range(30):
        w = rng.dirichlet(np.ones(n) * rng.choice([0.3, 1.0, 3.0]))
        for p, q in itertools.permutations(range(n), 2):
            mu, nu = atoms(L, p, q, w, n), atoms(R, p, q, w, n)
            mass = max(mass, abs(sum(c for _, c in mu) - sum(c for _, c in nu)))
            mean = max(mean, abs(sum(c * v for v, c in mu) - sum(c * v for v, c in nu)))
            for t in [v for v, _ in mu] + [v for v, _ in nu]:
                gap = min(gap, hinge(nu, t) - hinge(mu, t))
check("majorization: equal mass and mean, hinge functions ordered",
      mass < 1e-12 and mean < 1e-12 and gap > -1e-12, "mass %.1e mean %.1e smallest hinge gap %.1e" % (mass, mean, gap))


def star_identity():
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(3, 8))
        p, q = rng.choice(n, 2, replace=False)
        w = rng.dirichlet(np.ones(n))
        tau, eps = rng.uniform(-0.99, 0.99), 1e-3
        c = eps * w
        c[p] = 1 + eps * (w[p] + tau)
        c[q] = 1 + eps * w[q]
        W = np.zeros((n + 1, n + 1))
        W[:n, n] = W[n, :n] = c
        for m in range(1, 2 ** n - 1):
            inside = [r for r in range(n) if bit(m, r)]
            if bit(m, p) != bit(m, q):
                v = sum(w[r] for r in range(n) if bit(m, r) == bit(m, q))
                expect = 1 + eps * v - eps * max(0.0, 2 * v - 1 - tau)
            else:
                Z = [r for r in range(n) if bit(m, r) != bit(m, p)]
                expect = eps * sum(w[r] for r in Z)
            worst = max(worst, abs(min_cut(W, n, m) - expect))
    return worst


x = star_identity()
check("star graph: the entropies used in the proof", x < 1e-12, "largest error %.1e" % x)


def gadget():
    worst_identity, worst_value = 0.0, np.inf
    for _ in range(60):
        name, n, L, R = INEQ[int(rng.integers(0, 8))]
        ni = int(rng.integers(1, 4))
        W = random_graph(rng, n, ni, boundary_edges=False)
        p, q = rng.choice(n, 2, replace=False)
        eps = 0.5 / (W.sum() + 1)
        G = eps * W
        for u in range(n, n + ni):
            for b in (p, q):
                G[u, b] += 1
                G[b, u] += 1
        deg = W.sum(1)
        for m in range(1, 2 ** n - 1):
            if bit(m, p) != bit(m, q):
                expect = ni + eps * min_cut(W, n, m)
            else:
                expect = eps * sum(deg[r] for r in range(n) if bit(m, r) != bit(m, p))
            worst_identity = max(worst_identity, abs(min_cut(G, n, m) - expect))
        sep_L = [(c, m) for c, m in L if bit(m, p) != bit(m, q)]
        sep_R = [(c, m) for c, m in R if bit(m, p) != bit(m, q)]
        worst_value = min(worst_value, Q_graph(W, n, sep_L, sep_R))
    return worst_identity, worst_value


x, y = gadget()
check("two added edges: the entropies used in the proof", x < 1e-12, "largest error %.1e" % x)
check("terms separating two parties form a valid inequality", y > -1e-9, "smallest value %.1e" % y)


# ---------------------------------------------------------------- states
def schmidt(vec, n, d, m):
    keep = [r for r in range(n) if bit(m, r)]
    rest = [r for r in range(n) if not bit(m, r)]
    t = np.transpose(vec.reshape((d,) * n), keep + rest).reshape(d ** len(keep), -1)
    p = np.linalg.svd(t, compute_uv=False) ** 2
    return p[p > 1e-15]


def entropy(p, kind="vn", q=1.0):
    if kind == "vn":
        return float(-(p * np.log(p)).sum())
    if kind == "renyi":
        return float(np.log((p ** q).sum()) / (1 - q))
    return float((1 - (p ** q).sum()) / (q - 1))


def Q_state(vec, n, d, L, R, kind="vn", q=1.0):
    cache = {}

    def S(m):
        if m not in cache:
            cache[m] = entropy(schmidt(vec, n, d, m), kind, q)
        return cache[m]

    return sum(c * S(m) for c, m in L) - sum(c * S(m) for c, m in R)


def unit(d):
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)


def product(vectors):
    out = np.array([1.0 + 0j])
    for v in vectors:
        out = np.kron(out, v)
    return out


def rank_two(n, d, spread):
    first = [unit(d) for _ in range(n)]
    second = [a + spread * unit(d) for a in first]
    second = [b / np.linalg.norm(b) for b in second]
    a, b = rng.normal() + 1j * rng.normal(), rng.normal() + 1j * rng.normal()
    v = a * product(first) + b * product(second)
    return v / np.linalg.norm(v), first, second, (a, b)


KINDS = [("vn", 1.0), ("renyi", 0.3), ("renyi", 0.8), ("tsallis", 0.5), ("tsallis", 1.5), ("tsallis", 2.0),
         ("tsallis", 3.5)]
worst = -np.inf
for _, n, L, R in INEQ[:9]:
    d = 2 if n > 6 else 3
    for trial in range(12):
        v = rank_two(n, d if trial % 2 else 2, rng.choice([0.2, 1.0, 10.0]))
        vec = v[0]
        dim = round(len(vec) ** (1 / n))
        for kind, q in KINDS:
            worst = max(worst, Q_state(vec, n, dim, L, R, kind, q))
check("reversal on random states of tensor rank two, all listed entropies", worst < 1e-9,
      "largest Q %.1e" % worst)


def determinant_formula():
    worst = 0.0
    for _ in range(100):
        n = 5
        v, first, second, (a, b) = rank_two(n, 3, 1.0)
        raw = a * product(first) + b * product(second)
        a, b = a / np.linalg.norm(raw), b / np.linalg.norm(raw)
        c = [np.vdot(f, s) for f, s in zip(first, second)]
        for m in range(1, 2 ** n - 1):
            cx = np.prod([c[r] for r in range(n) if bit(m, r)])
            cy = np.prod([c[r] for r in range(n) if not bit(m, r)])
            D = abs(a * b) ** 2 * (1 - abs(cx) ** 2) * (1 - abs(cy) ** 2)
            lam = (1 - math.sqrt(max(0.0, 1 - 4 * D))) / 2
            p = np.sort(schmidt(v, n, 3, m))
            small = p[0] if len(p) > 1 else 0.0
            worst = max(worst, abs(small - lam))
    return worst


x = determinant_formula()
check("Schmidt coefficients of a rank-two state", x < 1e-9, "largest error %.1e" % x)


def concave_and_convex():
    bad_l, bad_c = 0.0, 0.0
    xs = np.linspace(1e-4, 1 - 1e-4, 4001)
    for T in [0.05, 0.5, 2.0, 8.0, 30.0]:
        kmax = 0.25 / (1 - math.exp(-T / 2)) ** 2
        for k in [0.1 * kmax, 0.6 * kmax, kmax]:
            D = k * (1 - np.exp(-T * xs)) * (1 - np.exp(-T * (1 - xs)))
            lam = (1 - np.sqrt(np.clip(1 - 4 * D, 0, 1))) / 2
            bad_l = max(bad_l, float(np.max(lam[2:] - 2 * lam[1:-1] + lam[:-2])))
            for kind, q in KINDS:
                p = np.stack([lam, 1 - lam], 1)
                if kind == "vn":
                    s = -(p * np.log(p)).sum(1)
                elif kind == "renyi":
                    s = np.log((p ** q).sum(1)) / (1 - q)
                else:
                    s = (1 - (p ** q).sum(1)) / (q - 1)
                chi = s / (xs * (1 - xs))
                diff = chi[2:] - 2 * chi[1:-1] + chi[:-2]
                bad_c = max(bad_c, float(np.max(-diff / np.abs(chi[1:-1]))))
    return bad_l, bad_c


x, y = concave_and_convex()
check("rank two: lambda(x) concave", x < 1e-12, "largest second difference %.1e" % x)
check("rank two: chi(x) convex for every listed entropy", y < 1e-11, "largest relative defect %.1e" % y)


# ---------------------------------------------------------------- GHZ states and splitting sets
def splits(m, e):
    return (m & e) != 0 and (m & e) != e


def restriction(side, e):
    out = {}
    for c, m in side:
        u = m & e
        if u and u != e:
            key = min(u, e ^ u)
            out[key] = out.get(key, 0.0) + c
    return out


ok_strict, ok_all = True, True
for _, n, L, R in INEQ:
    full = (1 << n) - 1
    ok_all &= sum(c for c, m in L if m not in (0, full)) < sum(c for c, m in R if m not in (0, full))
    for e in range(3, 1 << n):
        if bin(e).count("1") < 2:
            continue
        value = sum(c for c, m in L if splits(m, e)) - sum(c for c, m in R if splits(m, e))
        a, b = restriction(L, e), restriction(R, e)
        vanishes = all(abs(a.get(k, 0) - b.get(k, 0)) < 1e-12 for k in set(a) | set(b))
        ok_strict &= (value < -1e-12) != vanishes and value < 1e-12
check("GHZ on a set e: Q <= 0, with equality only if the inequality vanishes on e", ok_strict)
check("sum of left coefficients < sum of right coefficients", ok_all)


# ---------------------------------------------------------------- Dicke states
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
    total = math.comb(M, m)
    out = 0.0
    for js in compositions(m, ks):
        p = math.prod(math.comb(k, j) for k, j in zip(ks, js)) / total
        out -= p * math.log(p)
    return out


def dicke_checks():
    fourth, convex, identity = -np.inf, np.inf, 0.0
    cases = [(k, M - k) for M in range(4, 41) for k in range(1, M // 2 + 1)]
    cases += [(2, 3, 4), (1, 1, 1, 1), (5, 5, 5), (1, 2, 9), (4, 4, 4, 4), (7, 6, 5), (3, 3, 3, 3, 3), (10, 1, 1)]
    for ks in cases:
        M = sum(ks)
        E = [E_dicke(ks, m) for m in range(M + 1)]
        d3 = [E[i + 3] - 3 * E[i + 2] + 3 * E[i + 1] - E[i] for i in range(M - 2)]
        fourth = max([fourth] + [d3[i + 1] - d3[i] for i in range(len(d3) - 1)])
        chi = [E[m] / (m * (M - m)) for m in range(1, M)]
        convex = min([convex] + [chi[i + 1] - 2 * chi[i] + chi[i - 1] for i in range(1, len(chi) - 1)])
        A = [None] + [E[m] / m for m in range(1, M + 1)]
        for m in range(2, M):
            left = (m - 1) * m * (m + 1) * (A[m + 1] - 2 * A[m] + A[m - 1])
            right = sum((i + 1) * (i + 2) * d3[i] for i in range(m - 1))
            identity = max(identity, abs(left - right) / max(1.0, m ** 3))
    return fourth, convex, identity, len(cases)


x, y, z, count = dicke_checks()
check("Dicke states: fourth differences of the entropy are negative", x < 1e-10, "%d states, largest %.1e" % (count, x))
check("Dicke states: E(m)/(m(M-m)) is convex", y > -1e-12, "smallest second difference %.1e" % y)
check("the identity used for the discrete lemma", z < 1e-12, "largest error %.1e" % z)


def dicke_state(ks):
    d, M = len(ks), sum(ks)
    v = np.zeros((d,) * M)
    word = [c for c, k in enumerate(ks) for _ in range(k)]
    for w in set(itertools.permutations(word)):
        v[w] = 1
    return v.ravel() / np.linalg.norm(v)


x = 0.0
for ks in [(2, 2, 2), (1, 2, 3), (3, 4)]:
    v, M = dicke_state(ks), sum(ks)
    for m in range(1, 2 ** M - 1):
        x = max(x, abs(entropy(schmidt(v, M, len(ks), m)) - E_dicke(ks, bin(m).count("1"))))
check("Dicke states: entropies from the state vector", x < 1e-9, "largest error %.1e" % x)


def Q_weight(g, w, n, L, R):
    S = lambda m: g(sum(w[r] for r in range(n) if bit(m, r)))
    return sum(c * S(m) for c, m in L) - sum(c * S(m) for c, m in R)


worst = -np.inf
for _, n, L, R in INEQ:
    for _ in range(20):
        ks = tuple(int(k) for k in rng.integers(1, 8, int(rng.integers(2, 4))))
        M = sum(ks)
        sizes = rng.multinomial(M, rng.dirichlet(np.ones(n)))
        E = [E_dicke(ks, m) for m in range(M + 1)]
        worst = max(worst, Q_weight(lambda m: E[int(m)], sizes, n, L, R))
check("reversal on Dicke states with random block sizes", worst < 1e-9, "largest Q %.1e" % worst)


# ---------------------------------------------------------------- light
def H(p):
    p = p[p > 1e-300]
    return float(-(p * np.log(p)).sum())


def binomial_entropy(n, x):
    return H(np.array([math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(n + 1)]))


def gaussian_entropy(r, x):
    nu = math.sqrt(1 + 4 * math.sinh(r) ** 2 * x * (1 - x))
    if nu - 1 < 1e-15:
        return 0.0
    return (nu + 1) / 2 * math.log((nu + 1) / 2) - (nu - 1) / 2 * math.log((nu - 1) / 2)


def convex_defect(g):
    xs = np.linspace(0.002, 0.998, 999)
    chi = np.array([g(x) / (x * (1 - x)) for x in xs])
    return float(np.max(-(chi[2:] - 2 * chi[1:-1] + chi[:-2]) / np.abs(chi[1:-1])))


x = max([convex_defect(lambda t, n=n: binomial_entropy(n, t)) for n in [1, 2, 3, 5, 10, 40]]
        + [convex_defect(lambda t, r=r: gaussian_entropy(r, t)) for r in [0.1, 0.7, 1.5, 3.0]])
check("Fock and Gaussian inputs: chi(x) convex", x < 1e-10, "largest relative defect %.1e" % x)


def squeezed_covariance(U, rs):
    n = len(rs)
    V = np.diag([e for r in rs for e in (math.exp(2 * r), math.exp(-2 * r))])
    O = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(n):
            a, b = U[i, j].real, U[i, j].imag
            O[2 * i:2 * i + 2, 2 * j:2 * j + 2] = [[a, -b], [b, a]]
    return O @ V @ O.T


def gaussian_modes_entropy(cov, m, n):
    idx = [i for r in range(n) if bit(m, r) for i in (2 * r, 2 * r + 1)]
    V = cov[np.ix_(idx, idx)]
    Om = np.kron(np.eye(len(idx) // 2), np.array([[0, 1], [-1, 0]]))
    nu = np.sort(np.abs(np.linalg.eigvals(1j * Om @ V)))[::2]
    return sum((v + 1) / 2 * math.log((v + 1) / 2) - (v - 1) / 2 * math.log((v - 1) / 2) for v in nu if v > 1 + 1e-9)


def random_unitary(n):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return q


x = 0.0
for _ in range(20):
    U, r = random_unitary(4), rng.uniform(0.2, 1.5)
    cov = squeezed_covariance(U, [r, 0, 0, 0])
    for m in range(1, 15):
        w = sum(abs(U[i, 0]) ** 2 for i in range(4) if bit(m, i))
        x = max(x, abs(gaussian_modes_entropy(cov, m, 4) - gaussian_entropy(r, w)))
check("one squeezed input: entropies from the covariance matrix", x < 1e-7, "largest error %.1e" % x)


# ---------------------------------------------------------------- where the statement stops
def minus_i3(S):
    return S(3) + S(5) + S(6) - S(1) - S(2) - S(4) - S(7)


def state_entropy(vec, n, d, kind="vn", q=1.0):
    return lambda m: entropy(schmidt(vec, n, d, m), kind, q)


def basis(dims, index):
    v = np.zeros(dims)
    v[index] = 1
    return v


three = sum(basis((3, 3, 3, 3), ix) for ix in [(0, 0, 0, 1), (1, 0, 1, 0), (2, 1, 0, 0)]).ravel() / math.sqrt(3)
value = minus_i3(state_entropy(three, 4, 3))
check("rank three: -I3 = ln(4/3) > 0", abs(value - math.log(4 / 3)) < 1e-12, "%.6f" % value)

w4 = sum(basis((2,) * 4, tuple(int(i == r) for i in range(4))) for r in range(4)).ravel() / 2
value = minus_i3(state_entropy(w4, 4, 2, "renyi", 2.0))
check("Renyi 2 on the four-party W state: -I3 = ln(625/512) > 0", abs(value - math.log(625 / 512)) < 1e-12,
      "%.6f" % value)
value = minus_i3(state_entropy(w4, 4, 2, "tsallis", 2.5))
check("Tsallis 5/2 on the four-party W state: -I3 > 0", value > 0.008, "%.6f" % value)

sym = np.zeros((2,) * 4, complex)
for ix in itertools.product(range(2), repeat=4):
    if sum(ix) in (0, 4):
        sym[ix] = 0.5
    elif sum(ix) == 2:
        sym[ix] = 0.5j * math.sqrt(2) / math.sqrt(6)
value = minus_i3(state_entropy(sym.ravel(), 4, 2))
check("symmetric four-qubit state: -I3 = ln(27/16) > 0", abs(value - math.log(27 / 16)) < 1e-12, "%.6f" % value)

tet = [np.array([1, 0]), np.array([1, math.sqrt(2)]) / math.sqrt(3),
       np.array([1, math.sqrt(2) * np.exp(2j * np.pi / 3)]) / math.sqrt(3),
       np.array([1, math.sqrt(2) * np.exp(-2j * np.pi / 3)]) / math.sqrt(3)]
W = [np.outer(t, t.conj()) / 2 for t in tet]
assert np.allclose(sum(W), np.eye(2))


def fermion_entropy(m):
    ev = np.linalg.eigvalsh(sum(W[i] for i in range(4) if bit(m, i)))
    return sum(entropy(np.array([v, 1 - v])) for v in ev if 1e-12 < v < 1 - 1e-12)


h = lambda t: entropy(np.array([t, 1 - t]))
value = minus_i3(fermion_entropy)
check("two free fermions: -I3 = 6h(1/2 + 1/(2 sqrt 3)) - 4 ln 2 > 0",
      abs(value - (6 * h(0.5 + 0.5 / math.sqrt(3)) - 4 * math.log(2))) < 1e-10 and value > 0.3, "%.6f" % value)


def two_photons(u, v):
    psi = np.zeros((3,) * 4, complex)
    for r in range(4):
        for s in range(4):
            occ = [0] * 4
            occ[r] += 1
            occ[s] += 1
            psi[tuple(occ)] += u[r] * v[s] * (math.sqrt(2) if r == s else 1.0)
    return psi.ravel() / np.linalg.norm(psi)


value = minus_i3(state_entropy(two_photons(np.ones(4) / 2, np.array([1, 1j, -1, -1j]) / 2), 4, 3))
check("two photons into two ports of the Fourier interferometer: -I3 > 0", value > 0.29, "%.6f" % value)

U = random_unitary(4)
best = -np.inf
for _ in range(400):
    U = random_unitary(4)
    cov = squeezed_covariance(U, [1.0, 1.0, 0, 0])
    best = max(best, minus_i3(lambda m: gaussian_modes_entropy(cov, m, 4)))
check("two squeezed inputs: -I3 > 0 for some interferometer", best > 0.3, "%.6f" % best)

for a in [0.5, 1.0, 1.3, 1.45, 2.0]:
    f = lambda lam: math.log(lam ** a + (1 - lam) ** a) / ((1 - a) * lam * (1 - lam)) if a != 1 else h(lam) / (lam * (1 - lam))
    step = 1e-4
    second = (f(0.5 + step) - 2 * f(0.5) + f(0.5 - step)) / step ** 2
    check("Renyi %g: second derivative of s/(x(1-x)) at 1/2 is 16(2 ln 2 - a)" % a,
          abs(second - 16 * (2 * math.log(2) - a)) < 1e-4, "%.5f" % second)

print("%d checks failed" % len(FAILS))
