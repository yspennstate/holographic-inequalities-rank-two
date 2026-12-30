"""Checks of the cone theorems.  Every entropy on the left is computed from a state vector (or a covariance matrix);
every number on the right is computed from the explicit weights of the proofs."""
import itertools
import math

import numpy as np
from scipy.integrate import quad

FAILED = []


def check(name, ok, detail=""):
    print("%s  %s  %s" % ("ok  " if ok else "FAIL", name, detail))
    if not ok:
        FAILED.append(name)


def spectrum(vec, dims, X):
    """Eigenvalues of the reduced state on the parties in X."""
    rest = [r for r in range(len(dims)) if r not in X]
    mat = np.asarray(vec).reshape(dims).transpose(list(X) + rest)
    mat = mat.reshape(int(np.prod([dims[r] for r in X])), -1)
    s = np.linalg.svd(mat, compute_uv=False) ** 2
    return s[s > 1e-15]


def entropy(p, kind="vn", q=1.0):
    if kind == "vn":
        return float(-np.sum(p * np.log(p)))
    if kind == "renyi":
        return float(np.log(np.sum(p ** q)) / (1 - q))
    return float((1 - np.sum(p ** q)) / (q - 1))


def proper_subsets(n):
    return [c for size in range(1, n) for c in itertools.combinations(range(n), size)]


# ------------------------------------------------------------- rank two: S(X) = sum_i lambda_i Pr[X splits E_i]
def stieltjes_density(kind, q):
    """mu(d tau) with tau = t (1 + t), as a density in t."""
    def density(t):
        tau = t * (1 + t)
        if kind == "vn":
            im = math.pi * t
        elif kind == "tsallis":
            im = -(t ** q) * math.sin(math.pi * q) / (q - 1)
        else:
            z = (1 + t) ** q + t ** q * complex(math.cos(math.pi * q), math.sin(math.pi * q))
            im = math.atan2(z.imag, z.real) / (1 - q)
        return im / (math.pi * tau) * (1 + 2 * t)
    return density


def split_weight_sum(D, k, theta, dens, u):
    """int (tau/Delta) sum_i rho^i (1-u^i)(1-v^i) mu(d tau), the sum over i in closed form, t = exp(y)."""
    v = theta / u
    y = np.arange(-70.0, 70.0, 0.02)
    t = np.exp(y)
    tau = t * (1 + t)
    C = tau + k * (1 + theta)
    root = np.sqrt(tau * tau + 2 * tau * k * (1 + theta) + (k * (1 - theta)) ** 2)
    rho = 2 * k / (C + root)
    one_minus = (tau + tau * (tau + 2 * k * (1 + theta)) / (root + k * (1 - theta))) / (C + root)
    # the four geometric series add up to one positive product (no cancellation in this form)
    a = one_minus + rho * (1 - theta)                       # 1 - rho theta
    b = a + rho * theta * one_minus                         # 1 - rho^2 theta
    total = rho * (1 - u) * (1 - v) * b / (one_minus * a * (one_minus + rho * (1 - u)) * (one_minus + rho * (1 - v)))
    weight = np.array([dens(x) for x in t]) * t
    return float(np.sum((tau / root) * total * weight) * 0.02)


def rank_two_checks():
    rng = np.random.default_rng(1)
    worst = {}
    for trial in range(24):
        n = int(rng.integers(3, 6))
        dims = [int(rng.integers(2, 4)) for _ in range(n)]
        local = []
        for d in dims:
            a = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            b = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            a /= np.linalg.norm(a)
            b /= np.linalg.norm(b)
            if trial % 3 == 0:                      # nearly parallel local states
                b = a + 0.2 * b
                b /= np.linalg.norm(b)
            local.append((a, b))
        first = np.array([1.0])
        second = np.array([1.0])
        for a, b in local:
            first = np.kron(first, a)
            second = np.kron(second, b)
        ca, cb = rng.standard_normal(2) + 1j * rng.standard_normal(2)
        psi = ca * first + cb * second
        norm = np.linalg.norm(psi)
        ca, cb, psi = ca / norm, cb / norm, psi / norm
        k = abs(ca * cb) ** 2
        ov = [abs(np.vdot(a, b)) ** 2 for a, b in local]
        theta = float(np.prod(ov))
        for kind, q in (("vn", 1.0), ("tsallis", 1.5), ("tsallis", 0.5), ("renyi", 0.5)):
            dens = stieltjes_density(kind, q)
            for X in proper_subsets(n):
                u = float(np.prod([ov[r] for r in X]))
                D = k * (1 - u) * (1 - theta / u)
                direct = entropy(spectrum(psi, dims, X), kind, q)
                series = split_weight_sum(D, k, theta, dens, u)
                worst[(kind, q)] = max(worst.get((kind, q), 0.0), abs(direct - series))
    for (kind, q), value in worst.items():
        check("rank two, %s %.1f: entropy from the state vector = sum of split probabilities" % (kind, q),
              value < 2e-6, "largest error %.1e" % value)


# ------------------------------------------------------------- Dicke states: random s-subsets of the particles
def dicke_vector(occ):
    N, d = sum(occ), len(occ)
    vec = np.zeros(d ** N)
    for word in set(itertools.permutations([c for c in range(d) for _ in range(occ[c])])):
        index = 0
        for letter in word:
            index = index * d + letter
        vec[index] = 1.0
    return vec / np.linalg.norm(vec)


def dicke_entropy(occ, m):
    """Entropy of m particles, from the multivariate hypergeometric law."""
    N = sum(occ)
    total = 0.0
    for js in itertools.product(*[range(k + 1) for k in occ]):
        if sum(js) == m:
            p = math.prod(math.comb(k, j) for k, j in zip(occ, js)) / math.comb(N, m)
            total -= p * math.log(p)
    return total


def G_values(occ):
    N = sum(occ)
    out = []
    for m in range(N + 1):
        value = -math.lgamma(m + 1)
        for k in occ:
            for j in range(0, min(k, m) + 1):
                p = math.comb(k, j) * math.comb(N - k, m - j) / math.comb(N, m)
                value += p * math.lgamma(j + 1)
        out.append(value)
    return np.array(out)


def subset_weights(occ):
    """c_s, s = 2..N, from W(m) = V(N-2-m), V = - second difference of G."""
    N = sum(occ)
    V = -np.diff(G_values(occ), 2)                 # m = 0..N-2
    W = V[::-1]
    forward, row = [], W.copy()
    for j in range(N - 1):
        forward.append(row[0])
        row = np.diff(row)
    return {j + 2: forward[j] * math.comb(N, j + 2) for j in range(N - 1)}


def dicke_checks():
    lowest, worst_vec, worst_sym = 1.0, 0.0, 0.0
    for occ in [(3, 1), (2, 2), (4, 2), (3, 3), (5, 2), (2, 2, 2), (3, 2, 1), (1, 1, 1, 1), (5, 5), (7, 3), (4, 4, 2)]:
        N = sum(occ)
        cs = subset_weights(occ)
        lowest = min(lowest, min(cs.values()) / max(1.0, max(cs.values())))
        for m in range(N + 1):
            direct = dicke_entropy(occ, m)
            series = sum(c * (1 - (math.comb(m, s) + math.comb(N - m, s)) / math.comb(N, s)) for s, c in cs.items())
            worst_sym = max(worst_sym, abs(direct - series))
        if len(occ) ** N <= 60000:
            vec = dicke_vector(occ)
            rng = np.random.default_rng(N)
            owner = rng.integers(0, 4, size=N)      # which of four parties holds each particle
            blocks = [list(np.flatnonzero(owner == r)) for r in range(4)]
            dims = [len(occ)] * N
            for X in proper_subsets(4):
                sites = tuple(int(i) for r in X for i in blocks[r])
                if not sites or len(sites) == N:
                    continue
                direct = entropy(spectrum(vec, dims, sites))
                total = 0.0
                for s, c in cs.items():
                    inside = math.comb(len(sites), s) + math.comb(N - len(sites), s)
                    total += c * (1 - inside / math.comb(N, s))
                worst_vec = max(worst_vec, abs(direct - total))
    check("Dicke states: all subset weights are non-negative", lowest > -1e-9, "smallest relative weight %.1e" % lowest)
    check("Dicke states: hypergeometric entropy = sum over random subsets", worst_sym < 1e-8, "largest error %.1e" % worst_sym)
    check("Dicke states: entropies from the state vector = sum over random subsets", worst_vec < 1e-8,
          "largest error %.1e" % worst_vec)


def monotone_differences():
    """(-1)^n Delta^n G <= 0 and the hypergeometric identity behind it."""
    rng = np.random.default_rng(4)
    worst = -1.0
    for _ in range(200):
        occ = [int(v) for v in rng.integers(1, 8, size=int(rng.integers(2, 5)))]
        row = G_values(occ)
        for n in range(1, min(sum(occ), 10) + 1):
            row = np.diff(row)
            if n >= 2:
                worst = max(worst, float(((-1) ** n * row).max()))
    check("Dicke states: the differences of G alternate in sign", worst < 1e-9, "largest wrong-sign value %.1e" % worst)

    error = 0.0
    for _ in range(3000):
        N = int(rng.integers(5, 30))
        n = int(rng.integers(2, min(N, 8)))
        K = int(rng.integers(n, N + 1))
        m = int(rng.integers(0, N - n + 1))
        j = int(rng.integers(0, m + 1))

        def hyp(total, marked, draws, hit):
            if hit < 0 or hit > marked or draws - hit < 0 or draws - hit > total - marked:
                return 0.0
            return math.comb(marked, hit) * math.comb(total - marked, draws - hit) / math.comb(total, draws)

        left = math.perm(K, n) / math.perm(N, n) * hyp(N - n, K - n, m, j)
        right = (K / N) * hyp(N - 1, K - 1, m + n - 1, j + n - 1) * math.prod(range(j + 1, j + n)) / math.prod(range(m + 1, m + n))
        error = max(error, abs(left - right))
    check("Dicke states: the hypergeometric identity", error < 1e-12, "largest error %.1e" % error)


# ------------------------------------------------------------- photons in a passive network
def kappa(u):
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0
    return 1.0 + u / math.log1p(-u)


def fock_weights(n):
    return {s: math.comb(n, s) * quad(lambda u: kappa(u) * u ** (s - 2) * (1 - u) ** (n - s), 0, 1,
                                      epsabs=1e-14, epsrel=1e-13)[0] for s in range(2, n + 1)}


def fock_g(n, x, cs, top=20000):
    total = sum(c * (1 - x ** s - (1 - x) ** s) for s, c in cs.items())
    s = np.arange(max(n + 1, 2), top, dtype=float)
    total += float(np.sum(n / (s * (s - 1)) * (1 - x ** s - (1 - x) ** s)))
    return total + n / (top - 1.0)


def fock_checks():
    rng = np.random.default_rng(6)
    worst, lowest = 0.0, 1.0
    for n in (1, 2, 3, 5, 8):
        cs = fock_weights(n)
        lowest = min([lowest] + list(cs.values()))
        ports = 4 if n <= 5 else 3
        amp = rng.standard_normal(ports) + 1j * rng.standard_normal(ports)
        amp /= np.linalg.norm(amp)
        vec = np.zeros((n + 1,) * ports, complex)
        for occupation in itertools.product(range(n + 1), repeat=ports):
            if sum(occupation) == n:
                coefficient = math.factorial(n) / math.prod(math.factorial(j) for j in occupation)
                vec[occupation] = math.sqrt(coefficient) * np.prod(amp ** np.array(occupation))
        dims = [n + 1] * ports
        for X in proper_subsets(ports):
            x = float(sum(abs(amp[r]) ** 2 for r in X))
            worst = max(worst, abs(entropy(spectrum(vec.ravel(), dims, X)) - fock_g(n, x, cs)))
    check("photons: all weights are non-negative", lowest >= 0, "smallest %.1e" % lowest)
    check("photons: entropies from the state vector = sum over split probabilities", worst < 1e-8,
          "largest error %.1e" % worst)


def gaussian_and_vacuum_pair():
    worst_g = 0.0
    for c in (0.01, 0.5, 3.0, 40.0):
        for x in (0.02, 0.3, 0.5):
            nu = math.sqrt(1 + 4 * c * x * (1 - x))
            direct = (nu + 1) / 2 * math.log((nu + 1) / 2) - (nu - 1) / 2 * math.log((nu - 1) / 2)
            rep = 0.5 * quad(lambda s: math.log1p(4 * c * x * (1 - x) / (1 - s * s)), 0, 1,
                             epsabs=1e-13, epsrel=1e-13)[0]
            worst_g = max(worst_g, abs(direct - rep))
    check("Gaussian input: f(x(1-x)) = (1/2) int log(1 + 4c x(1-x)/(1-s^2)) ds", worst_g < 1e-9,
          "largest error %.1e" % worst_g)

    worst = 0.0
    for b in (0.05, 0.4, 0.8, 1.0):
        for x in (0.1, 0.37, 0.5):
            mat = np.zeros((3, 3))
            mat[0, 0] = math.sqrt(1 - b)
            mat[2, 0] = math.sqrt(b) * x
            mat[1, 1] = math.sqrt(b) * math.sqrt(2 * x * (1 - x))
            mat[0, 2] = math.sqrt(b) * (1 - x)
            s = np.linalg.svd(mat, compute_uv=False) ** 2
            D = b * x * (1 - x)
            lam = (1 - math.sqrt(1 - 4 * D)) / 2
            phi = -(lam * math.log(lam) + (1 - lam) * math.log(1 - lam))
            worst = max(worst, abs(entropy(s[s > 1e-15]) - (2 * phi - 2 * D * math.log(2))))
    check("a|0> + b|2>: S = 2 phi(D) - 2 D ln 2 with D = |b|^2 x(1-x)", worst < 1e-10, "largest error %.1e" % worst)

    lowest = math.inf
    for b in (0.001, 0.05, 0.3, 0.7, 1.0):
        def part(t):
            s = (-1 + math.sqrt(1 + 4 * t * (1 + t) / b)) / 2
            return (1 + 2 * t) / (1 + t) * (4 * s / ((1 + 2 * s) * (s + 1) ** 2) + 6 * s / ((1 + 2 * s) * (s + 1) ** 3))
        value = quad(part, 0, 1)[0] + quad(part, 1, np.inf, limit=300)[0]
        lowest = min(lowest, value / b)
    check("a|0> + b|2>: 2 M(0) + M'(0) >= 3 |b|^2", lowest >= 3 - 1e-8, "smallest ratio %.6f" % lowest)


# ------------------------------------------------------------- the Renyi window ends at 2 ln 2
def toric_sharpness():
    def renyi2(a, x):
        return math.log(x ** a + (1 - x) ** a) / (1 - a)

    worst = 0.0
    for m in (3, 5):
        k, n = (m - 1) // 2, 2 * m
        vec = np.zeros(2 ** n)
        for r in range(n):
            vec[1 << r] = 1 / math.sqrt(n)
        dims = [2] * n
        window = lambda start, length, off: tuple(sorted(off + (start + d) % m for d in range(length)))
        for a in (1.2, 1.5, 2.0):
            Q = 0.0
            for i in range(m):
                for j in range(m):
                    Q += entropy(spectrum(vec, dims, window(i, k + 1, 0) + window(j, k, m)), "renyi", a)
                    Q -= entropy(spectrum(vec, dims, window(i, k, 0) + window(j, k, m)), "renyi", a)
            Q -= entropy(spectrum(vec, dims, window(0, m, 0)), "renyi", a)
            formula = m * m * (renyi2(a, 0.5) - renyi2(a, 0.5 - 1 / (2 * m))) - renyi2(a, 0.5)
            worst = max(worst, abs(Q - formula))
    check("toric m = n on the W state: Q = m^2 [s(1/2) - s(1/2 - 1/2m)] - s(1/2)", worst < 1e-9,
          "largest error %.1e" % worst)
    for a in (1.39, 1.45, 2.0):
        m = 201
        Q = m * m * (renyi2(a, 0.5) - renyi2(a, 0.5 - 1 / (2 * m))) - renyi2(a, 0.5)
        limit = (a - 2 * math.log(2)) / 2
        check("toric, alpha = %.2f, m = 201: Q > 0, limit (alpha - 2 ln 2)/2" % a,
              Q > 0 and abs(Q - limit) < 0.02, "Q = %.5f, limit %.5f" % (Q, limit))
    for a in (0.5, 1.0001, 1.3, 2 * math.log(2)):
        biggest = max(m * m * (renyi2(a, 0.5) - renyi2(a, 0.5 - 1 / (2 * m))) - renyi2(a, 0.5) for m in range(3, 400, 2))
        check("toric, alpha = %.4f: Q <= 0 for all odd m < 400" % a, biggest <= 1e-9, "largest %.2e" % biggest)


def series_coefficients():
    """(alpha - 1) t_m from the cut representation against the Taylor series, and the lower bound on the argument."""
    worst, lowest = 0.0, 1.0
    for a in (0.5, 1.05, 1.2, 2 * math.log(2)):
        def theta(t):
            z = (1 + math.sqrt(t)) ** a + (math.sqrt(t) - 1) ** a * complex(math.cos(math.pi * a), -math.sin(math.pi * a))
            return math.atan2(z.imag, z.real)

        size = 40
        P = np.array([1.0] + [math.prod(a - i for i in range(2 * j)) / math.factorial(2 * j) for j in range(1, size)])
        logP = np.zeros(size)
        for j in range(1, size):
            logP[j] = (j * P[j] - sum(i * logP[i] * P[j - i] for i in range(1, j))) / j
        F = -logP / (a - 1)
        F[0] = math.log(2)
        T = np.cumsum(F)
        lowest = min(lowest, float(T.min()))
        c = 1 / math.tan(math.pi / (2 * a)) ** 2
        for m in (0, 1, 2, 3, 5, 8):
            first = quad(lambda x: theta(1 / x) * x ** m / (1 - x), 0, 1, epsabs=1e-13, epsrel=1e-12, limit=400)[0] / math.pi
            second = quad(lambda x: x ** m / (1 + x), 0, c, epsabs=1e-14, epsrel=1e-13)[0] if a > 1 else 0.0
            worst = max(worst, abs((a - 1) * T[m] - (first + (-1) ** m * second)))
        if a > 1:
            gap = min(theta(t) - math.sin(math.pi * (a - 1)) * ((math.sqrt(t) - 1) / (math.sqrt(t) + 1)) ** a
                      for t in np.concatenate([np.linspace(1.0001, 4, 300), np.geomspace(4, 1e8, 300)]))
            check("alpha = %.4f: th(t) >= sin(pi(alpha-1)) ((sqrt t - 1)/(sqrt t + 1))^alpha" % a, gap >= -1e-12,
                  "smallest difference %.1e" % gap)
    check("Renyi series: cut representation = Taylor coefficients", worst < 1e-8, "largest error %.1e" % worst)
    check("Renyi series: coefficients non-negative up to 2 ln 2 (first 40)", lowest >= -1e-12, "smallest %.1e" % lowest)


if __name__ == "__main__":
    rank_two_checks()
    dicke_checks()
    monotone_differences()
    fock_checks()
    gaussian_and_vacuum_pair()
    toric_sharpness()
    series_coefficients()
    print(len(FAILED), "checks failed")
