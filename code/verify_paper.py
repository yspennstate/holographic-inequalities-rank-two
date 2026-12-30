"""Checks of identities and examples used in Sections 4 to 9 of the paper.

Each line reports one statement; the last line counts the failures.
"""
import itertools
import math
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

from inequalities import FIVE, parse, toric

failed = []


def check(name, ok, detail=""):
    if not ok:
        failed.append(name)
    print("%-5s %s    %s" % ("ok" if ok else "FAIL", name, detail))


# tanh-sinh nodes on (0, 1), and the same nodes carried to (0, infinity)
tau = np.linspace(-3.9, 3.9, 500)
u = 0.5 * np.pi * np.sinh(tau)
x01 = 1.0 / (1.0 + np.exp(-2 * u))
y01 = 1.0 / (1.0 + np.exp(2 * u))
w01 = 0.25 * np.pi * np.cosh(tau) / np.cosh(u) ** 2 * (tau[1] - tau[0])
keep = (x01 > 0) & (x01 < 1) & (y01 > 0)
x01, y01, w01 = x01[keep], y01[keep], w01[keep]
half_line = x01 / y01
half_weight = w01 / y01 ** 2
minus_log = np.empty_like(x01)
near_one = y01 < 0.5
minus_log[near_one] = -np.log1p(-y01[near_one])
minus_log[~near_one] = -np.log(x01[~near_one])
rng = np.random.default_rng(7)


def h(t):
    return 0.0 if t <= 0 or t >= 1 else -t * math.log(t) - (1 - t) * math.log(1 - t)


def poisson():
    worst = 0.0
    s = half_line
    for x in (0.03, 0.3, 0.5):
        for p in (0.2, 1.0, 6.0):
            f = (1 - np.exp(-s * x)) * (1 - np.exp(-s * (1 - x)))
            right = p * (p + 1) / (2 * p + 1) * np.sum(half_weight * np.exp(-p * s) * f)
            worst = max(worst, abs(right - x * (1 - x) / (x * (1 - x) + p * (p + 1))))
    check("Poisson sets: the identity for D/(D + p(p+1))", worst < 1e-10, "largest error %.1e" % worst)


def geometric():
    worst = 0.0
    for trial in range(40):
        c = rng.uniform(0.0, 1.0, 6)
        inside = rng.integers(0, 2, 6).astype(bool)
        k, t = rng.uniform(0.05, 0.25), rng.uniform(0.02, 2.0)
        theta = c.prod()
        uu, vv = c[inside].prod(), c[~inside].prod()
        b = 1 + theta + t / k
        rho = 2.0 / (b + math.sqrt(b * b - 4 * theta))
        i = np.arange(1, 4000)
        series = np.sum(rho ** i * (1 - uu ** i) * (1 - vv ** i))
        right = (1 - rho) * (1 - rho * theta) / (1 - rho * rho * theta) * series
        D = k * (1 - uu) * (1 - vv)
        worst = max(worst, abs(right - D / (D + t)))
    check("independent sets: the identity for D/(D + tau)", worst < 1e-12, "largest error %.1e" % worst)


def entropy_integrals():
    t = half_line
    worst = 0.0
    for lam in (0.001, 0.1, 0.37, 0.5):
        D = lam * (1 - lam)
        base = D / (D + t * (t + 1)) * (1 + 2 * t) / (1 + t)
        worst = max(worst, abs(np.sum(half_weight * base) - h(lam)))
        for q in (0.5, 1.5):
            Tq = (1 - lam ** q - (1 - lam) ** q) / (q - 1)
            right = math.sin(math.pi * q) / (math.pi * (1 - q)) * np.sum(half_weight * base * t ** (q - 1))
            worst = max(worst, abs(right - Tq))
    check("integral representations of h and of the Tsallis entropies", worst < 1e-6, "largest error %.1e" % worst)


def gamma(s, k):
    if k < s:
        return 0.0
    return math.comb(k, s) * np.sum(w01 * x01 ** (k - s) * y01 ** (s - 1) / minus_log)


def w_states():
    c = {(n, s): gamma(s, n) - gamma(s, n - 1) for n in (3, 4) for s in range(2, n + 1)}
    expect = {(3, 2): 27 / 16, (3, 3): 4 / 3, (4, 2): 32768 / 19683, (4, 3): 19683 / 16384, (4, 4): 32 / 27}
    worst = max(abs(c[key] - math.log(value)) for key, value in expect.items())
    check("W states of three and four qubits: the weights", worst < 1e-10, "largest error %.1e" % worst)
    one = c[4, 2] / 2 + 3 * c[4, 3] / 4 + c[4, 4]
    two = 2 * c[4, 2] / 3 + c[4, 3] + c[4, 4]
    worst = max(abs(one - h(0.25)), abs(two - math.log(2)))
    check("four-qubit W state: S(A) and S(AB) from the weights", worst < 1e-10, "largest error %.1e" % worst)


def zero_two():
    ln2 = math.log(2)
    for beta in (0.1, 0.5, 0.95):
        t = half_line
        s = 0.5 * (np.sqrt(1 + 4 * t * (t + 1) / beta) - 1)
        front = half_weight * (1 + 2 * t) / (1 + t) * s * (s + 1) / (2 * s + 1)

        def W(x):
            return 4 * np.sum(front / (s + 1 - x) ** 3) - 2 * beta * ln2

        def g(x):
            D = x * (1 - x)
            lam = 0.5 * (1 - math.sqrt(1 - 4 * beta * D))
            return 2 * h(lam) - 2 * beta * D * ln2

        step = 1e-4
        worst = max(abs(-(g(x + step) - 2 * g(x) + g(x - step)) / step ** 2 - W(x) - W(1 - x))
                    for x in (0.1, 0.3, 0.5, 0.8))
        check("a|0> + b|2>, beta = %.2f: -g'' = W(x) + W(1 - x)" % beta, worst < 1e-4, "largest error %.1e" % worst)
        N = 3000
        k = np.arange(N - 1)
        logs = np.log((k + 1) * (k + 2) / 2)[:, None] - np.outer(k + 3, np.log1p(s))
        a = 4 * np.exp(logs) @ front
        a[0] -= 2 * beta * ln2
        check("a|0> + b|2>, beta = %.2f: all coefficients of W positive, W(0) >= 2 beta (1 - ln 2)" % beta,
              a.min() > 0 and a[0] >= 2 * beta * (1 - ln2), "W(0) = %.4f" % a[0])
        sizes = np.arange(2, N + 1)
        c = a / (sizes * (sizes - 1))
        worst = max(abs(np.sum(c * (1 - x ** sizes - (1 - x) ** sizes)) + a[-1] / N - g(x)) for x in (0.1, 0.3, 0.5))
        check("a|0> + b|2>, beta = %.2f: g = sum of c_s (1 - x^s - (1-x)^s)" % beta, worst < 1e-6,
              "largest error %.1e" % worst)


def six_party():
    n, d = 6, 7
    amp = {1: math.sqrt(0.7), 6: math.sqrt(0.3)}
    psi = np.zeros((d,) * n)
    for occ in itertools.product(range(d), repeat=n):
        total = sum(occ)
        if total in amp:
            ways = math.factorial(total) / math.prod(math.factorial(o) for o in occ)
            psi[occ] = amp[total] * math.sqrt(ways) * n ** (-total / 2)
    S = [0.0]
    for m in (1, 2, 3):
        p = np.linalg.svd(psi.reshape(d ** m, d ** (n - m)), compute_uv=False) ** 2
        p = p[p > 1e-18]
        S.append(float(-np.sum(p * np.log(p))))
    value = 4 * S[2] - S[1] - 3 * S[3]
    check("six parties, input sqrt(0.7)|1> + sqrt(0.3)|6>: 4 S2 - S1 - 3 S3 < 0", value < -0.007,
          "S1 %.6f S2 %.6f S3 %.6f value %.6f" % (S[1], S[2], S[3], value))

    def v(s, m):
        return 1 - (math.comb(m, s) + math.comb(n - m, s)) / math.comb(n, s)

    values = [4 * v(s, 2) - v(s, 1) - 3 * v(s, 3) for s in range(2, n + 1)]
    check("six parties: the same combination is >= 0 on every symmetrized GHZ vector", min(values) > -1e-12,
          " ".join("%.4f" % abs(z) for z in values))


def six_party_chi():
    amp = {1: math.sqrt(0.7), 6: math.sqrt(0.3)}

    def chi(x):
        M = np.zeros((7, 7))
        for total, f in amp.items():
            for j in range(total + 1):
                M[j, total - j] = f * math.sqrt(math.comb(total, j) * x ** j * (1 - x) ** (total - j))
        p = np.linalg.svd(M, compute_uv=False) ** 2
        p = p[p > 1e-18]
        return float(-np.sum(p * np.log(p))) / (x * (1 - x))

    values = np.array([chi(x) for x in np.linspace(0.001, 0.999, 999)])
    second = values[2:] - 2 * values[1:-1] + values[:-2]
    check("input sqrt(0.7)|1> + sqrt(0.3)|6>: chi has no negative second difference", second.min() > 0,
          "smallest %.1e" % second.min())


def dicke_convexity():
    M = 12
    smallest = math.inf
    for occupations in ((1, 11), (2, 10), (6, 6), (4, 4, 4), (3, 3, 3, 3)):
        def entropy(m):
            total = math.log(math.comb(M, m))
            for k in occupations:
                for j in range(max(0, m - (M - k)), min(k, m) + 1):
                    total -= math.comb(k, j) * math.comb(M - k, m - j) / math.comb(M, m) * math.log(math.comb(k, j))
            return total

        chi = [entropy(m) / (m * (M - m)) for m in range(1, M)]
        smallest = min(smallest, min(chi[i] - 2 * chi[i + 1] + chi[i + 2] for i in range(len(chi) - 2)))
    check("the five Dicke states of the figure: E(m)/(m(12-m)) is convex", smallest > 0,
          "smallest second difference %.1e" % smallest)


def split(e, X):
    return int(bool(e & X) and bool(e & ~X))


def triple_identity():
    p, q, r, s = 1, 2, 4, 8
    ok = True
    for X in range(32):
        z = [split(p | t, X) for t in (q, r, s)]
        right = split(p | q | r | s, X) - 0.5 * (split(q | r, X) + split(q | s, X) + split(r | s, X))
        ok = ok and abs(z[0] * z[1] * z[2] - right) < 1e-12
    check("z_q z_r z_s = g_pqrs - (g_qr + g_qs + g_rs)/2", ok)


def three_balance():
    O, T = 1, 2 | 4 | 8
    ok = True
    for K in range(2, 64, 2):
        total, J = 0, K
        while J:
            total += (-1) ** (bin(J).count("1") + 1) * split(O | T, J)
            J = (J - 1) & K
        ok = ok and total == int(K & ~T == 0)
    check("I_K of the GHZ vector of O, q, r, s is 1 for K inside {q, r, s} and 0 otherwise", ok)


def toric_superbalance():
    for m in (3, 5, 7):
        _, parties, left, right = toric(m, m)
        worst = 0.0
        for p, r in itertools.combinations(range(parties), 2):
            e = 1 << p | 1 << r
            value = sum(a * split(e, X) for a, X in left) - sum(b * split(e, X) for b, X in right)
            worst = max(worst, abs(value))
        check("toric inequality %d x %d is superbalanced" % (m, m), worst < 1e-9)


def renyi_bounds():
    ok_first, ok_ratio = True, True
    top = 2 * math.log(2) - 1
    for delta in np.linspace(top / 2000, top, 2000):
        al = 1 + delta
        c = math.tan(math.pi * delta / (2 * al)) ** 2
        B8 = math.exp(math.lgamma(8) + math.lgamma(al) - math.lgamma(8 + al))
        B12 = math.exp(math.lgamma(12) + math.lgamma(al) - math.lgamma(12 + al))
        first = math.sin(math.pi * delta) * B8 / (math.pi * 2 ** al)
        ok_first = ok_first and first >= 0.0116 * delta >= c ** 4 / 4
        ok_ratio = ok_ratio and B12 / B8 >= 0.57 >= c ** 2 and c <= 3 * delta ** 2
    check("Renyi series, m = 3: sin(pi d) B(8, a)/(pi 2^a) >= 0.0116 d >= c^4/4", ok_first)
    check("Renyi series: B(2m+6, a)/B(2m+2, a) >= 0.57 >= c^2 and c <= 3 d^2", ok_ratio)


def single_mode():
    xs = np.linspace(0.02, 0.98, 97)
    low = 1.0
    for trial in range(300):
        top = int(rng.integers(2, 7))
        coeff = rng.normal(size=top + 1) + 1j * rng.normal(size=top + 1)
        coeff *= rng.integers(0, 2, top + 1)
        if not np.any(coeff[1:]):
            continue
        coeff /= np.linalg.norm(coeff)
        chi = []
        for x in xs:
            M = np.zeros((top + 1, top + 1), complex)
            for n in range(top + 1):
                for j in range(n + 1):
                    M[j, n - j] += coeff[n] * math.sqrt(math.comb(n, j) * x ** j * (1 - x) ** (n - j))
            p = np.linalg.svd(M, compute_uv=False) ** 2
            p = p[p > 1e-300]
            chi.append(float(-np.sum(p * np.log(p))) / (x * (1 - x)))
        chi = np.array(chi)
        low = min(low, float(np.min(chi[2:] - 2 * chi[1:-1] + chi[:-2])))
    check("300 random single-mode inputs: chi has no negative second difference", low > -1e-10,
          "smallest %.1e" % low)


def two_excitations():
    low = 1.0
    for M in range(4, 201):
        for beta in (0.05, 0.5, 0.95):
            m = np.arange(0, M + 1, dtype=float)
            pairs = M * (M - 1)
            p0 = (M - m) * (M - m - 1) / pairs
            p2 = m * (m - 1) / pairs
            mid = beta * 2 * m * (M - m) / pairs
            trace = 1 - mid
            det = beta ** 2 * p0 * p2
            big = 0.5 * (trace + np.sqrt(np.maximum(trace ** 2 - 4 * det, 0)))
            small = det / big
            S = sum(np.where(z > 0, -z * np.log(np.where(z > 0, z, 1.0)), 0.0) for z in (mid, big, small))
            chi = S[1:-1] / (m[1:-1] * (M - m[1:-1]))
            if len(chi) > 2:
                second = (chi[2:] - 2 * chi[1:-1] + chi[:-2]) / np.abs(chi[1:-1])
                low = min(low, float(second.min()))
    check("a|0...0> + b|D_M^2>, M <= 200: S(m)/(m(M-m)) is convex", low > -1e-10, "smallest relative %.1e" % low)


def nnls(A, b):
    n = A.shape[1]
    x, free = np.zeros(n), np.zeros(n, bool)
    for _ in range(400):
        w = A.T @ (b - A @ x)
        if free.all() or w[~free].max() <= 1e-15:
            break
        free[np.where(~free, w, -np.inf).argmax()] = True
        while True:
            z = np.zeros(n)
            z[free] = np.linalg.lstsq(A[:, free], b, rcond=None)[0]
            if not free.any() or z[free].min() > 0:
                break
            bad = free & (z <= 0)
            step = float((x[bad] / (x[bad] - z[bad])).min())
            x = x + step * (z - x)
            free &= x > 1e-14
        x = z
    return x


def w_renyi_outside():
    """A separating vector, exact on the GHZ side, for the uniform W state of twenty parties."""
    getcontext().prec = 60
    n, order = 20, Fraction(13, 10)
    half = range(1, n // 2 + 1)
    rows = [[1 - Fraction(math.comb(m, s) + math.comb(n - m, s), math.comb(n, s)) for s in range(2, n + 1)]
            for m in half]
    A = np.array([[float(z) for z in row] for row in rows])
    al = float(order)
    b = np.array([math.log((m / n) ** al + (1 - m / n) ** al) / (1 - al) for m in half])
    y = b - A @ nnls(A, b)
    y /= np.abs(y).max()
    Y = [Fraction(int(round(v * 10 ** 9)), 10 ** 9) for v in y]

    def on_ghz():
        return [sum(Y[i] * rows[i][j] for i in range(len(Y))) for j in range(n - 1)]

    worst = max(on_ghz())
    if worst > 0:
        shift = worst / min(sum(row[j] for row in rows) for j in range(n - 1))
        Y = [v - shift for v in Y]
    a = Decimal(order.numerator) / Decimal(order.denominator)

    def renyi(m):
        p = Decimal(m) / Decimal(n)
        return ((p.ln() * a).exp() + ((1 - p).ln() * a).exp()).ln() / (1 - a)

    value = sum(Decimal(v.numerator) / Decimal(v.denominator) * renyi(m) for m, v in zip(half, Y))
    check("uniform W state of 20 parties, Renyi order 13/10: outside the GHZ cone",
          max(on_ghz()) <= 0 and value > Decimal("1e-6"), "separating value %.3e" % float(value))


def cut_entropy(vec, dims, parties):
    """Entropy of the reduced state on the tensor factors listed in parties."""
    rest = [i for i in range(len(dims)) if i not in parties]
    size = int(np.prod([dims[i] for i in parties]))
    m = np.transpose(vec.reshape(dims), list(parties) + rest).reshape(size, -1)
    p = np.linalg.svd(m, compute_uv=False) ** 2
    p = p[p > 1e-15]
    return float(-(p * np.log(p)).sum())


def rank_three_path():
    dims = (3, 2, 2, 2)
    worst = 0.0
    for eps in np.linspace(0, 1, 21):
        v = np.zeros(dims)
        v[0, 0, 0, 1] = v[1, 0, 1, 0] = 1.0
        v[2, 1, 0, 0] = eps
        v = v.ravel() / np.linalg.norm(v)
        S = lambda *m: cut_entropy(v, dims, m)
        value = S(0, 1) + S(0, 2) + S(1, 2) - S(0) - S(1) - S(2) - S(3)
        p = eps ** 2 / (2 + eps ** 2)
        worst = max(worst, abs(value - (h(p) + 2 * (1 - p) * math.log(2) - 2 * h((1 - p) / 2))))
    check("rank-three path: -I3 is h(p) + 2(1-p) ln 2 - 2 h((1-p)/2)", worst < 1e-12, "%.1e" % worst)
    check("rank-three path: the end value is ln(4/3)", abs(value - math.log(4 / 3)) < 1e-12, "%.6f" % value)


def five_region_vacuum():
    v = np.zeros(64)
    v[0] = math.sqrt(0.7)
    for c in itertools.combinations(range(6), 3):
        v[sum(1 << (5 - i) for i in c)] = math.sqrt(0.3 / 20)
    name, left, right = FIVE[6]
    total = 0.0
    for sign, terms in ((1, parse(left)), (-1, parse(right))):
        for coefficient, mask in terms:
            total += sign * coefficient * cut_entropy(v, (2,) * 6, [i for i in range(6) if mask >> i & 1])
    check("vacuum plus three excitations breaks the reversal of the inequality " + name,
          abs(total - 0.029533) < 1e-5, "%.6f" % total)


def heavy_party():
    """Toric inequalities on W states with one party of larger weight."""
    order = {"Renyi 6/5": lambda x: math.log(x ** 1.2 + (1 - x) ** 1.2) / (1 - 1.2),
             "Renyi 8/5": lambda x: math.log(x ** 1.6 + (1 - x) ** 1.6) / (1 - 1.6),
             "Tsallis 5/2": lambda x: (1 - x ** 2.5 - (1 - x) ** 2.5) / 1.5}
    worst = gap = 0.0
    for g in order.values():
        for c in (0.4, 0.7):
            y = (1 - c) / 2
            for m in (7, 401):
                k, d = (m - 1) // 2, y / m
                short = m * ((k + 1) * (g(y) - g(y - d)) + k * (g(y) - g(y + d))) - g(y)
                if m == 7:
                    _, total, left, right = toric(m, m)
                    w = [(1 - c) / (2 * m)] * total
                    w[m] += c
                    value = lambda mask: g(min(1.0, max(0.0, sum(w[r] for r in range(total) if mask >> r & 1))))
                    direct = sum(a * value(s) for a, s in left) - sum(a * value(s) for a, s in right)
                    worst = max(worst, abs(direct - short))
                else:
                    e = 1e-4
                    d1 = (g(y + e) - g(y - e)) / (2 * e)
                    d2 = (g(y + e) - 2 * g(y) + g(y - e)) / e ** 2
                    gap = max(gap, abs(short - (y * d1 - y * y * d2 / 2 - g(y))))
    check("toric inequality with one heavy party: closed form", worst < 1e-12, "%.1e" % worst)
    check("toric inequality with one heavy party: the limit y g' - y^2 g''/2 - g", gap < 1e-5, "%.1e" % gap)


for part in (poisson, geometric, entropy_integrals, w_states, zero_two, six_party, six_party_chi, dicke_convexity, triple_identity,
             three_balance, toric_superbalance, renyi_bounds, single_mode, two_excitations, w_renyi_outside,
             rank_three_path, five_region_vacuum, heavy_party):
    part()
print("%d checks failed" % len(failed))
