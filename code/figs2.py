"""Further data figures of the paper, written into ../figs as pgfplots code.  Run:  python figs2.py

Each figure is computed here from the formulas of the paper, and the values that the text quotes are
asserted before anything is written.
"""
import itertools
import math
import os
from decimal import Decimal, getcontext

import numpy as np

from inequalities import FIVE, parse

getcontext().prec = 60
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
os.makedirs(OUT, exist_ok=True)

STYLES = ["very thick", "thick, densely dashed", "thick, dotted", "thick, dash dot"]
FONTS = ("tick label style={font=\\scriptsize}, label style={font=\\footnotesize}, "
         "legend style={font=\\scriptsize, draw, fill=white}, legend cell align=left, scaled ticks=false")
HALF = "width=0.49\\textwidth, height=0.36\\textwidth, " + FONTS
WIDE = "width=0.72\\textwidth, height=0.40\\textwidth, " + FONTS


def coords(xs, ys):
    return "".join("(%.5f,%.6f)" % (x, y) for x, y in zip(xs, ys))


def plot(style, xs, ys, legend=None):
    s = "\\addplot[%s] coordinates {%s};\n" % (style, coords(xs, ys))
    if legend:
        s += "\\addlegendentry{%s}\n" % legend
    return s


def axis(options, body, kind="axis"):
    return "\\begin{tikzpicture}\n\\begin{%s}[%s]\n%s\\end{%s}\n\\end{tikzpicture}%%\n" % (kind, options, body, kind)


def save(name, text):
    with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def h(x):
    return 0.0 if x <= 0 or x >= 1 else -x * math.log(x) - (1 - x) * math.log(1 - x)


def small_root(D):
    return 2 * D / (1 + math.sqrt(max(0.0, 1 - 4 * D)))


# ---------------------------------------------------------------- 1. GHZ weights of a path from GHZ to W
def ghz_weights(gamma, n=4):
    """Total weight on hyperedges of each size for the state  phi^{(x)n} - phi'^{(x)n}, |<phi|phi'>|^2 = gamma,
    computed with the representation used in Section 4 of the paper (geometric identity, case I)."""
    k = 1.0 / (4 * (1 - gamma ** (n / 2)) ** 2) if gamma > 0 else 0.25
    theta = gamma ** n
    y = np.arange(-25.0, 40.0, 0.01)
    t = np.exp(y)
    tau = t * (1 + t)
    C = tau + k * (1 + theta)
    rho = 2 * k / (C + np.sqrt(tau * tau + 2 * tau * k * (1 + theta) + (k * (1 - theta)) ** 2))
    kappa = tau * rho / (k * (1 - rho * rho * theta))
    weight = (1 + 2 * t) / (1 + t) * t * 0.01
    out = []
    for s in range(2, n + 1):
        total = 0.0
        for j in range(s + 1):
            q = gamma ** (n - s + j)
            total = total + math.comb(s, j) * (-1) ** j * rho * q / (1 - rho * q)
        out.append(math.comb(n, s) * float((kappa * total * weight).sum()))
    return out


def w_limit_weights(n=4):
    F = lambda x: 1.0 if x >= 1 else x + (1 - x) * math.log(1 - x)
    return [math.comb(n, s) * sum(math.comb(s, j) * (-1) ** j * F((s - j) / n) for j in range(s + 1))
            for s in range(2, n + 1)]


gammas = [0.0] + [round(0.02 * i, 2) for i in range(1, 48)] + [0.96, 0.98]
table = [ghz_weights(g) for g in gammas]
limit = w_limit_weights()
for g, w in zip(gammas, table):
    k = 1.0 / (4 * (1 - g ** 2) ** 2)
    s1 = h(small_root(k * (1 - g) * (1 - g ** 3)))
    assert abs(w[0] / 2 + 3 * w[1] / 4 + w[2] - s1) < 2e-6, (g, w, s1)
    assert abs(2 * w[0] / 3 + w[1] + w[2] - math.log(2)) < 2e-6, (g, w)
assert abs(limit[0] / 2 + 3 * limit[1] / 4 + limit[2] - h(0.25)) < 1e-12
assert max(abs(a - b) for a, b in zip(ghz_weights(0.999), limit)) < 2e-3
body = ""
for style, index, name in zip(STYLES, range(3), ["two parties", "three parties", "four parties"]):
    body += plot(style, gammas + [1.0], [w[index] for w in table] + [limit[index]], name)
save("weights", axis(WIDE + ", xmin=0, xmax=1, ymin=0, ymax=0.75, xlabel={overlap $\\gamma$}, "
                     "ylabel={total coefficient, sets of that size}, legend pos=north east, "
                     "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=1}", body))


# ---------------------------------------------------------------- 2. weights of Dicke states
def dicke_weights(ks):
    M = sum(ks)
    lnfact = [Decimal(0)] * (M + 1)
    for j in range(2, M + 1):
        lnfact[j] = lnfact[j - 1] + Decimal(j).ln()

    def G(m):
        total = -lnfact[m]
        for k in ks:
            for j in range(max(0, m - (M - k)), min(k, m) + 1):
                total += Decimal(math.comb(k, j) * math.comb(M - k, m - j)) / Decimal(math.comb(M, m)) * lnfact[j]
        return total

    g = [G(m) for m in range(M + 1)]
    V = [-(g[m + 2] - 2 * g[m + 1] + g[m]) for m in range(M - 1)]
    W = V[::-1]
    d = []
    row = W
    while row:
        d.append(row[0])
        row = [row[i + 1] - row[i] for i in range(len(row) - 1)]
    c = [d[s - 2] * math.comb(M, s) for s in range(2, M + 1)]
    const = lnfact[M] - sum(lnfact[k] for k in ks)
    for m in range(M + 1):
        E = const + g[m] + g[M - m]
        fit = sum(cs * (1 - Decimal(math.comb(m, s) + math.comb(M - m, s)) / math.comb(M, s))
                  for s, cs in zip(range(2, M + 1), c))
        assert abs(E - fit) < Decimal("1e-40"), (ks, m, E, fit)
    assert min(c) > 0, (ks, c)
    return [float(x) for x in c]


body = ""
marks = ["*", "square*", "triangle*", "o", "x"]
for mark, ks, name in zip(marks, [(1, 11), (2, 10), (6, 6), (4, 4, 4), (3, 3, 3, 3)],
                          ["$(1,11)$", "$(2,10)$", "$(6,6)$", "$(4,4,4)$", "$(3,3,3,3)$"]):
    c = dicke_weights(ks)
    body += plot("mark=%s, mark size=1.7pt, thin" % mark, range(2, 13), c, name)
save("dweights", axis(WIDE + ", xmin=1.5, xmax=12.5, xtick={2,3,4,5,6,7,8,9,10,11,12}, xlabel={$s$}, "
                      "ylabel={$c_s$}, legend columns=2, legend pos=north east", body, "semilogyaxis"))


# ---------------------------------------------------------------- 3. weights of photon-number states
nodes, wts = np.polynomial.legendre.leggauss(600)
u = (nodes + 1) / 2
wu = wts / 2
kappa = 1 + u / np.log1p(-u)


def photon_weights(n, smax):
    out = []
    for s in range(2, smax + 1):
        if s <= n:
            out.append(math.comb(n, s) * float((wu * kappa * u ** (s - 2) * (1 - u) ** (n - s)).sum()))
        else:
            out.append(n / (s * (s - 1)))
    return out


def binomial_entropy(n, x):
    p = [math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(n + 1)]
    return -sum(q * math.log(q) for q in p if q > 0)


assert abs(photon_weights(2, 2)[0] - (1 - math.log(2))) < 1e-7
for n in (1, 2, 5):
    for x in (0.2, 0.5):
        c = photon_weights(n, 4000)
        series = sum(cs * (1 - x ** s - (1 - x) ** s) for s, cs in zip(range(2, 4001), c)) + n / 4000.0
        assert abs(series - binomial_entropy(n, x)) < 3e-6, (n, x, series, binomial_entropy(n, x))
body = ""
for style, mark, n in zip(STYLES, ["*", "square*", "triangle*", "o"], [1, 2, 4, 8]):
    body += plot("%s, mark=%s, mark size=1.5pt" % (style, mark), range(2, 17), photon_weights(n, 16), "$n=%d$" % n)
save("pweights", axis(WIDE + ", xmin=1.5, xmax=16.5, xtick={2,4,6,8,10,12,14,16}, xlabel={$s$}, "
                      "ylabel={$c_s$}, legend columns=2, legend pos=north east", body, "semilogyaxis"))


# ---------------------------------------------------------------- 4. the toric family on the W state
def renyi(a, x):
    if x <= 0 or x >= 1:
        return 0.0
    return h(x) if abs(a - 1) < 1e-12 else math.log(x ** a + (1 - x) ** a) / (1 - a)


def toric_value(a, m):
    return m * m * (renyi(a, 0.5) - renyi(a, 0.5 - 1.0 / (2 * m))) - renyi(a, 0.5)


ms = list(range(3, 42, 2))
body = ""
for style, a, name in zip(STYLES, [1.0, 2 * math.log(2), 1.6, 2.0],
                          ["$\\alpha=1$", "$\\alpha=2\\ln2$", "$\\alpha=1.6$", "$\\alpha=2$"]):
    body += plot(style + ", mark=*, mark size=1.2pt", ms, [toric_value(a, m) for m in ms], name)
    assert abs(toric_value(a, 4001) - (a - 2 * math.log(2)) / 2) < 1e-4
body += plot("thin, gray", [3, 41], [0, 0])
save("toric", axis(WIDE + ", xmin=3, xmax=41, xlabel={$m$}, ylabel={$Q$}, legend columns=2, "
                   "legend style={at={(0.97,0.55)}, anchor=east, font=\\scriptsize}", body))


# ---------------------------------------------------------------- 5. the inequalities on GHZ states
def on_ghz(left, right, e):
    split = lambda m: (m & e) != 0 and (m & e) != e
    return sum(c for c, m in left if split(m)) - sum(c for c, m in right if split(m))


sets = [sum(1 << i for i in c) for size in (4, 5, 6) for c in itertools.combinations(range(6), size)]
panels = []
for index, title in [(2, "inequality \\eqref{eq:cyc}"), (6, "inequality \\eqref{eq:eight}")]:
    left, right = parse(FIVE[index][1]), parse(FIVE[index][2])
    values = [on_ghz(left, right, e) for e in sets]
    assert max(values) <= 0 and min(values) < 0
    for size in (2, 3):
        assert all(on_ghz(left, right, sum(1 << i for i in c)) == 0 for c in itertools.combinations(range(6), size))
    body = "\\addplot[ybar, bar width=2.2pt, fill=black!55, draw=black] coordinates {%s};\n" % coords(
        range(1, len(sets) + 1), values)
    body += "\\draw[densely dashed] (axis cs:15.5,%d) -- (axis cs:15.5,0);\n" % (min(values) - 1)
    body += "\\draw[densely dashed] (axis cs:21.5,%d) -- (axis cs:21.5,0);\n" % (min(values) - 1)
    panels.append(axis(HALF + ", xmin=0, xmax=23, ymin=%d, ymax=0.4, title={%s}, title style={font=\\footnotesize}, "
                       "xlabel={sets of $4$, $5$, $6$ parties}, xtick=\\empty, ylabel={$Q(g_e)$}"
                       % (min(values) - 1, title), body))
save("ghzsign", panels[0] + "\\hfill\n" + panels[1])


# ---------------------------------------------------------------- 6. Taylor coefficients of the Renyi functions
def taylor(a, mmax):
    """coefficients t_m of  F(z)/(1-z),  F = ln 2 - ln P(z)/(a-1)."""
    if abs(a - 1) < 1e-12:
        f = [math.log(2)] + [-1.0 / (2 * j * (2 * j - 1)) for j in range(1, mmax + 1)]
    else:
        p = [1.0]
        binom = 1.0
        for i in range(1, 2 * mmax + 1):
            binom *= (a - i + 1) / i
            if i % 2 == 0:
                p.append(binom)
        L = [0.0] * (mmax + 1)
        for n in range(1, mmax + 1):
            L[n] = p[n] - sum(j * L[j] * p[n - j] for j in range(1, n)) / n
        f = [math.log(2)] + [-L[j] / (a - 1) for j in range(1, mmax + 1)]
    return list(itertools.accumulate(f))


body = ""
for style, mark, a, name in zip(STYLES, ["*", "square*", "triangle*", "o"], [0.5, 1.0, 2 * math.log(2), 1.6],
                                ["$\\alpha=1/2$", "$\\alpha=1$", "$\\alpha=2\\ln2$", "$\\alpha=1.6$"]):
    T = taylor(a, 10)
    body += plot("%s, mark=%s, mark size=1.5pt" % (style, mark), range(11), T, name)
    if a <= 2 * math.log(2) + 1e-12:
        assert min(taylor(a, 40)) > -1e-12, (a, taylor(a, 40))
    else:
        assert T[1] < 0
body += plot("thin, gray", [0, 10], [0, 0])
save("taylor", axis(WIDE + ", xmin=0, xmax=10, ymin=-0.14, ymax=0.75, xtick={0,1,2,3,4,5,6,7,8,9,10}, "
                    "xlabel={$m$}, ylabel={$t_m$}, legend columns=2, legend pos=north east, "
                    "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=1}", body))


# ---------------------------------------------------------------- 7. two squeezed inputs
def gaussian_cut_entropy(V, modes, total):
    idx = list(modes) + [total + i for i in modes]
    block = V[np.ix_(idx, idx)]
    k = len(modes)
    om = np.block([[np.zeros((k, k)), np.eye(k)], [-np.eye(k), np.zeros((k, k))]])
    nu = np.sort(np.abs(np.linalg.eigvals(1j * om @ block)))[::2]
    out = 0.0
    for v in nu:
        v = max(float(v), 0.5)
        out += (v + 0.5) * math.log(v + 0.5) - ((v - 0.5) * math.log(v - 0.5) if v - 0.5 > 1e-13 else 0.0)
    return out


F4 = np.array([[1j ** (a * b) for b in range(4)] for a in range(4)]) / 2
SYM = np.block([[F4.real, -F4.imag], [F4.imag, F4.real]])


def minus_i3_squeezed(r):
    var = np.array([math.exp(-2 * r), math.exp(-2 * r), 1, 1, math.exp(2 * r), math.exp(2 * r), 1, 1]) / 2
    V = SYM @ np.diag(var) @ SYM.T
    S = lambda *m: gaussian_cut_entropy(V, m, 4)
    return S(0, 1) + S(0, 2) + S(1, 2) - S(0) - S(1) - S(2) - S(0, 1, 2)


rs = np.linspace(0, 2.5, 101)
values = [minus_i3_squeezed(r) for r in rs]
assert abs(minus_i3_squeezed(1.0) - 0.218678) < 1e-5 and abs(minus_i3_squeezed(2.0) - 0.410903) < 1e-5
body = plot("very thick", rs, values) + plot("thin, gray", [0, 2.5], [0, 0])
save("squeezed", axis(WIDE + ", height=0.34\\textwidth, xmin=0, xmax=2.5, ymin=-0.03, ymax=0.55, xlabel={$\\xi$}, "
                      "ylabel={$-I_3$}, yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=1}",
                      body))


# ---------------------------------------------------------------- 8. vacuum plus three excitations
def qubit_cut_entropy(vec, mask, n):
    keep = [i for i in range(n) if mask >> i & 1]
    rest = [i for i in range(n) if not mask >> i & 1]
    m = np.transpose(vec.reshape((2,) * n), keep + rest).reshape(2 ** len(keep), -1)
    pr = np.linalg.svd(m, compute_uv=False) ** 2
    pr = pr[pr > 1e-15]
    return float(-(pr * np.log(pr)).sum())


def vacuum_dicke(p):
    v = np.zeros(64)
    v[0] = math.sqrt(1 - p)
    for c in itertools.combinations(range(6), 3):
        v[sum(1 << (5 - i) for i in c)] = math.sqrt(p / 20)
    return v


LEFT8, RIGHT8 = parse(FIVE[6][1]), parse(FIVE[6][2])


def q8(p):
    v = vacuum_dicke(p)
    S = {m: qubit_cut_entropy(v, m, 6) for _, m in LEFT8 + RIGHT8}
    return sum(c * S[m] for c, m in LEFT8) - sum(c * S[m] for c, m in RIGHT8)


ps = np.linspace(0, 1, 101)
values = [q8(p) for p in ps]
assert abs(q8(0.3) - 0.029533) < 1e-5 and q8(1.0) < 0
body = plot("very thick", ps, values) + plot("thin, gray", [0, 1], [0, 0])
body += plot("only marks, mark=*, mark size=1.8pt", [0.3], [q8(0.3)])
save("vacuum", axis(WIDE + ", height=0.34\\textwidth, xmin=0, xmax=1, xlabel={$p$}, ylabel={$Q$}, "
                    "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}", body))
print("figures written to", os.path.normpath(OUT))
