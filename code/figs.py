"""Writes the data figures of the paper into ../figs as pgfplots code.  Run:  python figs.py"""
import itertools
import math
import os

import numpy as np

from inequalities import FIVE, parse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
os.makedirs(OUT, exist_ok=True)


def coords(xs, ys):
    return "".join("(%.4f,%.5f)" % (x, y) for x, y in zip(xs, ys))


def plot(style, xs, ys, legend=None):
    s = "\\addplot[%s] coordinates {%s};\n" % (style, coords(xs, ys))
    if legend:
        s += "\\addlegendentry{%s}\n" % legend
    return s


def axis(options, body):
    return "\\begin{tikzpicture}\n\\begin{axis}[%s]\n%s\\end{axis}\n\\end{tikzpicture}%%\n" % (options, body)


def save(name, text):
    with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


BASE = ("width=0.49\\textwidth, height=0.36\\textwidth, tick label style={font=\\scriptsize}, "
        "label style={font=\\footnotesize}, legend style={font=\\scriptsize, draw, fill=white}, "
        "legend cell align=left, scaled ticks=false")


def h(t):
    t = np.clip(t, 1e-300, 1.0)
    u = np.clip(1 - t, 1e-300, 1.0)
    return -(t * np.log(t) + u * np.log(u))


# 1. the two measures for one pair and their hinge functions
left, right = parse(FIVE[4][1]), parse(FIVE[4][2])
w = [0.28, 0.12, 0.18, 0.07, 0.15, 0.20]       # A B C D E O
p, q, n = 0, 5, 6


def measure(side):
    out = {}
    for c, m in side:
        if ((m >> p) & 1) != ((m >> q) & 1):
            V = m if (m >> q) & 1 else ((1 << n) - 1) ^ m
            v = round(sum(w[r] for r in range(n) if (V >> r) & 1), 10)
            out[v] = out.get(v, 0) + c
    return sorted(out.items())


mu, nu = measure(left), measure(right)
assert abs(sum(c for _, c in mu) - sum(c for _, c in nu)) < 1e-12
assert abs(sum(v * c for v, c in mu) - sum(v * c for v, c in nu)) < 1e-12
body = plot("ycomb, very thick, mark=*, mark size=1.6pt", [v - 0.006 for v, _ in mu], [c for _, c in mu], "left side")
body += plot("ycomb, thick, densely dashed, mark=o, mark size=2pt", [v + 0.006 for v, _ in nu], [c for _, c in nu],
             "right side")
atoms = axis(BASE + ", xmin=0, xmax=1, ymin=0, ymax=5.5, xlabel={$v$}, ylabel={total coefficient}, "
             "legend pos=north east", body)
ts = sorted(set([0.0, 1.0] + [v for v, _ in mu + nu]))
hinge = lambda m, t: sum(c * max(0.0, v - t) for v, c in m)
body = plot("very thick", ts, [hinge(mu, t) for t in ts], "left side")
body += plot("thick, densely dashed", ts, [hinge(nu, t) for t in ts], "right side")
body += plot("thick, dotted", ts, [hinge(nu, t) - hinge(mu, t) for t in ts], "difference")
top = hinge(mu, 0) * 1.08
hinges = axis(BASE + ", xmin=0, xmax=1, ymin=0, ymax=%.2f, xlabel={$t$}, ylabel={$\\sum(v-t)_+$}, "
              "legend pos=north east" % top, body)
save("atoms", atoms + "\\hfill\n" + hinges)

# 2. s(lambda) / (lambda (1 - lambda)) for several entropies
lam = np.linspace(0.05, 0.95, 91)
q_ = lambda a: np.log(lam ** a + (1 - lam) ** a) / (1 - a)
ts_ = lambda a: (1 - lam ** a - (1 - lam) ** a) / (a - 1)
norm = lam * (1 - lam)
body = plot("very thick", lam, h(lam) / norm, "von Neumann")
body += plot("thick, densely dashed", lam, q_(0.5) / norm, "R\\'enyi $1/2$")
body += plot("thick, dotted", lam, ts_(1.5) / norm, "Tsallis $3/2$")
first = axis(BASE + ", xmin=0, xmax=1, ymin=0, ymax=9, xlabel={$\\lambda$}, legend pos=north east", body)
body = plot("very thick", lam, q_(2.0) / norm, "R\\'enyi $2$")
body += plot("thick, densely dashed", lam, ts_(2.5) / norm, "Tsallis $5/2$")
second = axis(BASE + ", xmin=0, xmax=1, ymin=1.4, ymax=3.6, xlabel={$\\lambda$}, legend pos=north east", body)
save("chitilde", first + "\\hfill\n" + second)


# 3. lambda(x) and chi(x) for rank-two states
def lam_of(x, T, frac):
    k = frac * 0.25 / (1 - math.exp(-T / 2)) ** 2
    D = k * (1 - np.exp(-T * x)) * (1 - np.exp(-T * (1 - x)))
    return (1 - np.sqrt(np.clip(1 - 4 * D, 0, 1))) / 2


x = np.concatenate([np.linspace(0, 0.1, 11), np.linspace(0.12, 0.88, 39), np.linspace(0.9, 1, 11)])
cases = [(30, 1.0, "very thick", "$\\eta=30$"), (6, 1.0, "thick, densely dashed", "$\\eta=6$"),
         (0.02, 1.0, "thick, dotted", "$\\eta\\rightarrow0$"), (6, 0.5, "thick, dash dot", "$\\eta=6$, $k$ halved")]
body = "".join(plot(style, x, lam_of(x, T, f), name) for T, f, style, name in cases)
first = axis(BASE + ", xmin=0, xmax=1, ymin=0, ymax=0.9, xlabel={$x$}, ylabel={$\\lambda(x)$}, "
             "legend columns=2, legend pos=north west", body)
x = np.linspace(0.03, 0.97, 95)
body = "".join(plot(style, x, h(lam_of(x, T, f)) / (x * (1 - x)), name) for T, f, style, name in cases)
second = axis(BASE + ", xmin=0, xmax=1, ymin=0, ymax=24, xlabel={$x$}, ylabel={$\\chi(x)$}, "
              "legend columns=2, legend pos=north west", body)
save("rank_two", first + "\\hfill\n" + second)

# 4. cat states: Q against the overlap
body = ""
styles = ["very thick", "thick, densely dashed", "thick, dotted", "thick, dash dot"]
names = ["\\eqref{eq:mmi}", "\\eqref{eq:cyc}", "\\eqref{eq:six}", "\\eqref{eq:eight}"]
for style, name, index in zip(styles, names, [0, 2, 4, 6]):
    L, R = parse(FIVE[index][1]), parse(FIVE[index][2])
    n = 4 if index == 0 else 6
    cs = np.linspace(0, 1, 101)[:-1]
    values = []
    for c in cs:
        a2 = 1 / (2 + 2 * c ** n)

        def S(m, a2=a2, c=c, n=n):
            size = bin(m).count("1")
            D = a2 * a2 * (1 - c ** (2 * size)) * (1 - c ** (2 * (n - size)))
            l = (1 - math.sqrt(max(0.0, 1 - 4 * D))) / 2
            return float(h(np.array(l))) if l > 0 else 0.0

        values.append(sum(k * S(m) for k, m in L) - sum(k * S(m) for k, m in R))
    body += plot(style, list(cs) + [1.0], values + [0.0], name)
save("cat", axis("width=0.72\\textwidth, height=0.42\\textwidth, tick label style={font=\\scriptsize}, "
                 "label style={font=\\footnotesize}, legend style={font=\\scriptsize, draw, fill=white}, "
                 "legend cell align=left, xmin=0, xmax=1, ymin=-1.5, ymax=0.1, xlabel={overlap $c$}, "
                 "ylabel={$Q$}, legend pos=south east", body))


# 5. Dicke states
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
        pr = math.prod(math.comb(k, j) for k, j in zip(ks, js)) / total
        out -= pr * math.log(pr)
    return out


body = ""
marks = ["*", "square*", "triangle*", "o", "x"]
for mark, ks, name in zip(marks, [(1, 11), (2, 10), (6, 6), (4, 4, 4), (3, 3, 3, 3)],
                          ["$(1,11)$", "$(2,10)$", "$(6,6)$", "$(4,4,4)$", "$(3,3,3,3)$"]):
    ms = range(1, 12)
    body += plot("mark=%s, mark size=1.7pt, thin" % mark, ms, [E_dicke(ks, m) / (m * (12 - m)) for m in ms], name)
save("dicke", axis("width=0.72\\textwidth, height=0.42\\textwidth, tick label style={font=\\scriptsize}, "
                   "label style={font=\\footnotesize}, legend style={font=\\scriptsize, draw, fill=white}, "
                   "legend cell align=left, legend columns=2, xmin=0.5, xmax=11.5, ymin=0, ymax=0.17, "
                   "xtick={1,2,3,4,5,6,7,8,9,10,11}, xlabel={$m$}, ylabel={$E(m)/(m(12-m))$}, "
                   "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, "
                   "legend pos=north east", body))


# 6. Dicke states approach the Fock state
def binomial_entropy(k, t):
    pr = np.array([math.comb(k, j) * t ** j * (1 - t) ** (k - j) for j in range(k + 1)])
    pr = pr[pr > 0]
    return float(-(pr * np.log(pr)).sum())


x = np.linspace(0.04, 0.96, 93)
body = plot("very thick", x, [binomial_entropy(3, t) / (t * (1 - t)) for t in x], r"input $|3\rangle$")
for mark, M in zip(["*", "square", "triangle"], [8, 16, 64]):
    ms = [m for m in range(1, M) if 0.04 <= m / M <= 0.96]
    body += plot("only marks, mark=%s, mark size=1.6pt" % mark, [m / M for m in ms],
                 [E_dicke((3, M - 3), m) / ((m / M) * (1 - m / M)) for m in ms], "Dicke, $M=%d$" % M)
save("limit", axis("width=0.72\\textwidth, height=0.42\\textwidth, tick label style={font=\\scriptsize}, "
                   "label style={font=\\footnotesize}, legend style={font=\\scriptsize, draw, fill=white}, "
                   "legend cell align=left, xmin=0, xmax=1, ymin=0, ymax=9, xlabel={$x$, or $m/M$}, "
                   "ylabel={$g(x)/(x(1-x))$}, legend pos=north east", body))

# 7. Fock and Gaussian inputs
x = np.linspace(0.04, 0.96, 93)
body = ""
for style, k in zip(["very thick", "thick, densely dashed", "thick, dotted", "thick, dash dot"], [1, 2, 4, 8]):
    body += plot(style, x, [binomial_entropy(k, t) / (t * (1 - t)) for t in x], "$n=%d$" % k)
first = axis(BASE + ", xmin=0, xmax=1, ymin=0, ymax=18, xlabel={$x$}, ylabel={$\\chi(x)$}, "
             "legend columns=2, legend pos=north east", body)


def gaussian_entropy(r, t):
    nu = math.sqrt(1 + 4 * math.sinh(r) ** 2 * t * (1 - t))
    return (nu + 1) / 2 * math.log((nu + 1) / 2) - (nu - 1) / 2 * math.log((nu - 1) / 2)


body = ""
for style, r in zip(["very thick", "thick, densely dashed", "thick, dotted", "thick, dash dot"], [0.5, 1.0, 1.5, 2.0]):
    body += plot(style, x, [gaussian_entropy(r, t) / (t * (1 - t)) for t in x], "$\\xi=%g$" % r)
second = axis(BASE + ", xmin=0, xmax=1, ymin=0, ymax=36, xlabel={$x$}, ylabel={$\\chi(x)$}, "
              "legend columns=2, legend pos=north east", body)
save("light", first + "\\hfill\n" + second)


# 8. a path from rank two to rank three
def entropy_cut(vec, keep):
    t = vec.reshape(3, 3, 3, 3)
    rest = [i for i in range(4) if i not in keep]
    m = np.transpose(t, list(keep) + rest).reshape(3 ** len(keep), -1)
    pr = np.linalg.svd(m, compute_uv=False) ** 2
    pr = pr[pr > 1e-15]
    return float(-(pr * np.log(pr)).sum())


def minus_i3(vec):
    S = lambda *k: entropy_cut(vec, list(k))
    return S(0, 1) + S(0, 2) + S(1, 2) - S(0) - S(1) - S(2) - S(0, 1, 2)


es = np.linspace(0, 1, 101)
values = []
for e in es:
    v = np.zeros((3, 3, 3, 3))
    v[0, 0, 0, 1] = v[1, 0, 1, 0] = 1
    v[2, 1, 0, 0] = e
    values.append(minus_i3(v.ravel() / np.linalg.norm(v)))
body = plot("very thick", es, values) + plot("thin, gray", [0, 1], [0, 0])
body += "\\node[font=\\scriptsize, anchor=south east] at (axis cs:0.99,%.4f) {$\\ln(4/3)$};\n" % math.log(4 / 3)
body += plot("only marks, mark=*, mark size=1.8pt", [1.0], [math.log(4 / 3)])
save("path", axis("width=0.72\\textwidth, height=0.38\\textwidth, tick label style={font=\\scriptsize}, "
                  "label style={font=\\footnotesize}, xmin=0, xmax=1.04, ymin=%.3f, ymax=0.36, "
                  "xlabel={$\\varepsilon$}, ylabel={$-I_3(A:B:C)$}, "
                  "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}" % (min(values) - 0.05),
                  body))


# 9. -I3 on the four-party W state for other entropies
def s_tsallis(a, t):
    return float(h(np.array(t))) if abs(a - 1) < 1e-9 else (1 - t ** a - (1 - t) ** a) / (a - 1)


def s_renyi(a, t):
    return float(h(np.array(t))) if abs(a - 1) < 1e-9 else math.log(t ** a + (1 - t) ** a) / (1 - a)


def w4(s, a):
    return 3 * s(a, 0.5) - 4 * s(a, 0.25)


qs = np.linspace(0.5, 3.6, 125)
body = plot("very thick", qs, [w4(s_tsallis, a) for a in qs]) + plot("thin, gray", [0.5, 3.6], [0, 0])
first = axis(BASE + ", xmin=0.5, xmax=3.6, xlabel={Tsallis order $q$}, ylabel={$-I_3$}, "
             "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, xtick={1,2,3}", body)
al = np.linspace(0.3, 3.0, 136)
body = plot("very thick", al, [w4(s_renyi, a) for a in al]) + plot("thin, gray", [0.3, 3.0], [0, 0])
body += plot("densely dashed, gray", [2 * math.log(2)] * 2,
             [min(w4(s_renyi, a) for a in al), max(w4(s_renyi, a) for a in al)])
second = axis(BASE + ", xmin=0.3, xmax=3.0, xlabel={R\\'enyi order $\\alpha$}, ylabel={$-I_3$}, "
              "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, xtick={1,2,3}", body)
save("orders", first + "\\hfill\n" + second)
print("figures written to", os.path.normpath(OUT))
for name in sorted(os.listdir(OUT)):
    print(" ", name, os.path.getsize(os.path.join(OUT, name)))
