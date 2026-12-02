"""CEC 2022 benchmark suite (F1-F12) and two single-basin control functions.

F1-F12 are evaluated by the official CEC 2022 C code (cec2022_official/cec22_test_func.cpp,
from github.com/P-N-Suganthan/2022-SO-BO), compiled unchanged into cec2022_official/cec22.dll
together with the small wrapper in cec2022_official/wrapper.cpp:
    python -m ziglang c++ -shared -O2 -fno-sanitize=undefined -target x86_64-windows-gnu
        -o cec22.dll wrapper.cpp cec22_test_func.cpp
The official code departs from the definitions report in several places (for example F1
weights the linear term by 0.5*i, F3 is Schaffer F7 on the unrotated shifted point, F4's
rounding rule is overwritten before use, F5 uses sin(pi*w + 1), and the composition
functions use their own scalings, with some components unrotated); results computed with it
are comparable with published CEC 2022 results.

Setting the environment variable CEC_IMPL=report selects the earlier NumPy implementation
from the report, described below (used for the first set of runs, kept for reference).

Implemented from the CEC 2022 definitions report (Kumar, Price, Mohamed, Hadi and
Suganthan, 2022) with the official shift, rotation and shuffle data (cec2022_data/,
taken from the official suite as redistributed with the opfunu package).
All functions are vectorized over particles: X has shape (N, D).

Where the report is silent or inconsistent, the conventions of the official CEC C
code are followed and recorded here:
  * every basic function scales its argument by a fixed rate before evaluation
    (rate of its stand-alone CEC 2022 definition where one exists: Rosenbrock 2.048/100,
    expanded Schaffer F6 0.5/100, Rastrigin and Levy 5.12/100; otherwise the CEC 2017
    code's rate: HGBat, HappyCat, Katsuura and expanded Griewank-plus-Rosenbrock 5/100,
    modified Schwefel 1000/100, Griewank 600/100, all others 1);
  * Rosenbrock and expanded Griewank-plus-Rosenbrock add 1, HGBat and HappyCat
    subtract 1, and modified Schwefel adds 420.9687462275036, so each optimum lies at
    zero shifted coordinates;
  * F4 applies the standard non-continuous rule of earlier CEC suites (y = z if
    |z| < 0.5, else round(2z)/2) before Rastrigin, as its name states; Eq. (19) of the
    report writes plain Rastrigin. Levy uses w_i = 1 + z_i/4 so its optimum is at the
    shift vector;
  * hybrid functions rotate the shifted point with the full matrix, shuffle the
    coordinates, then split them with n_i = ceil(p_i D) (Hybrid 2 uses
    p = [0.1, 0.2, 0.2, 0.2, 0.1, 0.2]; the report's list has eight entries for N = 6);
  * composition component i uses shift row i and rotation block i; Composition 2 has
    the three components listed in its definition (the summary table says N = 4).
Errors are reported as F(x) - F(o_1), so f* = 0 for every function. This removes the
small offset of the modified Schwefel component (1.27e-5 per coordinate).
"""
import ctypes
import os
import numpy as np

IMPL = os.environ.get("CEC_IMPL", "official")
OFFICIAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cec2022_official")
_lib = None


def official_eval(X, k, D):
    """Evaluate the official CEC 2022 function k at the rows of X (raw value, bias included)."""
    global _lib
    if _lib is None:
        # cec22.dll on Windows; on Linux (e.g. Colab) build cec22.so as described in the README
        _lib = ctypes.CDLL(os.path.join(OFFICIAL_DIR, "cec22.dll" if os.name == "nt" else "cec22.so"))
        P = ctypes.POINTER(ctypes.c_double)
        _lib.cec22.argtypes = [P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    X = np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64)
    f = np.zeros(X.shape[0])
    cwd = os.getcwd()
    os.chdir(OFFICIAL_DIR)        # the C code reads input_data/... relative to the working directory
    try:
        P = ctypes.POINTER(ctypes.c_double)
        _lib.cec22(X.ctypes.data_as(P), f.ctypes.data_as(P), D, X.shape[0], k)
    finally:
        os.chdir(cwd)
    return f

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "cec2022_data")
CEC = [f"cec22_f{i}" for i in range(1, 13)]
CONTROLS = ["ctl_ellipsoid", "ctl_bentcigar"]
NAMES = {
    "cec22_f1": "F1 Zakharov", "cec22_f2": "F2 Rosenbrock", "cec22_f3": "F3 Expanded Schaffer F6",
    "cec22_f4": "F4 Rastrigin", "cec22_f5": "F5 Levy", "cec22_f6": "F6 Hybrid 1",
    "cec22_f7": "F7 Hybrid 2", "cec22_f8": "F8 Hybrid 3", "cec22_f9": "F9 Composition 1",
    "cec22_f10": "F10 Composition 2", "cec22_f11": "F11 Composition 3", "cec22_f12": "F12 Composition 4",
    "ctl_ellipsoid": "Ellipsoid (control)", "ctl_bentcigar": "Bent Cigar (control)",
}
LB, UB = -100.0, 100.0


# ------------------------------------------------------------------ basic functions
def zakharov(z):
    s = 0.5 * z.sum(-1)
    return (z * z).sum(-1) + s ** 2 + s ** 4


def rosenbrock(z):
    z = z + 1.0
    return (100.0 * (z[:, :-1] ** 2 - z[:, 1:]) ** 2 + (z[:, :-1] - 1.0) ** 2).sum(-1)


def _schaffer_g(x, y):
    r2 = x * x + y * y
    return 0.5 + (np.sin(np.sqrt(r2)) ** 2 - 0.5) / (1.0 + 0.001 * r2) ** 2


def escaffer6(z):
    return _schaffer_g(z, np.roll(z, -1, axis=1)).sum(-1)


def rastrigin(z):
    return (z * z - 10.0 * np.cos(2 * np.pi * z) + 10.0).sum(-1)


def nc_rastrigin(z):
    """Non-continuous Rastrigin (CEC 2005/2014 rule): y = z if |z| < 0.5, else round(2z)/2."""
    y = np.where(np.abs(z) < 0.5, z, np.round(2 * z) / 2)
    return rastrigin(y)


def levy(z):
    w = 1.0 + z / 4.0
    t1 = np.sin(np.pi * w[:, 0]) ** 2
    t2 = ((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2)).sum(-1)
    t3 = (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2)
    return t1 + t2 + t3


def bent_cigar(z):
    return z[:, 0] ** 2 + 1e6 * (z[:, 1:] ** 2).sum(-1)


def hgbat(z):
    z = z - 1.0
    n = z.shape[1]
    r2 = (z * z).sum(-1)
    s = z.sum(-1)
    return np.abs(r2 ** 2 - s ** 2) ** 0.5 + (0.5 * r2 + s) / n + 0.5


def elliptic(z):
    n = z.shape[1]
    c = 1e6 ** (np.arange(n) / max(n - 1, 1))
    return (c * z * z).sum(-1)


def katsuura(z):
    n = z.shape[1]
    i = np.arange(1, n + 1)
    acc = np.zeros_like(z)
    for j in range(1, 33):
        p = 2.0 ** j
        acc += np.abs(p * z - np.round(p * z)) / p
    return 10.0 / n ** 2 * np.prod((1 + i * acc) ** (10.0 / n ** 1.2), axis=-1) - 10.0 / n ** 2


def happycat(z):
    z = z - 1.0
    n = z.shape[1]
    r2 = (z * z).sum(-1)
    s = z.sum(-1)
    return np.abs(r2 - n) ** 0.25 + (0.5 * r2 + s) / n + 0.5


def grie_rosen(z):
    z = z + 1.0
    zn = np.roll(z, -1, axis=1)
    t = 100.0 * (z * z - zn) ** 2 + (z - 1.0) ** 2
    return (t * t / 4000.0 - np.cos(t) + 1.0).sum(-1)


def mod_schwefel(z):
    n = z.shape[1]
    z = z + 420.9687462275036
    g = np.empty_like(z)
    a = np.abs(z) <= 500
    g[a] = z[a] * np.sin(np.sqrt(np.abs(z[a])))
    hi = z > 500
    m = 500 - np.mod(z[hi], 500)
    g[hi] = m * np.sin(np.sqrt(np.abs(m))) - (z[hi] - 500) ** 2 / (10000.0 * n)
    lo = z < -500
    m = np.mod(np.abs(z[lo]), 500) - 500
    g[lo] = m * np.sin(np.sqrt(np.abs(m))) - (z[lo] + 500) ** 2 / (10000.0 * n)
    return 418.9829 * n - g.sum(-1)


def ackley(z):
    n = z.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt((z * z).sum(-1) / n))
            - np.exp(np.cos(2 * np.pi * z).sum(-1) / n) + 20 + np.e)


def discus(z):
    return 1e6 * z[:, 0] ** 2 + (z[:, 1:] ** 2).sum(-1)


def griewank(z):
    i = np.sqrt(np.arange(1, z.shape[1] + 1))
    return (z * z).sum(-1) / 4000.0 - np.prod(np.cos(z / i), axis=-1) + 1.0


def schaffer_f7(z):
    n = z.shape[1]
    s = np.sqrt(z[:, :-1] ** 2 + z[:, 1:] ** 2)
    return ((np.sqrt(s) * (np.sin(50.0 * s ** 0.2) + 1)).sum(-1) / (n - 1)) ** 2


RATE = {zakharov: 1.0, rosenbrock: 2.048 / 100, escaffer6: 0.5 / 100, rastrigin: 5.12 / 100,
        nc_rastrigin: 5.12 / 100,
        levy: 5.12 / 100, bent_cigar: 1.0, hgbat: 5.0 / 100, elliptic: 1.0, katsuura: 5.0 / 100,
        happycat: 5.0 / 100, grie_rosen: 5.0 / 100, mod_schwefel: 1000.0 / 100, ackley: 1.0,
        discus: 1.0, griewank: 600.0 / 100, schaffer_f7: 1.0}


def _load(name):
    return np.loadtxt(os.path.join(DATA, name))


# ------------------------------------------------------------------ problem classes
BASIC = {1: zakharov, 2: rosenbrock, 3: escaffer6, 4: nc_rastrigin, 5: levy}
HYBRID = {6: ([bent_cigar, hgbat, rastrigin], [0.4, 0.4, 0.2]),
          7: ([hgbat, katsuura, ackley, rastrigin, mod_schwefel, schaffer_f7], [0.1, 0.2, 0.2, 0.2, 0.1, 0.2]),
          8: ([katsuura, happycat, grie_rosen, mod_schwefel, ackley], [0.3, 0.2, 0.2, 0.1, 0.2])}
COMP = {9: ([rosenbrock, elliptic, bent_cigar, discus, elliptic], [10, 20, 30, 40, 50],
            [1, 1e-6, 1e-6, 1e-6, 1e-6], [0, 200, 300, 100, 400]),
        10: ([mod_schwefel, rastrigin, hgbat], [20, 10, 10], [1, 1, 1], [0, 200, 100]),
        11: ([escaffer6, mod_schwefel, griewank, rosenbrock, rastrigin], [20, 20, 30, 30, 20],
             [1e-26, 10, 1e-6, 10, 5e-4], [0, 200, 300, 400, 200]),
        12: ([hgbat, rastrigin, mod_schwefel, bent_cigar, elliptic, escaffer6], [10, 20, 30, 40, 50, 60],
             [10, 10, 2.5, 1e-26, 1e-6, 5e-4], [0, 300, 500, 100, 400, 200])}


class CECProblem:
    def __init__(self, name, D):
        self.name, self.D = name, D
        self.lb, self.ub = LB, UB
        k = int(name.split("_f")[1]) if name.startswith("cec22") else None
        self.k = k
        if name.startswith("cec22"):
            sh = _load(f"shift_data_{k}.txt")
            M = _load(f"M_{k}_D{D}.txt")
            if k in COMP:
                self.O = sh[:, :D]
                self.Ms = [M[i * D:(i + 1) * D] for i in range(len(COMP[k][0]))]
                self.xstar = self.O[0].copy()
            else:
                self.o = sh[:D] if sh.ndim == 1 else sh[0, :D]
                self.M = M
                self.xstar = self.o.copy()
            if k in HYBRID:
                self.S = (_load(f"shuffle_data_{k}_D{D}.txt") - 1).astype(int)
                fs, p = HYBRID[k]
                n = [int(np.ceil(pi * D)) for pi in p[:-1]]
                n.append(D - sum(n))
                self.cuts = np.cumsum([0] + n)
        else:
            idx = CONTROLS.index(name)
            rng = np.random.default_rng([20240601, 100 + idx, D])
            self.o = rng.uniform(-80, 80, D)
            q, r = np.linalg.qr(rng.standard_normal((D, D)))
            self.M = q * np.sign(np.diag(r))
            self.xstar = self.o.copy()
        self.offset = 0.0
        self.offset = float(self._raw(self.xstar[None, :])[0])

    def _raw(self, X):
        k = self.k
        if k is not None and IMPL == "official":
            return official_eval(X, k, self.D)
        if self.name == "ctl_ellipsoid":
            return elliptic((X - self.o) @ self.M.T)
        if self.name == "ctl_bentcigar":
            return bent_cigar((X - self.o) @ self.M.T)
        if k in BASIC:
            f = BASIC[k]
            return f(RATE[f] * (X - self.o) @ self.M.T)
        if k in HYBRID:
            Y = ((X - self.o) @ self.M.T)[:, self.S]
            fs, _ = HYBRID[k]
            return sum(f(RATE[f] * Y[:, self.cuts[i]:self.cuts[i + 1]]) for i, f in enumerate(fs))
        fs, sig, lam, bias = COMP[k]
        N = X.shape[0]
        vals = np.empty((N, len(fs)))
        w = np.empty((N, len(fs)))
        for i, f in enumerate(fs):
            d = X - self.O[i]
            vals[:, i] = lam[i] * f(RATE[f] * d @ self.Ms[i].T) + bias[i]
            d2 = (d * d).sum(-1)
            with np.errstate(divide="ignore"):
                w[:, i] = np.exp(-d2 / (2.0 * self.D * sig[i] ** 2)) / np.sqrt(d2)
        inf = ~np.isfinite(w)
        rows = inf.any(axis=1)
        w[rows] = inf[rows].astype(float)
        tot = w.sum(axis=1)
        zero = tot == 0               # far from every optimum: equal weights
        w[zero] = 1.0
        tot[zero] = len(fs)
        return (w * vals).sum(axis=1) / tot

    def __call__(self, X):
        X = np.atleast_2d(X)
        return self._raw(X) - self.offset

    def f1(self, x):
        return float(self(x[None, :])[0])
