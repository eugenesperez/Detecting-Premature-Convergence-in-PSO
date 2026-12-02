"""PSO variants.

Every variant is a class with
    __init__(prob, X0, rng, T_nominal)  -- uses the shared initial swarm X0 (N x D), evaluates it
    step(remaining)                     -- one iteration; returns evaluations used (never > remaining)
    min_step_cost                       -- evaluations an iteration needs at least
and exposes X (positions), V (velocities), P/pf (personal bests), g/gf (global best),
and `extending` (set True during the E6 extension: schedules tied to the original
run length keep their final value).
"""
import numpy as np

N_PARTICLES = 50


class Base:
    vmax_rule = "common"   # "common": (ub-lb)/D ; "range02": 0.2*(ub-lb)
    clip_positions = True
    random_init_velocity = False

    def __init__(self, prob, X0, rng, T_nominal):
        self.prob, self.rng, self.T = prob, rng, T_nominal
        self.N, self.D = X0.shape
        self.lb, self.ub = prob.lb, prob.ub
        rngw = prob.ub - prob.lb
        self.vmax = rngw / self.D if self.vmax_rule == "common" else 0.2 * rngw
        self.X = X0.copy()
        if self.random_init_velocity:
            self.V = rng.uniform(-self.vmax, self.vmax, X0.shape)
        else:
            self.V = np.zeros_like(X0)
        f = prob(self.X)
        self.P, self.pf = self.X.copy(), f.copy()
        self._update_g()
        self.it = 0            # completed iterations
        self.extending = False
        self.min_step_cost = self.N
        self.events = []       # (iteration, label) of interventions, if any

    def _update_g(self):
        k = int(np.argmin(self.pf))
        self.gidx = k
        self.g, self.gf = self.P[k].copy(), float(self.pf[k])

    def _eval_and_update(self, feasible_only=False):
        f = self.prob(self.X)
        better = f < self.pf
        if feasible_only:
            inside = np.all((self.X >= self.lb) & (self.X <= self.ub), axis=1)
            better &= inside
        self.P[better] = self.X[better]
        self.pf[better] = f[better]
        self._update_g()
        return f, better

    def frac(self):
        """Progress through the nominal run in [0, 1]; frozen at 1 during extension."""
        if self.extending:
            return 1.0
        return min(1.0, (self.it) / max(1, self.T - 1))


class FPB(Base):
    """Global-best PSO, fixed parameters (Eberhart & Shi, 2000)."""
    w, c1, c2 = 0.729, 1.49445, 1.49445

    def inertia(self):
        return self.w

    def post_velocity(self):
        pass

    def step(self, remaining):
        N, D = self.N, self.D
        r1 = self.rng.random((N, D))
        r2 = self.rng.random((N, D))
        self.V = (self.inertia() * self.V + self.c1 * r1 * (self.P - self.X)
                  + self.c2 * r2 * (self.g - self.X))
        np.clip(self.V, -self.vmax, self.vmax, out=self.V)
        self.post_velocity()
        self.X = self.X + self.V
        np.clip(self.X, self.lb, self.ub, out=self.X)
        self._eval_and_update()
        self.it += 1
        return N


class LDIW(FPB):
    """Linearly decreasing inertia weight 0.9 -> 0.4, c1 = c2 = 2.0."""
    c1 = c2 = 2.0

    def inertia(self):
        return 0.9 - 0.5 * self.frac()


class ForcedMoves(FPB):
    """FPB with forced moves (Bassimir et al., 2020): in every dimension d where the
    swarm potential sum_i(|v_id| + |g_d - x_id|) is below delta, all particles get a
    velocity drawn from U(-delta, delta)."""
    delta = 1e-7

    def post_velocity(self):
        pot = np.sum(np.abs(self.V) + np.abs(self.g - self.X), axis=0)
        low = pot < self.delta
        if np.any(low):
            k = int(low.sum())
            self.V[:, low] = self.rng.uniform(-self.delta, self.delta, (self.N, k))
            self.events.append((self.it + 1, "forced_move"))


class CLPSO(Base):
    """Comprehensive learning PSO (Liang et al., 2006).
    w 0.9 -> 0.4, c = 1.49445, refreshing gap m = 7, Pc_i schedule of the source,
    Vmax = 0.2 * range, random initial velocities, no position clipping: personal
    bests are updated only for particles inside the box (source's boundary handling)."""
    vmax_rule = "range02"
    clip_positions = False
    random_init_velocity = True
    c = 1.49445
    m = 7

    def __init__(self, prob, X0, rng, T_nominal):
        super().__init__(prob, X0, rng, T_nominal)
        N = self.N
        i = np.arange(N)
        self.Pc = 0.05 + 0.45 * (np.exp(10 * i / (N - 1)) - 1) / (np.exp(10) - 1)
        self.flag = np.zeros(N, dtype=int)
        self.exemplar = np.zeros((N, self.D), dtype=int)
        for k in range(N):
            self._assign(k)

    def _assign(self, k):
        N, D, rng = self.N, self.D, self.rng
        ex = np.full(D, k)
        learn = rng.random(D) < self.Pc[k]
        if np.any(learn):
            others = np.array([j for j in range(N) if j != k])
            a = rng.choice(others, learn.sum())
            b = rng.choice(others, learn.sum())
            ex[learn] = np.where(self.pf[a] < self.pf[b], a, b)
        if np.all(ex == k):
            d = rng.integers(D)
            ex[d] = rng.choice([j for j in range(N) if j != k])
        self.exemplar[k] = ex
        self.flag[k] = 0

    def step(self, remaining):
        N, D = self.N, self.D
        for k in np.where(self.flag >= self.m)[0]:
            self._assign(k)
        w = 0.9 - 0.5 * self.frac()
        Pex = self.P[self.exemplar, np.arange(D)[None, :]]
        r = self.rng.random((N, D))
        self.V = w * self.V + self.c * r * (Pex - self.X)
        np.clip(self.V, -self.vmax, self.vmax, out=self.V)
        self.X = self.X + self.V
        _, better = self._eval_and_update(feasible_only=True)
        self.flag[better] = 0
        self.flag[~better] += 1
        self.it += 1
        return N


class APSO(Base):
    """Adaptive PSO (Zhan et al., 2009): evolutionary factor, fuzzy state
    classification (S1 exploration, S2 exploitation, S3 convergence, S4 jumping out),
    adaptive w, c1, c2, and elitist learning in S3 (one extra evaluation).
    Vmax = 0.2 * range as in the source."""
    vmax_rule = "range02"

    def __init__(self, prob, X0, rng, T_nominal):
        super().__init__(prob, X0, rng, T_nominal)
        self.c1 = self.c2 = 2.0
        self.w = 0.9
        self.state = 1

    @staticmethod
    def _mu(f):
        def tri(x, pts):
            return np.interp(x, [p[0] for p in pts], [p[1] for p in pts])
        s1 = tri(f, [(0, 0), (0.4, 0), (0.6, 1), (0.7, 1), (0.8, 0), (1, 0)])
        s2 = tri(f, [(0, 0), (0.2, 0), (0.3, 1), (0.4, 1), (0.6, 0), (1, 0)])
        s3 = tri(f, [(0, 1), (0.1, 1), (0.3, 0), (1, 0)])
        s4 = tri(f, [(0, 0), (0.7, 0), (0.9, 1), (1, 1)])
        return {1: s1, 2: s2, 3: s3, 4: s4}

    def _classify(self, f):
        mu = self._mu(f)
        cand = [s for s in (1, 2, 3, 4) if mu[s] > 0]
        if len(cand) == 1:
            return cand[0]
        # rule base S1 -> S2 -> S3 -> S4 -> S1: keep the current state if it is a
        # candidate, otherwise move to the next state in the sequence if it is one.
        if self.state in cand:
            return self.state
        nxt = self.state % 4 + 1
        if nxt in cand:
            return nxt
        return max(cand, key=lambda s: mu[s])

    def step(self, remaining):
        N, D, rng = self.N, self.D, self.rng
        # evolutionary factor
        diff = self.X[:, None, :] - self.X[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2))
        d = dist.sum(axis=1) / (N - 1)
        dg = d[self.gidx]
        dmin, dmax = d.min(), d.max()
        f = 0.0 if dmax - dmin <= 0 else float((dg - dmin) / (dmax - dmin))
        self.state = self._classify(f)
        self.w = 1.0 / (1.0 + 1.5 * np.exp(-2.6 * f))
        delta = rng.uniform(0.05, 0.1)
        s = self.state
        if s == 1:
            self.c1 += delta; self.c2 -= delta
        elif s == 2:
            self.c1 += 0.5 * delta; self.c2 -= 0.5 * delta
        elif s == 3:
            self.c1 += 0.5 * delta; self.c2 += 0.5 * delta
        else:
            self.c1 -= delta; self.c2 += delta
        self.c1 = float(np.clip(self.c1, 1.5, 2.5))
        self.c2 = float(np.clip(self.c2, 1.5, 2.5))
        if self.c1 + self.c2 > 4.0:
            tot = self.c1 + self.c2
            self.c1, self.c2 = 4.0 * self.c1 / tot, 4.0 * self.c2 / tot
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        self.V = (self.w * self.V + self.c1 * r1 * (self.P - self.X)
                  + self.c2 * r2 * (self.g - self.X))
        np.clip(self.V, -self.vmax, self.vmax, out=self.V)
        self.X = self.X + self.V
        np.clip(self.X, self.lb, self.ub, out=self.X)
        self._eval_and_update()
        used = N
        # elitist learning strategy in the convergence state
        if s == 3 and remaining - used >= 1:
            sigma = 1.0 - 0.9 * self.frac()
            Pn = self.g.copy()
            dd = rng.integers(D)
            Pn[dd] += (self.ub - self.lb) * rng.normal(0.0, sigma)
            Pn[dd] = min(max(Pn[dd], self.lb), self.ub)
            fn = self.prob.f1(Pn)
            used += 1
            if fn < self.gf:
                self.P[self.gidx] = Pn
                self.pf[self.gidx] = fn
            else:
                worst = int(np.argmax(self.pf))
                self.X[worst] = Pn
                self.P[worst] = Pn
                self.pf[worst] = fn
            self._update_g()
            self.events.append((self.it + 1, "els"))
        self.it += 1
        return used


def _reflect(X, lb, ub):
    """Reflect positions back into [lb, ub] (single reflection, then clip)."""
    X = np.where(X < lb, 2 * lb - X, X)
    X = np.where(X > ub, 2 * ub - X, X)
    return np.clip(X, lb, ub)


class AMSPSO(Base):
    """Adaptive multi-strategy PSO (Khriss et al., 2026, Sect. 3.3).
    Per-particle improvement over tau = 5 iterations; the bottom, middle and top
    thirds of improvements get S1 (w = 0.9, social attractor = random pbest from the
    top 30%), S3 (w = 0.7) and S2 (w = 0.4); all particles get S1 when the mean
    pairwise distance D(t) < Dmin. c1 = c2 = 2.0, |v| <= 0.2 range, reflection at
    bounds. Particles whose pbest has not improved for 10 iterations move by elite
    learning x + beta (e_j - x) + N(0, sigma^2), e_j from the best ceil(0.2N) pbests,
    beta ~ U(0.5, 1). If D(t) < Dmin = 0.1 * box diagonal, the worst 20% particles
    are resampled uniformly (their pbest restarts at the new point).
    Assumptions: Gaussian sigma = 0.1 * range per dimension with epsilon = 1;
    ties in the improvement ranking are broken at random."""
    vmax_rule = "range02"
    tau, tau_s = 5, 10
    c1 = c2 = 2.0

    def __init__(self, prob, X0, rng, T_nominal):
        super().__init__(prob, X0, rng, T_nominal)
        self.pf_hist = [self.pf.copy()]
        self.stall = np.zeros(self.N, dtype=int)
        diag = (self.ub - self.lb) * np.sqrt(self.D)
        self.Dmin = 0.1 * diag

    def step(self, remaining):
        N, D, rng = self.N, self.D, self.rng
        diff = self.X[:, None, :] - self.X[None, :, :]
        Dt = float(np.sqrt(np.sum(diff * diff, axis=2)).sum() / (N * (N - 1)))
        past = self.pf_hist[0]
        imp = past - self.pf                       # >= 0, improvement over tau iterations
        order = np.lexsort((rng.random(N), imp))   # ascending improvement
        strat = np.empty(N, dtype=int)
        third = N // 3
        strat[order[:third]] = 1
        strat[order[third:N - third]] = 3
        strat[order[N - third:]] = 2
        if Dt < self.Dmin:
            strat[:] = 1
        w = np.where(strat == 1, 0.9, np.where(strat == 2, 0.4, 0.7))[:, None]
        top = np.argsort(self.pf)[:max(1, int(np.ceil(0.3 * N)))]
        G = np.repeat(self.g[None, :], N, axis=0)
        s1 = np.where(strat == 1)[0]
        if len(s1):
            G[s1] = self.P[rng.choice(top, len(s1))]
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        Vn = w * self.V + self.c1 * r1 * (self.P - self.X) + self.c2 * r2 * (G - self.X)
        np.clip(Vn, -self.vmax, self.vmax, out=Vn)
        Xn = self.X + Vn
        # elite learning for stagnated particles
        stag = np.where(self.stall >= self.tau_s)[0]
        if len(stag):
            elite = np.argsort(self.pf)[:int(np.ceil(0.2 * N))]
            ej = self.P[rng.choice(elite, len(stag))]
            beta = rng.uniform(0.5, 1.0, (len(stag), 1))
            sigma = 0.1 * (self.ub - self.lb)
            Xn[stag] = (self.X[stag] + beta * (ej - self.X[stag])
                        + rng.normal(0.0, sigma, (len(stag), D)))
            self.stall[stag] = 0
        self.V = Vn
        self.X = _reflect(Xn, self.lb, self.ub)
        resampled = np.array([], dtype=int)
        if Dt < self.Dmin:
            k = int(np.ceil(0.2 * N))
            resampled = np.argsort(self.pf)[::-1][:k]
            resampled = resampled[resampled != self.gidx]
            self.X[resampled] = rng.uniform(self.lb, self.ub, (len(resampled), D))
            self.V[resampled] = 0.0
            self.events.append((self.it + 1, "reinit"))
        f = self.prob(self.X)
        better = f < self.pf
        better[resampled] = True                  # resampled particles restart their pbest
        self.P[better] = self.X[better]
        self.pf[better] = f[better]
        self._update_g()
        improved = better.copy()
        improved[resampled] = False
        self.stall[improved] = 0
        self.stall[~improved] += 1
        self.stall[resampled] = 0
        self.pf_hist.append(self.pf.copy())
        if len(self.pf_hist) > self.tau:
            self.pf_hist.pop(0)
        self.it += 1
        return N


class FAIWPSO(Base):
    """Fitness-based two-roles adaptive inertia weight PSO (Guan et al., 2026).
    Elite/ordinary split K = ceil(N*Lmax - N*(Lmax-Lmin)*t/T), Lmax 0.6, Lmin 0.4;
    elites learn from pbest and the best pbest of a randomly re-formed subgroup of 3
    (Eq. 9) and get non-uniform mutation with pm = 0.1 - 0.08 t/T, b = 4 (Eqs. 10-12);
    ordinary particles learn from the fitness-weighted centre O of elite pbests and
    the best current position (Eqs. 13-16); w_i from Eq. 17; c1 = 2.5 - 2 t/T,
    c2 = 0.5 + 2 t/T (Eq. 18); if gbest has not improved for 5 iterations, GD
    dimensions of gbest (10% -> 20% of D) get Gaussian mutation, one evaluation per
    mutated dimension. The chaotic initialization is replaced by the matched swarm.
    Assumptions: Gaussian mutation sigma = 0.1 * range; Eq. 12 is applied as
    x - N (x - LB) (standard non-uniform mutation); velocities clipped to the
    common Vmax; positions clipped."""
    Lmax, Lmin, p, b = 0.6, 0.4, 0.08, 4

    def __init__(self, prob, X0, rng, T_nominal):
        super().__init__(prob, X0, rng, T_nominal)
        self.fcur = self.pf.copy()
        self.flag = 0

    def step(self, remaining):
        N, D, rng = self.N, self.D, self.rng
        fr = self.frac()
        f = self.fcur
        nf = (f - f.min()) / (f.max() - f.min() + 1e-6)
        order = np.argsort(f)
        K = int(np.ceil(N * self.Lmax - N * (self.Lmax - self.Lmin) * fr))
        K = min(max(K, 1), N)
        elite, ordinary = order[:K], order[K:]
        w = ((0.756 * np.exp(-fr) + 0.144) / (1 + 0.1 * np.exp(2.6 * nf)))[:, None]
        c1, c2 = 2.5 - 2 * fr, 0.5 + 2 * fr
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        Vn = w * self.V
        # elites: random subgroups of 3, lbest = best pbest in the subgroup
        perm = rng.permutation(elite)
        lbest = np.empty((N, D))
        for s in range(0, len(perm), 3):
            grp = perm[s:s + 3]
            lb_i = grp[np.argmin(self.pf[grp])]
            lbest[grp] = self.P[lb_i]
        e = elite
        Vn[e] += c1 * r1[e] * (self.P[e] - self.X[e]) + c2 * r2[e] * (lbest[e] - self.X[e])
        if len(ordinary):
            score = 1.0 - nf[elite]
            wts = score / score.sum() if score.sum() > 0 else np.full(K, 1.0 / K)
            O = wts @ self.P[elite]
            fdb = self.X[order[0]]
            o = ordinary
            Vn[o] += c1 * r1[o] * (O - self.X[o]) + c2 * r2[o] * (fdb - self.X[o])
        np.clip(Vn, -self.vmax, self.vmax, out=Vn)
        self.V = Vn
        Xn = self.X + Vn
        # non-uniform mutation of elites
        pm = 0.1 - self.p * fr
        mut = elite[rng.random(K) < pm]
        if len(mut):
            amp = (1 - fr) ** self.b
            R = rng.random((len(mut), D))
            up = rng.random(len(mut)) < 0.5
            xm = Xn[mut]
            xm = np.where(up[:, None], xm + R * (self.ub - xm) * amp, xm - R * (xm - self.lb) * amp)
            Xn[mut] = xm
        self.X = np.clip(Xn, self.lb, self.ub)
        old_g = self.gf
        fnew, _ = self._eval_and_update()
        self.fcur = fnew
        used = N
        if self.gf < old_g:
            self.flag = 0
        else:
            self.flag += 1
        if self.flag >= 5:
            GD = max(1, int(round(D * (0.1 + 0.1 * fr))))
            GD = min(GD, remaining - used)
            if GD > 0:
                dims = rng.choice(D, GD, replace=False)
                sigma = 0.1 * (self.ub - self.lb)
                for d in dims:
                    cand = self.g.copy()
                    cand[d] = min(max(cand[d] + rng.normal(0.0, sigma), self.lb), self.ub)
                    fc = self.prob.f1(cand)
                    used += 1
                    if fc < self.gf:
                        self.P[self.gidx] = cand
                        self.pf[self.gidx] = fc
                        self._update_g()
                self.events.append((self.it + 1, "gauss_mut"))
            self.flag = 0
        self.it += 1
        return used


class ELPSOC(Base):
    """ELPSO with clustering-based dimension-wise diversity control (Hayashida et
    al., 2025). Parameters from the source's Table 3: w = 0.7, c1 = c2 = 1.5,
    nc = 4 clusters, stage thresholds h1 = 1, s1 = 2, DE factor F = 1.2; mutation
    of the leader starts after 50 iterations without gbest improvement (Sect. 4.1).
    Leader mutation stages: (1) Gaussian and Cauchy, (2) dimension-wise and global
    opposition, (3) DE; the stage advances after h1 and s1 failed rounds; a
    candidate that beats gbest replaces the worst particle and becomes gbest.
    Dimension-wise control (Eqs. 14-21): Condition A = relative gbest change
    between consecutive iterations < 0.001; if A and var of per-dimension mean |v|
    > 1e-4, dimensions are clustered on (mean, var) of |v| (standardized Euclidean,
    complete linkage, nc clusters), ranked, and the top nc/2 clusters with
    rho_l < rho_th get their velocities re-drawn from U(lb, ub); if A and var <= 1e-4,
    velocities in all dimensions are re-drawn.
    Assumptions (not given in the source): sigma0 = gamma0 = 0.1 * range,
    rho_th = 0.5, re-drawn velocities clipped to the common Vmax, initial velocities
    U(-Vmax, Vmax), dimension-wise opposition uses the dimensions of the latest
    selected clusters (or a random half when none)."""
    w, c1, c2 = 0.7, 1.5, 1.5
    nc, h1, s1, F = 4, 1, 2, 1.2
    stag_th = 50
    rho_th = 0.5
    random_init_velocity = True

    def __init__(self, prob, X0, rng, T_nominal):
        super().__init__(prob, X0, rng, T_nominal)
        self.gstall = 0
        self.failed_rounds = 0
        self.prev_gf = self.gf
        self.sel_dims = None

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def _leader_mutation(self, budget):
        rng, D = self.rng, self.D
        rngw = self.ub - self.lb
        fr = self.frac()
        g = self.g
        if self.failed_rounds < self.h1:
            sig = 0.1 * rngw * (1 - fr)
            cands = [g + rng.normal(0, max(sig, 1e-12), D),
                     g + max(sig, 1e-12) * rng.standard_cauchy(D)]
        elif self.failed_rounds < self.s1:
            dims = self.sel_dims if self.sel_dims is not None and len(self.sel_dims) else \
                rng.choice(D, max(1, D // 2), replace=False)
            c = g.copy()
            c[dims] = self.lb + self.ub - g[dims]
            cands = [c, self.lb + self.ub - g]
        else:
            r, s, t = rng.choice(self.N, 3, replace=False)
            cands = [self.X[r] + self.F * (self.X[s] - self.X[t])]
        cands = [self._clip(c) for c in cands][:budget]
        used, success = 0, False
        for c in cands:
            fc = self.prob.f1(c)
            used += 1
            if fc < self.gf:
                worst = int(np.argmax(self.pf))
                self.X[worst] = c
                self.P[worst] = c
                self.pf[worst] = fc
                self._update_g()
                success = True
        self.failed_rounds = 0 if success else self.failed_rounds + 1
        if success:
            self.gstall = 0
        self.events.append((self.it + 1, "leader_mutation"))
        return used

    def _dimension_control(self):
        from scipy.cluster.hierarchy import linkage, fcluster
        rng, D, N = self.rng, self.D, self.N
        A = abs(self.prev_gf - self.gf) / max(abs(self.prev_gf), 1e-12) < 0.001
        if not A:
            return
        absV = np.abs(self.V)
        mu = absV.mean(axis=0)
        var = absV.var(axis=0)
        if np.var(mu) > 1e-4 and D >= self.nc:
            feats = np.column_stack([mu, var])
            Z = linkage(feats, method="complete", metric="seuclidean")
            lab = fcluster(Z, self.nc, criterion="maxclust")
            labels = np.unique(lab)
            am = np.array([mu[lab == l].mean() for l in labels])
            av = np.array([var[lab == l].mean() for l in labels])
            rank = np.argsort(np.argsort(am)) + np.argsort(np.argsort(av))
            top = labels[np.argsort(rank, kind="stable")[:max(1, self.nc // 2)]]
            mean_all = mu.mean()
            dims = []
            for l in top:
                rho = mu[lab == l].mean() / mean_all if mean_all > 0 else 0.0
                if rho < self.rho_th:
                    dims.extend(np.where(lab == l)[0].tolist())
            if dims:
                dims = np.array(dims)
                self.sel_dims = dims
                self.V[:, dims] = rng.uniform(self.lb, self.ub, (N, len(dims)))
                self.events.append((self.it + 1, "cluster_reinit"))
        else:
            self.V = rng.uniform(self.lb, self.ub, (N, D))
            self.events.append((self.it + 1, "full_reinit"))
        np.clip(self.V, -self.vmax, self.vmax, out=self.V)

    def step(self, remaining):
        N, D, rng = self.N, self.D, self.rng
        used = 0
        if self.gstall >= self.stag_th and remaining - N >= 1:
            used += self._leader_mutation(remaining - N)
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        self.V = (self.w * self.V + self.c1 * r1 * (self.P - self.X)
                  + self.c2 * r2 * (self.g - self.X))
        np.clip(self.V, -self.vmax, self.vmax, out=self.V)
        self._dimension_control()
        self.X = self._clip(self.X + self.V)
        self.prev_gf = self.gf
        old = self.gf
        self._eval_and_update()
        used += N
        self.gstall = 0 if self.gf < old else self.gstall + 1
        self.it += 1
        return used


class LDIWc(LDIW):
    """Control for the FPB-LDIW comparison: LDIW's inertia schedule 0.9 -> 0.4 with FPB's
    c1 = c2 = 1.49445. FPB vs LDIW-c1.49 differ only in inertia; LDIW-c1.49 vs LDIW only in c."""
    c1 = c2 = 1.49445


VARIANTS = {
    "FPB": FPB,
    "LDIW": LDIW,
    "CLPSO": CLPSO,
    "APSO": APSO,
    "ForcedMoves": ForcedMoves,
    "AMS-PSO": AMSPSO,
    "FAIWPSO": FAIWPSO,
    "ELPSO-C": ELPSOC,
    "LDIW-c1.49": LDIWc,    # control setting of Section 5.7 (not one of the eight variants)
}
# Index of each setting's random stream (rng seed [seed, function index, D, 1000 + index]).
# These are the indices used for the published runs; keep them fixed so the runs can be reproduced.
STREAM_INDEX = {"FPB": 0, "LDIW": 1, "CLPSO": 2, "APSO": 3, "ForcedMoves": 4, "AMS-PSO": 5, "FAIWPSO": 6,
                "ELPSO-C": 7, "LDIW-c1.49": 41}
VARIANT_ORDER = ["FPB", "LDIW", "CLPSO", "APSO", "ForcedMoves", "AMS-PSO", "FAIWPSO", "ELPSO-C"]
