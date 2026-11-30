"""Target-distribution and landmark evidence (`evidence-layout-v2`, glob slots 70..82): NumPy reference.

Bit-for-bit mirror (to f32 tolerance) of Rust ``dope_core::evidence::target_dist``. Computed on FIT rows only.
The target ``y`` may be any affine image of the raw target (the engine passes the scaled target), so every
target statistic is invariant to ``y -> a*y + b`` with ``a > 0``.

Slots (regression; 0 and masked for classification except the landmarks):
  70 floor_atom_mass     share of rows at the minimum value (zero mass for a non-negative target)
  71 lattice_flag        1 if the target lives on a lattice (integer counts after an affine map), <=64 levels
  72 dispersion          tanh(ln(var/mean)/3) of the lattice index (counts), or of (y-min)/sd otherwise
  73 skew                tanh(skewness/5)
  74 kurtosis            tanh(excess kurtosis/20)
  75 hill_tail           Hill estimate of the upper-tail index 1/alpha on excesses over the median, /2, in [0,1]
  76 n_modes             local maxima (>= 10% of the peak) of the lattice level counts, or of a [1,4,6,4,1]-smoothed
                         16-bin histogram over q01..q99 otherwise; /8
  77 exposure_flag       some column has >= 20 levels, >= 10% of rows at its maximum and <= 5% at its minimum
  78 log1p_ratio         tanh(ln(A(v)/A(log1p v))/3), A = (q95-q50)/(q50-q05), v = (y-min)/median(positive part)
  79 cardinality         distinct target values / n
  80 lm_1nn              1-NN leave-one-out R2 (regression) or accuracy minus the majority rate (classification)
  81 lm_stump            best depth-1 stump: share of SSE (regression) or Gini (classification) removed
  82 lm_linear           leave-one-out ridge R2 on [1, x] (lambda = 1e-3*m, intercept free); classification:
                         target = majority-class indicator
Landmarks use the first min(n, 512) FIT rows in the canonical (fingerprint) row order.
"""
from __future__ import annotations

import math

import numpy as np

SLOT0 = 70
N_SLOTS = 13
LM_ROWS = 512


def _tanh(v: float) -> float:
    return float(math.tanh(v)) if math.isfinite(v) else 0.0


def _q(sorted_v: np.ndarray, q: float) -> float:
    """Linear-interpolated quantile of an ascending array (numpy 'linear')."""
    n = sorted_v.size
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return float(sorted_v[lo] + (sorted_v[hi] - sorted_v[lo]) * (pos - lo))


def target_stats(y: np.ndarray) -> np.ndarray:
    out = np.zeros(10, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 10:
        return out
    s = np.sort(y)
    lo, hi = float(s[0]), float(s[-1])
    sd = float(np.std(y))
    if not (hi > lo) or sd <= 0:
        out[0] = 1.0
        out[9] = 1.0 / n
        return out
    tol = 1e-9 * (hi - lo)
    out[0] = float(np.mean(y <= lo + tol))
    u = s - lo
    uniq = np.unique(u)
    out[9] = uniq.size / n
    lattice = False
    if uniq.size <= 64:
        gaps = np.diff(uniq)
        h = float(gaps.min())
        if h > tol:
            r = uniq / h
            lattice = bool(np.all(np.abs(r - np.round(r)) <= 1e-4 * np.maximum(1.0, np.abs(r))))
    out[1] = 1.0 if lattice else 0.0
    if lattice:
        c = u / h
        m = float(c.mean())
        disp = float(c.var()) / max(m, 1e-9)
    else:
        v = u / sd
        disp = float(v.var()) / max(float(v.mean()), 1e-9)
    out[2] = _tanh(math.log(max(disp, 1e-12)) / 3.0)
    z = (y - y.mean()) / sd
    out[3] = _tanh(float(np.mean(z ** 3)) / 5.0)
    out[4] = _tanh((float(np.mean(z ** 4)) - 3.0) / 20.0)
    med = _q(s, 0.5)
    e = np.sort(s[s > med + tol] - med)[::-1]
    k = max(10, int(0.05 * n))
    if e.size >= k + 1 and e[k] > 0:
        xi = float(np.mean(np.log(e[:k]))) - math.log(float(e[k]))
        out[5] = min(max(xi, 0.0), 2.0) / 2.0
    q01, q99 = _q(s, 0.01), _q(s, 0.99)
    sm = None
    if lattice:
        sm = np.bincount(np.round(u / h).astype(np.int64)).astype(np.float64)
    elif q99 > q01:
        idx = np.clip(((s - q01) / (q99 - q01) * 16.0).astype(np.int64), 0, 15)
        inside = (s >= q01) & (s <= q99)
        hist = np.bincount(idx[inside], minlength=16).astype(np.float64)
        sm = np.convolve(np.concatenate([[0.0, 0.0], hist, [0.0, 0.0]]), [1.0, 4.0, 6.0, 4.0, 1.0], mode="valid")
    if sm is not None and sm.size:
        peak = float(sm.max())
        modes = 0
        nb = sm.size
        for b in range(nb):
            left = sm[b - 1] if b > 0 else -1.0
            right = sm[b + 1] if b < nb - 1 else -1.0
            if sm[b] >= 0.10 * peak and sm[b] > left and sm[b] >= right and sm[b] > 0:
                modes += 1
        out[6] = min(modes, 8) / 8.0
    pos = u[u > tol]
    if pos.size >= 10:
        v = u / float(np.median(pos))
        def asym(w: np.ndarray) -> float:
            w = np.sort(w)
            a, b, c = _q(w, 0.05), _q(w, 0.5), _q(w, 0.95)
            return (c - b) / max(b - a, 1e-9 * max(c - a, 1e-300))
        a_raw, a_log = asym(v), asym(np.log1p(v))
        if a_raw > 0 and a_log > 0:
            out[8] = _tanh(math.log(a_raw / a_log) / 3.0)
    return out


def exposure_flag(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    for j in range(x.shape[1]):
        c = x[:, j]
        c = c[np.isfinite(c)]
        if c.size < 20:
            continue
        lo, hi = float(c.min()), float(c.max())
        if not hi > lo:
            continue
        tol = 1e-9 * (hi - lo)
        if np.unique(c).size >= 20 and np.mean(c >= hi - tol) >= 0.10 and np.mean(c <= lo + tol) <= 0.05:
            return 1.0
    return 0.0


def landmarks(x: np.ndarray, y: np.ndarray, task_id: int) -> np.ndarray:
    out = np.zeros(3, dtype=np.float64)
    m = min(x.shape[0], LM_ROWS)
    if m < 8 or x.ndim != 2 or x.shape[1] == 0:
        return out
    X = np.nan_to_num(np.asarray(x[:m], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.asarray(y[:m], dtype=np.float64)
    if task_id != 0:
        vals, cnt = np.unique(Y, return_counts=True)
        maj = vals[int(np.argmax(cnt))]
        base = float(cnt.max()) / m
    # 1-NN leave-one-out (squared L2, ties -> lowest index)
    sq = np.sum(X * X, axis=1)
    d = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(d, np.inf)
    nn = np.argmin(d, axis=1)
    if task_id == 0:
        var = float(np.var(Y))
        if var > 0:
            out[0] = min(max(1.0 - float(np.mean((Y - Y[nn]) ** 2)) / var, -1.0), 1.0)
    else:
        out[0] = min(max(float(np.mean(Y == Y[nn])) - base, -1.0), 1.0)
    # depth-1 stump
    def impurity(t: np.ndarray) -> float:
        if t.size == 0:
            return 0.0
        if task_id == 0:
            return float(np.sum((t - t.mean()) ** 2))
        _, c = np.unique(t, return_counts=True)
        p = c / t.size
        return float(t.size * (1.0 - np.sum(p * p)))
    tot = impurity(Y)
    if tot > 0:
        best = 0.0
        for j in range(X.shape[1]):
            c = X[:, j]
            cs = np.sort(c)
            for k in range(1, 16):
                thr = _q(cs, k / 16.0)
                left = c <= thr
                if left.all() or not left.any():
                    continue
                best = max(best, (tot - impurity(Y[left]) - impurity(Y[~left])) / tot)
        out[1] = min(max(best, 0.0), 1.0)
    # leave-one-out ridge R2 on [1, x] (closed-form PRESS; intercept unpenalised)
    t = Y if task_id == 0 else (Y == maj).astype(np.float64)
    vt = float(np.var(t))
    if vt > 0:
        A = np.concatenate([np.ones((m, 1)), X], axis=1)
        q = A.shape[1]
        G = A.T @ A + 1e-3 * m * np.eye(q) + 1e-9 * np.eye(q)
        G[0, 0] -= 1e-3 * m
        Gi = np.linalg.inv(G)
        w = Gi @ (A.T @ t)
        e = t - A @ w
        h = np.einsum("ij,jk,ik->i", A, Gi, A)
        loo = e / np.maximum(1.0 - h, 1e-6)
        out[2] = min(max(1.0 - float(np.mean(loo ** 2)) / vt, -1.0), 1.0)
    return out


def targetdist_landmarks(x: np.ndarray, y: np.ndarray, task_id: int) -> np.ndarray:
    """13 floats for glob[70:83] (FIT rows in canonical order)."""
    out = np.zeros(N_SLOTS, dtype=np.float64)
    if task_id == 0:
        t = target_stats(y)
        out[0:7] = t[0:7]
        out[7] = exposure_flag(x)
        out[8] = t[8]
        out[9] = t[9]
    out[10:13] = landmarks(x, y, task_id)
    return out.astype(np.float32)
