//! Target-distribution and landmark evidence (`evidence-layout-v2`, glob slots 70..=82), FIT rows only.
//!
//! Mirror of `research/levels/v8_targetdist.py` (the NumPy reference; slot semantics are documented there).
//! The engine passes the scaled target, so every target statistic is invariant to `y -> a*y + b`, `a > 0`.
//! Landmarks use the first `min(n, 512)` FIT rows in the canonical (fingerprint) row order; 1-NN, stump and
//! leave-one-out ridge are invariant to the order of those rows.

/// First glob slot of the block.
pub const TD_SLOT0: usize = 70;
/// Number of slots (70..=82).
pub const TD_SLOTS: usize = 13;
/// Rows used by the landmarkers.
pub const LM_ROWS: usize = 512;

fn q_sorted(s: &[f64], q: f64) -> f64 {
    let n = s.len();
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

fn tanh_f(v: f64) -> f64 {
    if v.is_finite() {
        v.tanh()
    } else {
        0.0
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn var(v: &[f64]) -> f64 {
    let m = mean(v);
    v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64
}

/// Slots 70..=76, 78, 79 of a regression target (indices 0..10 of the reference `target_stats`).
pub fn target_stats(y: &[f64]) -> [f64; 10] {
    let mut out = [0.0f64; 10];
    let mut s: Vec<f64> = y.iter().copied().filter(|v| v.is_finite()).collect();
    let n = s.len();
    if n < 10 {
        return out;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (lo, hi) = (s[0], s[n - 1]);
    let sd = var(&s).sqrt();
    if hi <= lo || sd <= 0.0 {
        out[0] = 1.0;
        out[9] = 1.0 / n as f64;
        return out;
    }
    let tol = 1e-9 * (hi - lo);
    out[0] = s.iter().filter(|&&v| v <= lo + tol).count() as f64 / n as f64;
    let u: Vec<f64> = s.iter().map(|v| v - lo).collect();
    let mut uniq = u.clone();
    uniq.dedup();
    out[9] = uniq.len() as f64 / n as f64;
    let mut h = 0.0;
    let mut lattice = false;
    if uniq.len() <= 64 {
        h = uniq
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min);
        if h > tol {
            lattice = uniq.iter().all(|&v| {
                let r = v / h;
                (r - r.round()).abs() <= 1e-4 * r.abs().max(1.0)
            });
        }
    }
    out[1] = if lattice { 1.0 } else { 0.0 };
    let disp = if lattice {
        let c: Vec<f64> = u.iter().map(|v| v / h).collect();
        var(&c) / mean(&c).max(1e-9)
    } else {
        let v: Vec<f64> = u.iter().map(|x| x / sd).collect();
        var(&v) / mean(&v).max(1e-9)
    };
    out[2] = tanh_f(disp.max(1e-12).ln() / 3.0);
    let mu = mean(&s);
    let m3 = s.iter().map(|v| ((v - mu) / sd).powi(3)).sum::<f64>() / n as f64;
    let m4 = s.iter().map(|v| ((v - mu) / sd).powi(4)).sum::<f64>() / n as f64;
    out[3] = tanh_f(m3 / 5.0);
    out[4] = tanh_f((m4 - 3.0) / 20.0);
    let med = q_sorted(&s, 0.5);
    let mut e: Vec<f64> = s
        .iter()
        .filter(|&&v| v > med + tol)
        .map(|v| v - med)
        .collect();
    e.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let k = 10usize.max((0.05 * n as f64) as usize);
    if e.len() > k && e[k] > 0.0 {
        let xi = e[..k].iter().map(|v| v.ln()).sum::<f64>() / k as f64 - e[k].ln();
        out[5] = xi.clamp(0.0, 2.0) / 2.0;
    }
    let (q01, q99) = (q_sorted(&s, 0.01), q_sorted(&s, 0.99));
    let sm: Option<Vec<f64>> = if lattice {
        let lv: Vec<usize> = u.iter().map(|v| (v / h).round() as usize).collect();
        let mut c = vec![0.0f64; lv.iter().max().copied().unwrap_or(0) + 1];
        for l in lv {
            c[l] += 1.0;
        }
        Some(c)
    } else if q99 > q01 {
        let mut hist = [0.0f64; 16];
        for &v in &s {
            if v >= q01 && v <= q99 {
                let b = (((v - q01) / (q99 - q01) * 16.0) as i64).clamp(0, 15) as usize;
                hist[b] += 1.0;
            }
        }
        let k5 = [1.0, 4.0, 6.0, 4.0, 1.0];
        Some(
            (0..16)
                .map(|b| {
                    (0..5)
                        .map(|t| {
                            let i = b as i64 + t as i64 - 2;
                            if (0..16).contains(&i) {
                                k5[t] * hist[i as usize]
                            } else {
                                0.0
                            }
                        })
                        .sum()
                })
                .collect(),
        )
    } else {
        None
    };
    if let Some(sm) = sm {
        if !sm.is_empty() {
            let peak = sm.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let nb = sm.len();
            let mut modes = 0usize;
            for b in 0..nb {
                let left = if b > 0 { sm[b - 1] } else { -1.0 };
                let right = if b + 1 < nb { sm[b + 1] } else { -1.0 };
                if sm[b] >= 0.10 * peak && sm[b] > left && sm[b] >= right && sm[b] > 0.0 {
                    modes += 1;
                }
            }
            out[6] = modes.min(8) as f64 / 8.0;
        }
    }
    let mut pos: Vec<f64> = u.iter().copied().filter(|&v| v > tol).collect();
    if pos.len() >= 10 {
        pos.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let scale = q_sorted(&pos, 0.5);
        let asym = |w: &[f64]| {
            let (a, b, c) = (q_sorted(w, 0.05), q_sorted(w, 0.5), q_sorted(w, 0.95));
            (c - b) / (b - a).max(1e-9 * (c - a).max(1e-300))
        };
        let v: Vec<f64> = u.iter().map(|x| x / scale).collect(); // u is ascending, so v and log1p(v) are too
        let lv: Vec<f64> = v.iter().map(|x| x.ln_1p()).collect();
        let (a_raw, a_log) = (asym(&v), asym(&lv));
        if a_raw > 0.0 && a_log > 0.0 {
            out[8] = tanh_f((a_raw / a_log).ln() / 3.0);
        }
    }
    out
}

/// Slot 77: some column with >= 20 levels, >= 10% of rows at its maximum and <= 5% at its minimum.
pub fn exposure_flag(cols: &[Vec<f32>]) -> f64 {
    for c in cols {
        let mut v: Vec<f64> = c
            .iter()
            .map(|&x| x as f64)
            .filter(|x| x.is_finite())
            .collect();
        if v.len() < 20 {
            continue;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (lo, hi) = (v[0], v[v.len() - 1]);
        if hi <= lo {
            continue;
        }
        let tol = 1e-9 * (hi - lo);
        let mut uq = v.clone();
        uq.dedup();
        let n = v.len() as f64;
        let at_hi = v.iter().filter(|&&x| x >= hi - tol).count() as f64 / n;
        let at_lo = v.iter().filter(|&&x| x <= lo + tol).count() as f64 / n;
        if uq.len() >= 20 && at_hi >= 0.10 && at_lo <= 0.05 {
            return 1.0;
        }
    }
    0.0
}

fn invert(mut a: Vec<f64>, q: usize) -> Option<Vec<f64>> {
    let mut inv = vec![0.0f64; q * q];
    for i in 0..q {
        inv[i * q + i] = 1.0;
    }
    for col in 0..q {
        let piv = (col..q).max_by(|&i, &j| {
            a[i * q + col]
                .abs()
                .partial_cmp(&a[j * q + col].abs())
                .unwrap()
        })?;
        if a[piv * q + col].abs() < 1e-300 {
            return None;
        }
        if piv != col {
            for k in 0..q {
                a.swap(piv * q + k, col * q + k);
                inv.swap(piv * q + k, col * q + k);
            }
        }
        let d = a[col * q + col];
        for k in 0..q {
            a[col * q + k] /= d;
            inv[col * q + k] /= d;
        }
        for r in 0..q {
            if r != col {
                let f = a[r * q + col];
                if f != 0.0 {
                    for k in 0..q {
                        a[r * q + k] -= f * a[col * q + k];
                        inv[r * q + k] -= f * inv[col * q + k];
                    }
                }
            }
        }
    }
    Some(inv)
}

/// Slots 80..=82: 1-NN, depth-1 stump and leave-one-out ridge landmarks. `cols` is column-major `[p][n]`.
pub fn landmarks(cols: &[Vec<f32>], y: &[f64], task_id: u8) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    let p = cols.len();
    let n = y.len();
    let m = n.min(LM_ROWS);
    if m < 8 || p == 0 {
        return out;
    }
    let x: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            cols.iter()
                .map(|c| {
                    let v = c[i] as f64;
                    if v.is_finite() {
                        v
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let yy: Vec<f64> = y[..m].to_vec();
    let reg = task_id == 0;
    let (maj, base) = if reg {
        (0.0, 0.0)
    } else {
        let mut v = yy.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (mut best_v, mut best_c, mut i) = (v[0], 0usize, 0usize);
        while i < m {
            let mut j = i;
            while j < m && v[j] == v[i] {
                j += 1;
            }
            if j - i > best_c {
                best_c = j - i;
                best_v = v[i];
            }
            i = j;
        }
        (best_v, best_c as f64 / m as f64)
    };
    // 1-NN leave-one-out
    let sq: Vec<f64> = x.iter().map(|r| r.iter().map(|v| v * v).sum()).collect();
    let mut nn = vec![0usize; m];
    for i in 0..m {
        let mut best = f64::INFINITY;
        for j in 0..m {
            if j == i {
                continue;
            }
            let dot: f64 = x[i].iter().zip(&x[j]).map(|(a, b)| a * b).sum();
            let d = sq[i] + sq[j] - 2.0 * dot;
            if d < best {
                best = d;
                nn[i] = j;
            }
        }
    }
    if reg {
        let vy = var(&yy);
        if vy > 0.0 {
            let mse = (0..m).map(|i| (yy[i] - yy[nn[i]]).powi(2)).sum::<f64>() / m as f64;
            out[0] = (1.0 - mse / vy).clamp(-1.0, 1.0);
        }
    } else {
        let acc = (0..m).filter(|&i| yy[i] == yy[nn[i]]).count() as f64 / m as f64;
        out[0] = (acc - base).clamp(-1.0, 1.0);
    }
    // depth-1 stump
    let impurity = |t: &[f64]| -> f64 {
        if t.is_empty() {
            return 0.0;
        }
        if reg {
            let mu = mean(t);
            t.iter().map(|v| (v - mu) * (v - mu)).sum()
        } else {
            let mut v = t.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut g = 0.0;
            let mut i = 0usize;
            while i < v.len() {
                let mut j = i;
                while j < v.len() && v[j] == v[i] {
                    j += 1;
                }
                let pk = (j - i) as f64 / v.len() as f64;
                g += pk * pk;
                i = j;
            }
            v.len() as f64 * (1.0 - g)
        }
    };
    let tot = impurity(&yy);
    if tot > 0.0 {
        let mut best = 0.0f64;
        for j in 0..p {
            let c: Vec<f64> = x.iter().map(|r| r[j]).collect();
            let mut cs = c.clone();
            cs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            for k in 1..16 {
                let thr = q_sorted(&cs, k as f64 / 16.0);
                let (mut l, mut r) = (Vec::new(), Vec::new());
                for i in 0..m {
                    if c[i] <= thr {
                        l.push(yy[i]);
                    } else {
                        r.push(yy[i]);
                    }
                }
                if l.is_empty() || r.is_empty() {
                    continue;
                }
                best = best.max((tot - impurity(&l) - impurity(&r)) / tot);
            }
        }
        out[1] = best.clamp(0.0, 1.0);
    }
    // leave-one-out ridge on [1, x]
    let t: Vec<f64> = if reg {
        yy.clone()
    } else {
        yy.iter()
            .map(|&v| if v == maj { 1.0 } else { 0.0 })
            .collect()
    };
    let vt = var(&t);
    if vt > 0.0 {
        let q = p + 1;
        let row =
            |i: usize| -> Vec<f64> { std::iter::once(1.0).chain(x[i].iter().copied()).collect() };
        let a: Vec<Vec<f64>> = (0..m).map(row).collect();
        let lam = 1e-3 * m as f64;
        let mut g = vec![0.0f64; q * q];
        let mut at = vec![0.0f64; q];
        for i in 0..m {
            for r in 0..q {
                at[r] += a[i][r] * t[i];
                for c in 0..q {
                    g[r * q + c] += a[i][r] * a[i][c];
                }
            }
        }
        for d in 0..q {
            g[d * q + d] += 1e-9 + if d == 0 { 0.0 } else { lam };
        }
        if let Some(gi) = invert(g, q) {
            let w: Vec<f64> = (0..q)
                .map(|r| (0..q).map(|c| gi[r * q + c] * at[c]).sum())
                .collect();
            let mut press = 0.0;
            for i in 0..m {
                let pred: f64 = (0..q).map(|r| a[i][r] * w[r]).sum();
                let hii: f64 = (0..q)
                    .map(|r| a[i][r] * (0..q).map(|c| gi[r * q + c] * a[i][c]).sum::<f64>())
                    .sum();
                let e = (t[i] - pred) / (1.0 - hii).max(1e-6);
                press += e * e;
            }
            out[2] = (1.0 - press / m as f64 / vt).clamp(-1.0, 1.0);
        }
    }
    out
}

/// The 13 slots for `glob[70..83]`. `cols` = FIT columns (`x_unit`, canonical row order), `y` = FIT target.
pub fn targetdist_landmarks(cols: &[Vec<f32>], y: &[f64], task_id: u8) -> [f32; TD_SLOTS] {
    let mut out = [0.0f64; TD_SLOTS];
    if task_id == 0 {
        let t = target_stats(y);
        out[..7].copy_from_slice(&t[..7]);
        out[7] = exposure_flag(cols);
        out[8] = t[8];
        out[9] = t[9];
    }
    out[10..13].copy_from_slice(&landmarks(cols, y, task_id));
    out.map(|v| if v.is_finite() { v as f32 } else { 0.0 })
}
