//! Mean-preserving regression target families for `DSE8` (`TAG_FAMILY`, 7 B on the wire).
//!
//! The analytic decoder draws `y = y_mean + y_sd * (mu(x) + sd * eps)` with Gaussian `eps`,
//! which emits negative claims, smears zero spikes and cannot represent counts or heavy tails.
//! A family keeps the fitted raw-scale conditional mean `mu(x)` and only changes the noise:
//!
//! - `NonNegAdd`: `max(0, gaussian draw)` (non-negative additive targets).
//! - `Count`: negative-binomial count with mean `c * mu(x)` and dispersion `r`.
//! - `Hurdle`: `Z * c * mu(x) / p_pos * exp(sigma z - sigma^2 / 2)`, `Z ~ Bernoulli(p_pos)`,
//!   so `E[y | x] = c * mu(x)` exactly.
//!
//! `c` re-matches the raw FIT mean (the fitted head sees targets clipped at +-6 SD). The family
//! is chosen on the FIT rows only: parameters on the inner train split, the choice by the
//! two-sample KS distance of drawn vs real targets on the inner validation split, with the
//! target signature (non-negative, integer, zero share, skew) gating which families compete.
//! Every parameter is an aggregate over at least `4 * SUPPORT_FLOOR_K` rows.

use super::rng_v8::{counter_normal, counter_uniform};
use crate::evidence::primitives::SUPPORT_FLOOR_K;
use crate::single_encoding::math::{f16_bits_to_f32, f32_to_f16_bits};

pub const FAMILY_GAUSSIAN: u8 = 0;
pub const FAMILY_NONNEG_ADD: u8 = 1;
pub const FAMILY_COUNT: u8 = 2;
pub const FAMILY_HURDLE: u8 = 3;
/// Counter-RNG stream of family draws (disjoint from the decode streams `0..=6`).
pub const STREAM_FAMILY: u64 = 7;
/// KS improvement a family needs over Gaussian on the inner validation rows.
const FAMILY_KS_MARGIN: f64 = 0.02;
pub const FAMILY_WIRE_BYTES: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetFamilyV8 {
    pub family: u8,
    /// Multiplier on the raw-scale mean `mu(x)` that restores the raw FIT mean.
    pub mu_scale: f32,
    /// `Count`: NB dispersion `r`; `Hurdle`: log-normal `sigma`.
    pub shape: f32,
    /// `Hurdle`: share of positive targets.
    pub p_pos: f32,
}

impl Default for TargetFamilyV8 {
    fn default() -> Self {
        Self {
            family: FAMILY_GAUSSIAN,
            mu_scale: 1.0,
            shape: 0.0,
            p_pos: 1.0,
        }
    }
}

impl TargetFamilyV8 {
    pub fn is_gaussian(&self) -> bool {
        self.family == FAMILY_GAUSSIAN
    }

    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(FAMILY_WIRE_BYTES);
        b.push(self.family);
        b.extend_from_slice(&f32_to_f16_bits(self.mu_scale).to_le_bytes());
        b.extend_from_slice(&f32_to_f16_bits(self.shape).to_le_bytes());
        b.extend_from_slice(
            &((self.p_pos * 65535.0).round().clamp(0.0, 65535.0) as u16).to_le_bytes(),
        );
        b
    }

    pub fn decode_bytes(b: &[u8]) -> Option<Self> {
        if b.len() != FAMILY_WIRE_BYTES || b[0] == FAMILY_GAUSSIAN || b[0] > FAMILY_HURDLE {
            return None;
        }
        let f = Self {
            family: b[0],
            mu_scale: f16_bits_to_f32(u16::from_le_bytes([b[1], b[2]])),
            shape: f16_bits_to_f32(u16::from_le_bytes([b[3], b[4]])),
            p_pos: f32::from(u16::from_le_bytes([b[5], b[6]])) / 65535.0,
        };
        let ok = f.mu_scale.is_finite()
            && f.mu_scale > 0.0
            && f.shape.is_finite()
            && f.shape >= 0.0
            && f.p_pos > 0.0
            && f.p_pos <= 1.0;
        ok.then_some(f)
    }

    /// Round-trip through the wire precision (so fit-time draws match decode-time draws).
    pub fn quantized(&self) -> Self {
        if self.is_gaussian() {
            return *self;
        }
        Self::decode_bytes(&self.encode_bytes()).unwrap_or_default()
    }

    /// Draw one raw-unit target. `gauss_raw` is the existing Gaussian draw, `mu_raw` the
    /// pre-noise raw-scale mean.
    pub fn draw(&self, mu_raw: f64, gauss_raw: f64, seed: u64, row: u64) -> f64 {
        let c = f64::from(self.mu_scale);
        match self.family {
            FAMILY_NONNEG_ADD => gauss_raw.max(0.0),
            FAMILY_COUNT => {
                let m = (c * mu_raw).max(1e-3);
                let r = f64::from(self.shape).max(0.05);
                let lam = gamma_draw(r, seed, row) * (m / r);
                poisson_draw(lam, seed, row) as f64
            }
            FAMILY_HURDLE => {
                let p = f64::from(self.p_pos).clamp(1e-3, 1.0);
                if counter_uniform(seed, row, STREAM_FAMILY, 0) >= p {
                    return 0.0;
                }
                let s = f64::from(self.shape).clamp(0.0, 3.0);
                let z = counter_normal(seed, row, STREAM_FAMILY, 1);
                (c * mu_raw).max(0.0) / p * (s * z - 0.5 * s * s).exp()
            }
            _ => gauss_raw,
        }
    }
}

/// Marsaglia-Tsang Gamma(shape, 1) on bounded counter draws (deterministic, row-local).
fn gamma_draw(shape: f64, seed: u64, row: u64) -> f64 {
    let (a, boost) = if shape < 1.0 {
        let u = counter_uniform(seed, row, STREAM_FAMILY, 40);
        (shape + 1.0, u.powf(1.0 / shape))
    } else {
        (shape, 1.0)
    };
    let d = a - 1.0 / 3.0;
    let cc = 1.0 / (9.0 * d).sqrt();
    for k in 0..16u64 {
        let x = counter_normal(seed, row, STREAM_FAMILY, 2 + 2 * k);
        let v = (1.0 + cc * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = counter_uniform(seed, row, STREAM_FAMILY, 3 + 2 * k + 1000);
        if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v * boost;
        }
    }
    d * boost
}

fn poisson_draw(lam: f64, seed: u64, row: u64) -> u64 {
    if !lam.is_finite() || lam <= 0.0 {
        return 0;
    }
    if lam > 60.0 {
        let z = counter_normal(seed, row, STREAM_FAMILY, 60);
        return (lam + lam.sqrt() * z).round().max(0.0) as u64;
    }
    let u = counter_uniform(seed, row, STREAM_FAMILY, 61);
    let (mut k, mut p) = (0u64, (-lam).exp());
    let mut cdf = p;
    while u > cdf && k < 1000 {
        k += 1;
        p *= lam / k as f64;
        cdf += p;
    }
    k
}

fn ks_distance(a: &[f64], b: &[f64]) -> f64 {
    let mut x: Vec<f64> = a.iter().copied().filter(|v| v.is_finite()).collect();
    let mut y: Vec<f64> = b.iter().copied().filter(|v| v.is_finite()).collect();
    if x.is_empty() || y.is_empty() {
        return 1.0;
    }
    x.sort_by(f64::total_cmp);
    y.sort_by(f64::total_cmp);
    let (mut i, mut j, mut d) = (0usize, 0usize, 0.0f64);
    while i < x.len() && j < y.len() {
        let v = x[i].min(y[j]);
        while i < x.len() && x[i] <= v {
            i += 1;
        }
        while j < y.len() && y[j] <= v {
            j += 1;
        }
        d = d.max((i as f64 / x.len() as f64 - j as f64 / y.len() as f64).abs());
    }
    d
}

/// Choose the target family on FIT rows. `y` raw targets, `mu` raw pre-noise means and
/// `gauss` the Gaussian draws of the same rows (all aligned); `tr` / `va` the inner split.
pub fn fit_target_family(
    y: &[f64],
    mu: &[f64],
    gauss: &[f64],
    tr: &[usize],
    va: &[usize],
    seed: u64,
) -> TargetFamilyV8 {
    let floor = 4 * SUPPORT_FLOOR_K;
    if tr.len() < floor || va.len() < floor || y.len() != mu.len() || y.len() != gauss.len() {
        return TargetFamilyV8::default();
    }
    let fin = |v: f64| v.is_finite();
    if !tr
        .iter()
        .chain(va)
        .all(|&r| fin(y[r]) && fin(mu[r]) && fin(gauss[r]))
    {
        return TargetFamilyV8::default();
    }
    let ys: Vec<f64> = tr.iter().map(|&r| y[r]).collect();
    let n = ys.len() as f64;
    let nonneg = ys.iter().all(|&v| v >= 0.0);
    if !nonneg {
        return TargetFamilyV8::default();
    }
    let integer = ys.iter().all(|&v| (v - v.round()).abs() < 1e-9);
    let zeros = ys.iter().filter(|&&v| v == 0.0).count();
    let zero_share = zeros as f64 / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let sd_y = (ys.iter().map(|v| (v - mean_y).powi(2)).sum::<f64>() / n).sqrt();
    let skew = if sd_y > 0.0 {
        ys.iter()
            .map(|v| ((v - mean_y) / sd_y).powi(3))
            .sum::<f64>()
            / n
    } else {
        0.0
    };
    let mu_pos = |r: usize| mu[r].max(1e-6 * (1.0 + mean_y.abs()));
    let sum_mu: f64 = tr.iter().map(|&r| mu_pos(r)).sum();
    let c = (ys.iter().sum::<f64>() / sum_mu.max(1e-12)).clamp(0.25, 4.0);

    let mut cands = vec![TargetFamilyV8 {
        family: FAMILY_NONNEG_ADD,
        ..Default::default()
    }];
    let max_y = ys.iter().copied().fold(0.0, f64::max);
    if integer && max_y <= 1000.0 && mean_y > 0.0 {
        // Method-of-moments NB dispersion around the fitted mean.
        let (mut s_m, mut s_v) = (0.0, 0.0);
        for &r in tr {
            let m = c * mu_pos(r);
            s_m += m;
            s_v += (y[r] - m).powi(2);
        }
        let (m_bar, v_bar) = (s_m / n, s_v / n);
        let shape = if v_bar > m_bar * 1.01 {
            (m_bar * m_bar / (v_bar - m_bar)).clamp(0.05, 100.0)
        } else {
            100.0
        };
        cands.push(TargetFamilyV8 {
            family: FAMILY_COUNT,
            mu_scale: c as f32,
            shape: shape as f32,
            p_pos: 1.0,
        });
    }
    let n_pos = ys.len() - zeros;
    if n_pos >= floor && (zero_share >= 0.2 || skew > 2.0) {
        let p = (n_pos as f64 / n).clamp(SUPPORT_FLOOR_K as f64 / n, 1.0);
        let logs: Vec<f64> = tr
            .iter()
            .filter(|&&r| y[r] > 0.0)
            .map(|&r| (y[r] / (c * mu_pos(r) / p)).ln())
            .collect();
        let lm = logs.iter().sum::<f64>() / logs.len() as f64;
        let s = (logs.iter().map(|v| (v - lm).powi(2)).sum::<f64>() / logs.len() as f64)
            .sqrt()
            .clamp(0.05, 3.0);
        cands.push(TargetFamilyV8 {
            family: FAMILY_HURDLE,
            mu_scale: c as f32,
            shape: s as f32,
            p_pos: p as f32,
        });
    }

    let y_va: Vec<f64> = va.iter().map(|&r| y[r]).collect();
    let g_va: Vec<f64> = va.iter().map(|&r| gauss[r]).collect();
    let ks_gauss = ks_distance(&y_va, &g_va);
    // Signature prior: strongly actuarial-looking targets need a smaller KS margin.
    let margin = if zero_share >= 0.5 || skew > 5.0 {
        FAMILY_KS_MARGIN / 2.0
    } else {
        FAMILY_KS_MARGIN
    };
    let mut best = (TargetFamilyV8::default(), ks_gauss - margin);
    for cand in cands {
        let q = cand.quantized();
        if q.is_gaussian() {
            continue;
        }
        let draws: Vec<f64> = va
            .iter()
            .map(|&r| q.draw(mu[r], gauss[r], seed ^ 0xFA11_0001, r as u64))
            .collect();
        let ks = ks_distance(&y_va, &draws);
        if ks < best.1 {
            best = (q, ks);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_round_trip_and_gaussian_is_never_written() {
        let f = TargetFamilyV8 {
            family: FAMILY_HURDLE,
            mu_scale: 1.25,
            shape: 0.8,
            p_pos: 0.1,
        };
        let q = TargetFamilyV8::decode_bytes(&f.encode_bytes()).unwrap();
        assert_eq!(q.family, FAMILY_HURDLE);
        assert!((q.mu_scale - 1.25).abs() < 1e-3 && (q.shape - 0.8).abs() < 1e-3);
        assert!((q.p_pos - 0.1).abs() < 1e-4);
        assert!(TargetFamilyV8::decode_bytes(&TargetFamilyV8::default().encode_bytes()).is_none());
    }

    #[test]
    fn hurdle_and_count_draws_preserve_the_conditional_mean() {
        for f in [
            TargetFamilyV8 {
                family: FAMILY_HURDLE,
                mu_scale: 1.0,
                shape: 1.2,
                p_pos: 0.08,
            },
            TargetFamilyV8 {
                family: FAMILY_COUNT,
                mu_scale: 1.0,
                shape: 0.7,
                p_pos: 1.0,
            },
        ] {
            let n = 200_000u64;
            let m: f64 = (0..n).map(|r| f.draw(3.0, 0.0, 9, r)).sum::<f64>() / n as f64;
            assert!((m - 3.0).abs() < 0.12, "family {} mean {m}", f.family);
            assert!((0..1000).all(|r| f.draw(3.0, -5.0, 9, r) >= 0.0));
        }
    }

    #[test]
    fn zero_inflated_counts_pick_a_non_gaussian_family_and_symmetric_targets_stay_gaussian() {
        let n = 2000usize;
        let mu: Vec<f64> = (0..n)
            .map(|r| 0.05 + 0.3 * ((r % 7) as f64 / 7.0))
            .collect();
        let truth = TargetFamilyV8 {
            family: FAMILY_COUNT,
            mu_scale: 1.0,
            shape: 0.5,
            p_pos: 1.0,
        };
        let y: Vec<f64> = (0..n)
            .map(|r| truth.draw(mu[r], 0.0, 1, r as u64))
            .collect();
        let gauss: Vec<f64> = (0..n)
            .map(|r| mu[r] + 0.6 * counter_normal(2, r as u64, 0, 0))
            .collect();
        let tr: Vec<usize> = (0..n).filter(|r| r % 5 != 0).collect();
        let va: Vec<usize> = (0..n).filter(|r| r % 5 == 0).collect();
        let f = fit_target_family(&y, &mu, &gauss, &tr, &va, 3);
        assert_ne!(f.family, FAMILY_GAUSSIAN);

        let ys: Vec<f64> = (0..n)
            .map(|r| 10.0 + counter_normal(4, r as u64, 0, 0))
            .collect();
        let mus = vec![10.0; n];
        let gs: Vec<f64> = (0..n)
            .map(|r| 10.0 + counter_normal(5, r as u64, 0, 0))
            .collect();
        let g = fit_target_family(&ys, &mus, &gs, &tr, &va, 3);
        assert_eq!(g.family, FAMILY_GAUSSIAN);
    }
}
