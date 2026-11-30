//! Parity of `dope_core::evidence::target_dist` (evidence-layout-v2 glob slots 70..=82) with the NumPy reference
//! `research/levels/v8_targetdist.py`, plus affine, row-order and wiring checks.
//!
//! Golden rows come from `research/levels/tests/targetdist_golden.py` (same LCG cases on both sides).

use dope_core::evidence::target_dist::{targetdist_landmarks, TD_SLOT0, TD_SLOTS};
use dope_core::evidence::{extract, EvidenceInput, EvidenceTier};

struct Lcg(u64);
impl Lcg {
    fn u(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// Column-major `x[p][n]` and target for one case kind (mirror of `targetdist_golden.case`).
fn case(kind: u8, n: usize, p: usize, seed: u64) -> (Vec<Vec<f32>>, Vec<f64>) {
    let mut r = Lcg(seed);
    let mut x = vec![vec![0.0f32; n]; p];
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        for col in x.iter_mut() {
            col[i] = r.u() as f32;
        }
        let e = r.u();
        let a = x[0][i] as f64 * 2.0 - x[1 % p][i] as f64;
        y[i] = match kind {
            0 => (a + 0.5 * (e - 0.5)).exp(),
            1 => {
                let lam = (1.5 + a).max(0.2);
                let (mut k, mut pk) = (0u32, (-lam).exp());
                let mut c = pk;
                while e > c && k < 40 {
                    k += 1;
                    pk *= lam / k as f64;
                    c += pk;
                }
                k as f64
            }
            2 => {
                if e < 0.6 {
                    0.0
                } else {
                    (a + 2.0 * (e - 0.6)).exp()
                }
            }
            _ => {
                if a + 0.4 * (e - 0.5) > 0.4 {
                    1.0
                } else {
                    0.0
                }
            }
        };
    }
    (x, y)
}

const GOLDEN: [(u8, usize, usize, u64, [f32; TD_SLOTS]); 5] = [
    (
        0,
        200,
        3,
        11,
        [
            0.005,
            0.0,
            -0.07014554,
            0.28528482,
            0.12041755,
            0.10600111,
            0.125,
            0.0,
            0.22157761,
            1.0,
            0.74381644,
            0.54087365,
            0.8192611,
        ],
    ),
    (
        1,
        300,
        4,
        12,
        [
            0.15666667,
            1.0,
            0.07201774,
            0.16610748,
            0.014507355,
            0.109409526,
            0.125,
            0.0,
            0.20360027,
            0.026666667,
            -0.4347687,
            0.125238,
            0.14054483,
        ],
    ),
    (
        2,
        260,
        2,
        13,
        [
            0.61153847,
            0.0,
            0.16357262,
            0.3766813,
            0.19602793,
            0.13900419,
            0.125,
            0.0,
            -3.7007435e-17,
            0.3923077,
            -1.0,
            0.06590217,
            0.061056018,
        ],
    ),
    (
        3,
        150,
        3,
        14,
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.36, 0.46772164, 0.66659117,
        ],
    ),
    (
        0,
        700,
        3,
        15,
        [
            0.0014285714,
            0.0,
            -0.08870216,
            0.21560639,
            0.041661616,
            0.13392015,
            0.125,
            0.0,
            0.20723106,
            1.0,
            0.8120325,
            0.54252577,
            0.8480626,
        ],
    ),
];

fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "{what}: slot {} rust {x} vs ref {y}",
            TD_SLOT0 + k
        );
    }
}

#[test]
fn matches_the_numpy_reference() {
    for (kind, n, p, seed, want) in GOLDEN {
        let (x, y) = case(kind, n, p, seed);
        let task = if kind == 3 { 1 } else { 0 };
        let got = targetdist_landmarks(&x, &y, task);
        assert_close(&got, &want, 1e-4, &format!("case kind {kind} n {n}"));
    }
}

#[test]
fn target_statistics_ignore_affine_maps_of_the_target() {
    for (kind, n, p, seed, _) in GOLDEN.iter().copied().filter(|g| g.0 != 3) {
        let (x, y) = case(kind, n, p, seed);
        let y2: Vec<f64> = y.iter().map(|v| 3.5 * v - 7.0).collect();
        let a = targetdist_landmarks(&x, &y, 0);
        let b = targetdist_landmarks(&x, &y2, 0);
        assert_close(&a, &b, 1e-4, &format!("affine kind {kind}"));
    }
}

#[test]
fn row_order_does_not_matter_up_to_the_landmark_cap() {
    for (kind, n, p, seed, _) in GOLDEN.iter().copied().filter(|g| g.1 <= 512) {
        let (x, y) = case(kind, n, p, seed);
        let task = if kind == 3 { 1 } else { 0 };
        let xr: Vec<Vec<f32>> = x
            .iter()
            .map(|c| c.iter().rev().copied().collect())
            .collect();
        let yr: Vec<f64> = y.iter().rev().copied().collect();
        let a = targetdist_landmarks(&x, &y, task);
        let b = targetdist_landmarks(&xr, &yr, task);
        assert_close(&a, &b, 1e-5, &format!("order kind {kind}"));
    }
}

#[test]
fn extract_writes_the_block_and_its_mask_bits() {
    for (kind, n, p, seed, want) in GOLDEN.iter().copied().filter(|g| g.1 <= 512) {
        let (x, y) = case(kind, n, p, seed);
        let task = if kind == 3 { 1u8 } else { 0u8 };
        let ev = extract(&EvidenceInput {
            x_unit: &x,
            x_raw: None,
            y: &y,
            task_id: task,
            n_classes: if task == 1 { 2 } else { 1 },
            col_meta: None,
            packet_probe: None,
            tier: EvidenceTier::T1,
            target_free: false,
            seed: 7,
        })
        .unwrap();
        assert_close(
            &ev.glob[TD_SLOT0..TD_SLOT0 + TD_SLOTS],
            &want,
            1e-4,
            &format!("extract kind {kind}"),
        );
        for k in 0..TD_SLOTS {
            let s = TD_SLOT0 + k;
            let bit = (ev.glob_mask[s / 8] >> (s % 8)) & 1;
            let expect = if task == 0 || k >= 10 { 1 } else { 0 };
            assert_eq!(bit, expect, "mask bit for slot {s}, kind {kind}");
        }
    }
}

#[test]
fn target_free_and_t0_leave_the_block_empty() {
    let (x, y) = case(0, 200, 3, 11);
    for (tier, free) in [(EvidenceTier::T0, false), (EvidenceTier::T1, true)] {
        let ev = extract(&EvidenceInput {
            x_unit: &x,
            x_raw: None,
            y: if free { &[] } else { &y },
            task_id: 0,
            n_classes: 1,
            col_meta: None,
            packet_probe: None,
            tier,
            target_free: free,
            seed: 7,
        })
        .unwrap();
        assert!(ev.glob[TD_SLOT0..TD_SLOT0 + TD_SLOTS]
            .iter()
            .all(|&v| v == 0.0));
    }
}
