| Panel | v3 TS | v4 TS | shipped seed TS | ΔTRG [95% CI] | Holm p (m) | null FP rate | dope_kpi | failed checks | Δ reg / bin / mc |
|---|---:|---:|---:|---|---|---|---|---|---|
| DEV v250, seeds 29-32 | 70.40 | 72.37 | 72.46 | +0.0197 [+0.0000, +0.0529] | 0.002 (1) | 0.062 | PROMOTE | none | +0.0042 / +0.0033 / +0.0515 |
| DEV v250, seeds 45-48 | 84.04 | 84.58 | 84.63 | +0.0054 [+0.0000, +0.0118] | 0.028 (1) | 0.000 | HOLD | ci_low, min_delta | +0.0096 / +0.0000 / +0.0065 |
| DEV v250, seeds 49-52 (prereg v3) | 80.56 | 81.66 | 81.68 | +0.0110 [+0.0020, +0.0212] | 0.011 (3) | 0.066 | PROMOTE | none | +0.0127 / +0.0126 / +0.0078 |
| Actuarial DEV (official-train rows), seeds 41-44 | 64.59 | 67.98 | 68.08 | +0.0339 [-0.0088, +0.0852] | 0.063 (1) | 0.000 | HOLD | ci_low, holm_p, task_ci_low | +0.0861 / +0.0288 / -0.0132 |
| Actuarial DEV (official-train rows), seeds 53-56 (prereg v3) | 61.22 | 64.33 | 64.77 | +0.0311 [-0.0116, +0.1080] | 0.643 (3) | 0.117 | HOLD | ci_low, holm_p, task_ci_low, mlp_delta | -0.0011 / +0.1097 / -0.0153 |
| Official actuarial split, 19 families (diagnostic; pre-R1b engine) | 70.46 | 73.25 | 73.24 | +0.0278 [+0.0036, +0.0552] | 0.021 (1) | 0.000 | HOLD | mlp_delta | +0.0229 / -0.0061 / +0.0667 |
