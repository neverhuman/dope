"""Golden cases for evidence-layout-v2 slots 70..82, shared with `engine/dope-core/tests/evidence_targetdist.rs`.

The same LCG generates the data on both sides; GOLDEN holds the reference output the Rust test pins.
"""
import math
import numpy as np

M64 = (1 << 64) - 1

class Lcg:
    def __init__(self, seed):
        self.s = seed & M64
    def u(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & M64
        return ((self.s >> 11) + 0.5) / float(1 << 53)

def case(kind, n, p, seed):
    r = Lcg(seed)
    x = np.zeros((n, p), dtype=np.float32)
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for j in range(p):
            x[i, j] = np.float32(r.u())
        e = r.u()
        a = float(x[i, 0]) * 2.0 - float(x[i, 1 % p])
        if kind == 0:      # lognormal-ish severity
            y[i] = math.exp(a + 0.5 * (e - 0.5))
        elif kind == 1:    # counts: inverse-transform Poisson(mean 1.5 + a)
            lam = max(0.2, 1.5 + a); k = 0; pk = math.exp(-lam); c = pk
            while e > c and k < 40:
                k += 1; pk *= lam / k; c += pk
            y[i] = float(k)
        elif kind == 2:    # zero-inflated severity
            y[i] = 0.0 if e < 0.6 else math.exp(a + 2.0 * (e - 0.6))
        elif kind == 3:    # binary
            y[i] = 1.0 if a + 0.4 * (e - 0.5) > 0.4 else 0.0
    return x, y


CASES = [(0, 200, 3, 11), (1, 300, 4, 12), (2, 260, 2, 13), (3, 150, 3, 14), (0, 700, 3, 15)]

# (kind, n, p, seed) -> slots 70..82 from research.levels.v8_targetdist.targetdist_landmarks
GOLDEN = [
    ((0, 200, 3, 11), [4.9999999e-03, 0.0000000e+00, -7.0145540e-02, 2.8528482e-01, 1.2041755e-01, 1.0600111e-01, 1.2500000e-01, 0.0000000e+00, 2.2157761e-01, 1.0000000e+00, 7.4381644e-01, 5.4087365e-01, 8.1926107e-01]),
    ((1, 300, 4, 12), [1.5666667e-01, 1.0000000e+00, 7.2017737e-02, 1.6610748e-01, 1.4507355e-02, 1.0940953e-01, 1.2500000e-01, 0.0000000e+00, 2.0360027e-01, 2.6666667e-02, -4.3476871e-01, 1.2523800e-01, 1.4054483e-01]),
    ((2, 260, 2, 13), [6.1153847e-01, 0.0000000e+00, 1.6357262e-01, 3.7668130e-01, 1.9602793e-01, 1.3900419e-01, 1.2500000e-01, 0.0000000e+00, -3.7007435e-17, 3.9230770e-01, -1.0000000e+00, 6.5902174e-02, 6.1056018e-02]),
    ((3, 150, 3, 14), [0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 3.6000001e-01, 4.6772164e-01, 6.6659117e-01]),
    ((0, 700, 3, 15), [1.4285714e-03, 0.0000000e+00, -8.8702157e-02, 2.1560639e-01, 4.1661616e-02, 1.3392015e-01, 1.2500000e-01, 0.0000000e+00, 2.0723106e-01, 1.0000000e+00, 8.1203252e-01, 5.4252577e-01, 8.4806257e-01]),
]
