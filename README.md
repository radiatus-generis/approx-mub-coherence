# `approx-mub-coherence-v1`: Minimum-Coherence Approximate Mutually Unbiased Bases

A constructive continuous-optimization benchmark for OpenRSI-Foundation/physics-commons, extending `PC-000259` (Mutually Unbiased Bases in Non-Prime-Power Dimensions) to the approximate MUB coherence frontier:

$$\mu(d, k) = \min_{U_1, \dots, U_k \in U(d)} \max_{1 \le a < b \le k} \max_{0 \le j, l < d} \left|\langle u_{a,j} | u_{b,l} \rangle\right| \ge \frac{1}{\sqrt{d}}.$$

## Benchmark Instances

- `easy_d6_k4` ($d=6, k=4$): Exact 4-MUBs are ruled out ($M(6) = 3$); probes the approximate MUB / Welch floor ($1/\sqrt{6} \approx 0.408248$).
- `med_d10_k4` ($d=10, k=4$): Open / rigid non-prime-power frontier immediately above $M(10) \ge 3$ ($1/\sqrt{10} \approx 0.316228$).
- `hard_d12_k6` ($d=12, k=6$): Immediately above the verified $d=12, k=5$ phased-unitary MUB ($1/\sqrt{12} \approx 0.288675$).

## Quickstart

All commands are designed to run deterministically and single-threaded:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Verify the full L0-L3 ladder with float64 + 50-digit mpmath cross-check
python3 check.py --ladder submissions/L0_haar.json submissions/L1_baseline.json submissions/L2_challenger.json submissions/L3_challenger.json --mpmath

# Verify SHA256SUMS integrity
sha256sum -c SHA256SUMS

# Regenerate L0 and L1 baselines
python3 src/solve_baseline.py

# Regenerate L2 and L3 challengers
python3 src/solve_challenger.py --tier L2
python3 src/solve_challenger.py --tier L3
python3 src/solve_minimax.py
```

## Verified Results (L0–L3 Ladder)

All tiers verified with `check.py --ladder ... --mpmath` (`dps=50`, unitarity tolerance $10^{-12}$, `strictly_monotonic: true`). Aggregate mean normalized coherence $\frac{1}{3}\sum_i \sqrt{d_i}\mu_i$ improves strictly across tiers: `2.133981` (L0) $\to$ `1.782910` (L1) $\to$ `1.204187` (L2) $\to$ **`1.075965`** (L3).

| Instance | $d$ | $k$ | Welch Floor $1/\sqrt{d}$ | L0 $\mu$ | L1 $\mu$ | L2 $\mu$ | L3 (initial) $\mu$ | L3 (minimax) $\mu$ | Gap vs Floor | Max Unitarity Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `easy_d6_k4` | 6 | 4 | 0.408248 | 0.823562 | 0.666667 | 0.466644 | 0.421566 | **0.421535** | +3.25% | 4.79e-16 |
| `med_d10_k4` | 10 | 4 | 0.316228 | 0.630153 | 0.499442 | 0.381120 | 0.353026 | **0.342068** | +8.17% | 6.66e-16 |
| `hard_d12_k6` | 12 | 6 | 0.288675 | 0.690487 | 0.616715 | 0.364976 | 0.336884 | **0.321479** | +11.36% | 8.88e-16 |

### Stationarity & Barrier Notes
- **`easy_d6_k4` (`0.421535`)**: Genuine first-order stationary barrier (`clarke_max_sq_descent_unit_box = 0.0`, 90/90 active overlaps tight within $10^{-4}$).
- **`med_d10_k4` (`0.342068`)**: Exact local stationary barrier in the `BH(10,4) + F_10` basin (`clarke_max_sq_descent_unit_box = 8.73e-14`, 262 active overlaps), with other restarts settling into distinct slightly higher basins (`0.34241`–`0.34243`).
- **`hard_d12_k6` (`0.321479`)**: Not yet at an exact stationary barrier (`clarke_max_sq_descent_unit_box = 9.17e-4`, 576 tight overlaps exceeding the active-set LP cap of 400), leaving room for future full-active-set SQP improvements.

## Directory Layout

- `problem.yaml` — Physics Commons benchmark metadata & thresholds
- `SPEC.md` — Formal mathematical specification, schema, and verification rules
- `check.py` — Deterministic verifier (schema, unitarity $\le 10^{-12}$, $\mu(d,k)$, 50-digit `mpmath` cross-check)
- `src/mub_utils.py` — Exact MUB seeds, polar projection, evaluation, and JSON encoding utilities
- `src/solve_baseline.py` — Deterministic `L0` (Haar extension) and `L1` (structured Fourier/Hadamard extension) generators
- `src/solve_challenger.py` — Fast Riemannian Adam + polar-retraction solver (`L2`, initial `L3`)
- `src/solve_minimax.py` — Multi-start Cayley Riemannian L-BFGS-B + active-set minimax SLP/QP polish (`L3`)
- `submissions/` — Verified `L0`–`L3` submission JSONs
- `requirements.txt` — Python dependencies
- `LICENSE` — Apache-2.0 license
- `SHA256SUMS` — Integrity checksums for all repository artifacts

## Attribution & Tools

- **Contributor**: Demetrio Belenky | Independent researcher | `radiatus-generis` | solver
- **Tools used**: Python, NumPy, SciPy, mpmath, Gemini 4 (via Antigravity CLI)
