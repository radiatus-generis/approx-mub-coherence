# `approx-mub-coherence-v1` Specification: Minimum-Coherence Approximate Mutually Unbiased Bases

## 1. Benchmark Overview

- **Identifier**: `approx-mub-coherence-v1`
- **Related Problem**: `PC-000259` (Mutually Unbiased Bases in Non-Prime-Power Dimensions)
- **Field**: Quantum information / Entanglement theory
- **Verification**: `V2` (`check.py` deterministic schema, unitarity, pairwise coherence, and 50-digit `mpmath` cross-check)

### Mathematical Formulation

Given a complex Hilbert space $\mathbb{C}^d$ and an integer $k \ge 2$, find $k$ unitary matrices $U_1, \dots, U_k \in U(d)$ (whose columns $|u_{a,j}\rangle$ form $k$ orthonormal bases) minimizing the worst-case cross-basis overlap (coherence):

$$
\mu(d, k) = \min_{U_1, \dots, U_k \in U(d)} \max_{1 \le a < b \le k} \max_{0 \le j, l < d} \left| \langle u_{a,j} | u_{b,l} \rangle \right|.
$$

Because each pair of bases $(U_a, U_b)$ is unitary, $\sum_{j,l=0}^{d-1} |\langle u_{a,j} | u_{b,l} \rangle|^2 = \mathrm{Tr}((U_a^\dagger U_b)(U_b^\dagger U_a)) = d$, which implies the universal cross-basis MUB / Welch floor:

$$
\mu(d, k) \ge \frac{1}{\sqrt{d}},
$$

with equality if and only if $\{U_1, \dots, U_k\}$ is an exact set of $k$ mutually unbiased bases (MUBs). (For comparison, the unstructured Welch bound on $kd$ unit vectors in $\mathbb{C}^d$ is $\sqrt{(kd - d)/(d(kd - 1))} < 1/\sqrt{d}$ because orthogonality within each basis is enforced.)

We also report the **normalized coherence ratio**:

$$
r(d, k) = \sqrt{d}\,\mu(d, k) \ge 1,
$$

which equals $1.0$ if and only if exact $k$-MUBs exist.

## 2. Benchmark Instance Set

| Instance ID | $d$ | $k$ | Floor $1/\sqrt{d}$ | Frontier / Motivation |
|---|---:|---:|---:|---|
| `easy_d6_k4` | 6 | 4 | $0.408248290464$ | Exact 4-MUB ruled out ($M(6)=3$); approximate MUB / Welch frontier |
| `med_d10_k4` | 10 | 4 | $0.316227766017$ | Open / rigid non-prime-power frontier immediately above $M(10) \ge 3$ |
| `hard_d12_k6` | 12 | 6 | $0.288675134595$ | Immediately above the verified $d=12, k=5$ phased-unitary MUB |

## 3. Submission Schema

A submission is a single UTF-8 regular JSON file (`<= 10 MiB`, no symlinks, no `NaN`/`Infinity`, no duplicate keys) with top-level keys:

- `benchmark`: `"approx-mub-coherence-v1"`
- `tier`: one of `"L0"`, `"L1"`, `"L2"`, `"L3"` (informational; `check.py` classifies the tier independently from verified metrics)
- `instances`: object mapping each of `easy_d6_k4`, `med_d10_k4`, `hard_d12_k6` to:
  - `dimension`: integer $d$
  - `num_bases`: integer $k$
  - `include_standard_basis`: boolean (if `true`, $U_1 = I_d$ is implicit and `bases` has length $k-1$; if `false`, `bases` has length $k$)
  - `bases`: list of unitary matrices, each encoded as `[column][row][re, im]` of shape `(d, d, 2)` with finite IEEE-754 floats.
- `metadata` (optional): solver metadata (seed, runtime, algorithm).

## 4. Verification Rules (`check.py`)

1. **Unitarity constraint**: For every instance and every basis $U_a$ ($1 \le a \le k$),
   $$\|U_a^\dagger U_a - I_d\|_\infty = \max_{0 \le j, l < d} \left| (U_a^\dagger U_a - I_d)_{j, l} \right| \le 10^{-12}.$$
2. **Coherence evaluation**: Compute $\mu(d, k) = \max_{a < b} \|U_a^\dagger U_b\|_{\max}$ and $r(d, k) = \sqrt{d}\,\mu(d, k)$.
3. **Independent `mpmath` cross-check (`--mpmath`)**: Re-evaluates all inner products and unitarity residuals at 50 decimal digits (`mp.dps = 50`) and verifies agreement with float64 to within $10^{-13}$ as well as $\|U_a^\dagger U_a - I_d\|_\infty \le 10^{-12}$ in `mpmath`.
4. **Aggregate objective**: Mean normalized coherence across the three instances:
   $$\text{objective} = \frac{1}{3} \left( \sqrt{6}\,\mu(6, 4) + \sqrt{10}\,\mu(10, 4) + \sqrt{12}\,\mu(12, 6) \right).$$
5. **4-Tier Ladder (L0–L3)**: Every tier must pass unitarity ($\le 10^{-12}$) and schema checks, with `L0 > L1 > L2 > L3` strictly decreasing in $\mu$ on every instance.
