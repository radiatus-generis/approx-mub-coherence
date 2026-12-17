#!/usr/bin/env python3
"""High-precision Riemannian L-BFGS + Active-Set Minimax SLP/QP solver for approx-mub-coherence-v1.

Combines:
  1. Exact skew-Hermitian Lie-algebra tangent parameterization on U(d)^k (with
     column-phase gauge degrees of freedom removed: diag(Delta_a) = 0) and exact
     Cayley retraction C(Delta) = (I - 0.5 Delta)^{-1}(I + 0.5 Delta) = 2(I - 0.5 Delta)^{-1} - I.
  2. Multi-start global search from warm-start (existing L3), maximal exact MUBs
     (including d=12 k=5 phased H4 x F3 and BH(10,4) seeds), two-phase last-basis lifts,
     affine Fourier families, and Haar-random unitaries, via Cayley L-BFGS-B continuation.
  3. Exact active-set minimax epigraph SLP (HiGHS sparse LP) interleaved with dual
     proximal minimax QP (FISTA on simplex) and matrix-exp/Cayley retraction.
  4. Exact Clarke first-order stationarity certification via unregularized HiGHS LP.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import circulant, expm
from scipy.optimize import linprog, minimize
from scipy.sparse import coo_matrix

from mub_utils import (
    INSTANCE_SPECS,
    eval_unitaries,
    exact_mub_seed,
    fourier_matrix,
    haar_unitary,
    polar_project,
    save_submission,
)

ROOT = Path(__file__).resolve().parent.parent


def load_submission_unitaries(path: Path):
    """Load unitaries per instance from an existing submission JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for inst_id, (d, k) in INSTANCE_SPECS.items():
        inst = data["instances"][inst_id]
        Us = [np.eye(d, dtype=np.complex128)] if inst.get("include_standard_basis", True) else []
        for b in inst["bases"]:
            arr = np.asarray(b, dtype=np.float64)
            Us.append((arr[:, :, 0] + 1j * arr[:, :, 1]).T)
        assert len(Us) == k
        out[inst_id] = Us
    return out


def bh10_4_matrix() -> np.ndarray:
    """Exact 10x10 Butson-Hadamard matrix BH(10, 4) with entries in {+-1, +-i}/sqrt(10)."""
    v1 = np.array([1, 1, 1, 1, -1], dtype=np.complex128)
    v2 = np.array([1, 1, -1, 1j, -1], dtype=np.complex128)
    A = circulant(v1)
    B = circulant(v2)
    return np.block([[A, B], [B.conj().T, -A.conj().T]]) / np.sqrt(10.0)


def affine_fourier_6(a: float, b: float) -> np.ndarray:
    """2-parameter affine family F_6(a, b) of 6x6 complex Hadamard matrices."""
    F6 = fourier_matrix(6)
    e_a = np.exp(1j * a)
    e_b = np.exp(1j * b)
    P = np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, e_a, e_b, 1, e_a, e_b],
            [1, e_b, e_a, 1, e_b, e_a],
            [1, 1, 1, 1, 1, 1],
            [1, e_a, e_b, 1, e_a, e_b],
            [1, e_b, e_a, 1, e_b, e_a],
        ],
        dtype=np.complex128,
    )
    # Wait: ensure exact unitarity via standard F_6(a,b) exponent table (Tadej-Zyczkowski)
    # Exponent matrix for F_6^(2)(a, b): rows 1,4 get a on cols 1,4 and b on cols 2,5
    w = np.exp(2j * np.pi / 6.0)
    M = np.ones((6, 6), dtype=np.complex128)
    for r in range(6):
        for c in range(6):
            M[r, c] = w ** (r * c)
    # Multiply columns 1,4 of rows 1,4 by e^{ia} and rows 2,5 by e^{ib}:
    # Actually standard F_6(a, b) = F_6 o exp(i R) where R has [[0,0],[a,b]] tiled in 3x2 blocks:
    R = np.zeros((6, 6), dtype=np.float64)
    for r in (1, 3, 5):
        R[r, 1] = a
        R[r, 4] = a
        R[r, 2] = b
        R[r, 5] = b
    return polar_project((M * np.exp(1j * R)) / np.sqrt(6.0))


def eval_mu_sq(Us) -> float:
    mu_sq = 0.0
    k = len(Us)
    for a in range(k):
        for b in range(a + 1, k):
            G = Us[a].conj().T @ Us[b]
            m = float(np.max(G.real * G.real + G.imag * G.imag))
            if m > mu_sq:
                mu_sq = m
    return mu_sq


def build_tangent_indexer(d: int):
    p_idx, q_idx = np.triu_indices(d, k=1)
    m_per = len(p_idx)
    pair_map = {}
    for idx_pair, (p, q) in enumerate(zip(p_idx, q_idx)):
        pair_map[(int(p), int(q))] = (idx_pair, 1.0, m_per + idx_pair, -1.0)
        pair_map[(int(q), int(p))] = (idx_pair, -1.0, m_per + idx_pair, -1.0)
    return p_idx, q_idx, m_per, pair_map


def retract_unitaries(Us, x, active_indices, p_idx, q_idx, m_per, I_d, use_expm=False):
    out = [U.copy() for U in Us]
    d = Us[0].shape[0]
    for slot, a in enumerate(active_indices):
        off = slot * 2 * m_per
        xr = x[off : off + m_per]
        xi = x[off + m_per : off + 2 * m_per]
        D = np.zeros((d, d), dtype=np.complex128)
        D[p_idx, q_idx] = xr + 1j * xi
        D[q_idx, p_idx] = -xr + 1j * xi
        if use_expm:
            out[a] = Us[a] @ expm(D)
        else:
            Ainv = np.linalg.inv(I_d - 0.5 * D)
            out[a] = Us[a] @ (2.0 * Ainv - I_d)
    return out


def cayley_lbfgs_stage(
    Us,
    beta: float,
    maxiter: int = 150,
    active_indices=None,
    mode: str = "lse",
    p_norm: float = 16.0,
):
    """Exact Riemannian L-BFGS-B in skew-Hermitian Cayley tangent chart around Us."""
    d = Us[0].shape[0]
    k = len(Us)
    if active_indices is None:
        active_indices = list(range(1, k))
    active_set = set(active_indices)
    p_idx, q_idx = np.triu_indices(d, k=1)
    m_per = len(p_idx)
    n_vars = len(active_indices) * 2 * m_per
    I_d = np.eye(d, dtype=np.complex128)
    U0 = [U.copy() for U in Us]
    floor_sq = 1.0 / float(d)

    def obj(x):
        cur = [U.copy() for U in U0]
        Binvs = {}
        for slot, a in enumerate(active_indices):
            off = slot * 2 * m_per
            xr = x[off : off + m_per]
            xi = x[off + m_per : off + 2 * m_per]
            D = np.zeros((d, d), dtype=np.complex128)
            D[p_idx, q_idx] = xr + 1j * xi
            D[q_idx, p_idx] = -xr + 1j * xi
            Ainv = np.linalg.inv(I_d - 0.5 * D)
            cur[a] = U0[a] @ (2.0 * Ainv - I_d)
            Binvs[a] = Ainv.conj().T

        G_dict = {}
        M_dict = {}
        max_sq = 0.0
        for a in range(k):
            for b in range(a + 1, k):
                G = cur[a].conj().T @ cur[b]
                M = G.real * G.real + G.imag * G.imag
                G_dict[(a, b)] = G
                M_dict[(a, b)] = M
                m_ab = float(np.max(M))
                if m_ab > max_sq:
                    max_sq = m_ab

        euc = {a: np.zeros((d, d), dtype=np.complex128) for a in active_indices}

        if mode == "lse":
            exp_terms = {}
            total_sum = 0.0
            for key, M in M_dict.items():
                E = np.exp(beta * (M - max_sq))
                exp_terms[key] = E
                total_sum += float(np.sum(E))
            loss = max_sq + math.log(total_sum) / beta
            for (a, b), G in G_dict.items():
                W = exp_terms[(a, b)] / total_sum
                C_ab = W * G
                if a in active_set:
                    euc[a] += 2.0 * (cur[b] @ C_ab.conj().T)
                if b in active_set:
                    euc[b] += 2.0 * (cur[a] @ C_ab)
        else:
            # Excess p-norm: (sum max(M - floor_sq, 0)^p)^{1/p}
            scale = max(max_sq - floor_sq, 1e-12)
            pow_terms = {}
            total_p = 0.0
            for key, M in M_dict.items():
                ex = np.maximum(M - floor_sq, 0.0) / scale
                ep = ex ** p_norm
                pow_terms[key] = (ex, ep)
                total_p += float(np.sum(ep))
            loss = floor_sq + scale * (total_p ** (1.0 / p_norm))
            coeff = (total_p ** (1.0 / p_norm - 1.0)) if total_p > 0 else 0.0
            for (a, b), G in G_dict.items():
                ex, _ = pow_terms[(a, b)]
                W = coeff * (ex ** (p_norm - 1.0))
                C_ab = W * G
                if a in active_set:
                    euc[a] += 2.0 * (cur[b] @ C_ab.conj().T)
                if b in active_set:
                    euc[b] += 2.0 * (cur[a] @ C_ab)

        grad = np.zeros(n_vars, dtype=np.float64)
        for slot, a in enumerate(active_indices):
            Binv = Binvs[a]
            M_mat = Binv @ (U0[a].conj().T @ euc[a]) @ Binv
            S = 0.5 * (M_mat - M_mat.conj().T)
            off = slot * 2 * m_per
            grad[off : off + m_per] = 2.0 * S.real[p_idx, q_idx]
            grad[off + m_per : off + 2 * m_per] = 2.0 * S.imag[p_idx, q_idx]

        return float(loss), grad

    res = minimize(
        obj,
        np.zeros(n_vars, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-11, "maxcor": 20},
    )
    out = retract_unitaries(U0, res.x, active_indices, p_idx, q_idx, m_per, I_d, use_expm=False)
    for a in active_indices:
        out[a] = polar_project(out[a])
    return out


def collect_active_jacobian(Us, eps_rel: float, max_act: int, p_idx, q_idx, m_per, pair_map, extra_entries=None):
    """Build active overlap list and sparse/dense Jacobian in tangent space at Us."""
    d = Us[0].shape[0]
    k = len(Us)
    n_vars = (k - 1) * 2 * m_per
    Gs = {}
    cur_mu_sq = 0.0
    M_dict = {}
    for a in range(k):
        for b in range(a + 1, k):
            G = Us[a].conj().T @ Us[b]
            Gs[(a, b)] = G
            M = G.real * G.real + G.imag * G.imag
            M_dict[(a, b)] = M
            m_ab = float(np.max(M))
            if m_ab > cur_mu_sq:
                cur_mu_sq = m_ab

    thresh = cur_mu_sq * (1.0 - eps_rel)
    active = []
    seen = set()
    for (a, b), M in M_dict.items():
        js, ls = np.where(M >= thresh)
        for j, l in zip(js, ls):
            key = (a, b, int(j), int(l))
            seen.add(key)
            active.append((float(M[j, l]), a, b, int(j), int(l)))

    if extra_entries:
        for (a, b, j, l) in extra_entries:
            key = (a, b, j, l)
            if key not in seen:
                seen.add(key)
                active.append((float(M_dict[(a, b)][j, l]), a, b, j, l))

    active.sort(reverse=True)
    if len(active) > max_act:
        active = active[:max_act]

    m_act = len(active)
    rows, cols, vals = [], [], []
    M_vec = np.empty(m_act, dtype=np.float64)
    for row, (val, a, b, j, l) in enumerate(active):
        M_vec[row] = val
        G = Gs[(a, b)]
        g_jl_conj = np.conj(G[j, l])
        acc = {}
        if a > 0:
            off_a = (a - 1) * 2 * m_per
            for q in range(d):
                if q == j:
                    continue
                c = -g_jl_conj * G[q, l]
                ir, sr, ii, si = pair_map[(j, q)]
                acc[off_a + ir] = acc.get(off_a + ir, 0.0) + 2.0 * sr * c.real
                acc[off_a + ii] = acc.get(off_a + ii, 0.0) + 2.0 * si * c.imag
        off_b = (b - 1) * 2 * m_per
        for p in range(d):
            if p == l:
                continue
            c = g_jl_conj * G[j, p]
            ir, sr, ii, si = pair_map[(p, l)]
            acc[off_b + ir] = acc.get(off_b + ir, 0.0) + 2.0 * sr * c.real
            acc[off_b + ii] = acc.get(off_b + ii, 0.0) + 2.0 * si * c.imag
        for col_idx, gval in acc.items():
            if gval != 0.0:
                rows.append(row)
                cols.append(col_idx)
                vals.append(gval)

    G_sparse = coo_matrix((vals, (rows, cols)), shape=(m_act, n_vars)).tocsc()
    return cur_mu_sq, active, M_vec, G_sparse


def project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def dual_proximal_qp_step(G_dense: np.ndarray, M_vec: np.ndarray, sigma: float, max_iter: int = 300):
    """Solve min_{dx, t} t + 0.5*sigma*||dx||_2^2 s.t. M_i + g_i^T dx <= t via dual FISTA."""
    m = len(M_vec)
    Q = (G_dense @ G_dense.T) / sigma
    v = np.ones(m, dtype=np.float64) / math.sqrt(m)
    for _ in range(12):
        v = Q @ v
        nrm = float(np.linalg.norm(v))
        if nrm > 0:
            v /= nrm
    L = max(float(v @ (Q @ v)) * 1.05, 1e-12)
    step = 1.0 / L
    lam = np.ones(m, dtype=np.float64) / m
    y = lam.copy()
    t = 1.0
    for _ in range(max_iter):
        grad = Q @ y - M_vec
        lam_next = project_simplex(y - step * grad)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = lam_next + ((t - 1.0) / t_next) * (lam_next - lam)
        if float(np.max(np.abs(lam_next - lam))) < 1e-11:
            lam = lam_next
            break
        lam = lam_next
        t = t_next
    dx = -(G_dense.T @ lam) / sigma
    pred_max = float(np.max(M_vec + G_dense @ dx))
    return dx, pred_max


def active_set_minimax_polish(Us, n_lp_iters: int = 45, n_qp_iters: int = 35, eps_rel: float = 0.008, max_act: int = 450):
    """Exact active-set minimax polish: dual proximal QP + HiGHS trust-region epigraph SLP."""
    d = Us[0].shape[0]
    k = len(Us)
    active_indices = list(range(1, k))
    p_idx, q_idx, m_per, pair_map = build_tangent_indexer(d)
    n_vars = (k - 1) * 2 * m_per
    I_d = np.eye(d, dtype=np.complex128)
    Us = [U.copy() for U in Us]

    # Phase 1: Rotation-invariant Dual Proximal Minimax QP (zero nullspace drift)
    sigma = 20.0
    extra = []
    cur_mu_sq = eval_mu_sq(Us)
    for _ in range(n_qp_iters):
        cur_mu_sq, _, M_vec, G_sp = collect_active_jacobian(
            Us, eps_rel=eps_rel, max_act=min(max_act, 300), p_idx=p_idx, q_idx=q_idx, m_per=m_per, pair_map=pair_map, extra_entries=extra
        )
        G_dense = G_sp.toarray()
        dx, pred_max = dual_proximal_qp_step(G_dense, M_vec, sigma, max_iter=350)
        pred_red = cur_mu_sq - pred_max
        if pred_red < 1e-14:
            if sigma > 1e-2:
                sigma *= 0.25
                continue
            break
        cand = retract_unitaries(Us, dx, active_indices, p_idx, q_idx, m_per, I_d, use_expm=False)
        new_mu_sq = eval_mu_sq(cand)
        ared = cur_mu_sq - new_mu_sq
        if ared > 0.25 * pred_red:
            Us = cand
            cur_mu_sq = new_mu_sq
            sigma = max(1e-2, sigma * 0.65)
            extra = []
        elif ared > 0:
            Us = cand
            cur_mu_sq = new_mu_sq
            sigma = min(1e6, sigma * 1.25)
            extra = []
        else:
            # Capture top violating entries from candidate to include in next active set
            extra = []
            for a in range(k):
                for b in range(a + 1, k):
                    G = cand[a].conj().T @ cand[b]
                    M = G.real * G.real + G.imag * G.imag
                    js, ls = np.where(M >= cur_mu_sq * (1.0 - 0.5 * eps_rel))
                    for j, l in zip(js, ls):
                        extra.append((a, b, int(j), int(l)))
            sigma = min(1e7, sigma * 2.5)
            if sigma > 1e6:
                break

    # Phase 2: Exact HiGHS Sparse Epigraph Trust-Region SLP (tight tolerance)
    rho = 0.008
    extra = []
    for _ in range(n_lp_iters):
        cur_mu_sq, _, M_vec, G_sp = collect_active_jacobian(
            Us, eps_rel=eps_rel, max_act=max_act, p_idx=p_idx, q_idx=q_idx, m_per=m_per, pair_map=pair_map, extra_entries=extra
        )
        m_act = len(M_vec)
        # Direct signed variables [dx_0..dx_{n-1}, t]: G_sp @ dx - t <= -M_vec, -rho <= dx <= rho
        G_coo = G_sp.tocoo()
        rows = np.concatenate([G_coo.row, np.arange(m_act, dtype=np.int32)])
        cols = np.concatenate([G_coo.col, np.full(m_act, n_vars, dtype=np.int32)])
        vals = np.concatenate([G_coo.data, np.full(m_act, -1.0, dtype=np.float64)])
        A_ub = coo_matrix((vals, (rows, cols)), shape=(m_act, n_vars + 1)).tocsc()
        b_ub = -M_vec
        c_obj = np.zeros(n_vars + 1, dtype=np.float64)
        c_obj[n_vars] = 1.0
        bounds = [(-rho, rho)] * n_vars + [(None, None)]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            rho *= 0.5
            if rho < 1e-9:
                break
            continue
        dx = res.x[:n_vars]
        t_opt = float(res.x[n_vars])
        pred_red = cur_mu_sq - t_opt
        if pred_red < 1e-13:
            break

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            cand = retract_unitaries(Us, alpha * dx, active_indices, p_idx, q_idx, m_per, I_d, use_expm=(rho < 1e-3))
            new_mu_sq = eval_mu_sq(cand)
            ared = cur_mu_sq - new_mu_sq
            if ared > 0:
                Us = cand
                cur_mu_sq = new_mu_sq
                if alpha == 1.0 and ared > 0.35 * pred_red:
                    rho = min(0.03, rho * 1.4)
                elif alpha < 1.0:
                    rho = max(1e-9, rho * alpha * 1.2)
                accepted = True
                extra = []
                break
        if not accepted:
            cand_small = retract_unitaries(Us, 0.1 * dx, active_indices, p_idx, q_idx, m_per, I_d, use_expm=False)
            extra = []
            for a in range(k):
                for b in range(a + 1, k):
                    G = cand_small[a].conj().T @ cand_small[b]
                    M = G.real * G.real + G.imag * G.imag
                    js, ls = np.where(M >= cur_mu_sq * (1.0 - 0.5 * eps_rel))
                    for j, l in zip(js, ls):
                        extra.append((a, b, int(j), int(l)))
            rho *= 0.35
            if rho < 1e-8:
                break

    Us = [Us[0]] + [polar_project(U) for U in Us[1:]]
    return Us


def clarke_stationarity_check(Us, eps_rel: float = 1e-3):
    """Certify first-order minimax stationarity via HiGHS LP on active set with ||dx||_inf <= 1."""
    d = Us[0].shape[0]
    k = len(Us)
    p_idx, q_idx, m_per, pair_map = build_tangent_indexer(d)
    n_vars = (k - 1) * 2 * m_per
    cur_mu_sq, active, M_vec, G_sp = collect_active_jacobian(
        Us, eps_rel=eps_rel, max_act=2000, p_idx=p_idx, q_idx=q_idx, m_per=m_per, pair_map=pair_map
    )
    m_act = len(M_vec)
    mu_cur = math.sqrt(cur_mu_sq)
    n_tight_1e4 = sum(1 for v, *_ in active if mu_cur - math.sqrt(v) <= 1e-4)

    # Solve min t s.t. g_i^T dx - t <= -(M_i - cur_mu_sq) for ||dx||_inf <= 1
    G_coo = G_sp.tocoo()
    rows = np.concatenate([G_coo.row, np.arange(m_act, dtype=np.int32)])
    cols = np.concatenate([G_coo.col, np.full(m_act, n_vars, dtype=np.int32)])
    vals = np.concatenate([G_coo.data, np.full(m_act, -1.0, dtype=np.float64)])
    A_ub = coo_matrix((vals, (rows, cols)), shape=(m_act, n_vars + 1)).tocsc()
    b_ub = -(M_vec - cur_mu_sq)
    c_obj = np.zeros(n_vars + 1, dtype=np.float64)
    c_obj[n_vars] = 1.0
    bounds = [(-1.0, 1.0)] * n_vars + [(None, None)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    clarke_descent = max(0.0, -float(res.x[n_vars])) if res.success else float("nan")
    return {
        "active_count_eps": m_act,
        "tight_count_1e4": n_tight_1e4,
        "clarke_max_sq_descent_unit_box": clarke_descent,
    }


def generate_seeds(inst_id: str, d: int, k: int, warm_Us, rng: np.random.Generator):
    """Generate diverse warm-start, exact-MUB, structured Hadamard/Fourier, and Haar seeds."""
    seeds = []
    # 1. Warm start from current L3_challenger.json
    if warm_Us is not None:
        seeds.append(("warm_L3", [U.copy() for U in warm_Us], False))

    exact_bases = exact_mub_seed(d)
    F_d = fourier_matrix(d)
    idx = np.arange(d, dtype=np.float64)

    if inst_id == "easy_d6_k4":
        # Exact 3-MUB + 4th basis (2-phase lift)
        for r in range(4):
            Us = [U.copy() for U in exact_bases] + [haar_unitary(d, rng)]
            seeds.append((f"exact3_lift_{r}", Us, True))
        # Exact 3-MUB + chirp Fourier
        diag = np.exp(2j * np.pi * (idx * idx / (2.0 * d)))
        seeds.append(("exact3_chirp", [U.copy() for U in exact_bases] + [polar_project(np.diag(diag) @ F_d)], True))
        # Affine Fourier F_6(a, b) starts
        for r in range(4):
            a1, b1 = rng.uniform(0, 2 * np.pi, size=2)
            a2, b2 = rng.uniform(0, 2 * np.pi, size=2)
            Us = [np.eye(d, dtype=np.complex128), affine_fourier_6(a1, b1), affine_fourier_6(a2, b2), haar_unitary(d, rng)]
            seeds.append((f"affineF6_{r}", Us, False))
        # Full Haar starts
        for r in range(20):
            Us = [np.eye(d, dtype=np.complex128)] + [haar_unitary(d, rng) for _ in range(k - 1)]
            seeds.append((f"haar_{r}", Us, False))

    elif inst_id == "med_d10_k4":
        # Exact 3-MUB (H2 x F5) + 4th basis with 2-phase lift
        for r in range(5):
            Us = [U.copy() for U in exact_bases] + [haar_unitary(d, rng)]
            seeds.append((f"exact3_lift_{r}", Us, True))
        # Exact BH(10, 4) complex Hadamard seeds
        H_bh = bh10_4_matrix()
        for r in range(5):
            ph = np.exp(1j * rng.uniform(0, 2 * np.pi, size=d))
            Us = [np.eye(d, dtype=np.complex128), H_bh.copy(), polar_project(np.diag(ph) @ H_bh), haar_unitary(d, rng)]
            seeds.append((f"bh10_pair_{r}", Us, False))
        for r in range(3):
            Us = [np.eye(d, dtype=np.complex128), H_bh.copy(), F_d.copy(), haar_unitary(d, rng)]
            seeds.append((f"bh10_F10_{r}", Us, True))
        # Perturbed warm_L3 restarts to escape local basin
        if warm_Us is not None:
            for r in range(3):
                eps = 0.08 * (r + 1)
                Us = [warm_Us[0].copy()]
                for U in warm_Us[1:]:
                    noise = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
                    Us.append(polar_project(U + eps * noise / math.sqrt(d)))
                seeds.append((f"warm_pert_{r}", Us, False))
        # Full Haar starts
        for r in range(12):
            Us = [np.eye(d, dtype=np.complex128)] + [haar_unitary(d, rng) for _ in range(k - 1)]
            seeds.append((f"haar_{r}", Us, False))

    elif inst_id == "hard_d12_k6":
        # Verified d=12, k=5 phased H4 x F3 MUB + 6th basis (2-phase lift)
        for r in range(8):
            Us = [U.copy() for U in exact_bases] + [haar_unitary(d, rng)]
            seeds.append((f"mub5_lift_{r}", Us, True))
        # Verified d=12, k=5 + chirp-Fourier 6th basis
        for a_ch in (1, 3, 5):
            diag = np.exp(2j * np.pi * (a_ch * idx * idx / (2.0 * d)))
            Us = [U.copy() for U in exact_bases] + [polar_project(np.diag(diag) @ F_d)]
            seeds.append((f"mub5_chirp_{a_ch}", Us, True))
        # Perturbed 5-MUB + Haar 6th basis (immediate joint relaxation)
        for r in range(4):
            eps = 0.05 * (r + 1)
            Us = [exact_bases[0].copy()]
            for U in exact_bases[1:]:
                noise = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
                Us.append(polar_project(U + eps * noise / math.sqrt(d)))
            Us.append(haar_unitary(d, rng))
            seeds.append((f"mub5_pert_{r}", Us, False))
        # Full Haar starts
        for r in range(4):
            Us = [np.eye(d, dtype=np.complex128)] + [haar_unitary(d, rng) for _ in range(k - 1)]
            seeds.append((f"haar_{r}", Us, False))

    return seeds


def solve_instance_minimax(inst_id: str, d: int, k: int, warm_Us, seed: int):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    seeds = generate_seeds(inst_id, d, k, warm_Us, rng)

    screen_betas = [30.0, 120.0, 500.0, 1800.0]
    screen_maxiter = 130 if d <= 10 else 110
    screened = []

    for label, Us_init, two_phase in seeds:
        Us = [U.copy() for U in Us_init]
        if two_phase:
            # First optimize only the final added basis against the exact MUB seed
            for b_lift in (30.0, 150.0):
                Us = cayley_lbfgs_stage(Us, beta=b_lift, maxiter=80, active_indices=[k - 1], mode="lse")
        for b in screen_betas:
            Us = cayley_lbfgs_stage(Us, beta=b, maxiter=screen_maxiter, mode="lse")
        mu_s = math.sqrt(eval_mu_sq(Us))
        screened.append((mu_s, label, Us))

    screened.sort(key=lambda x: x[0])
    print(
        f"[{inst_id}] Screened {len(seeds)} seeds in {time.perf_counter() - t0:.1f}s; "
        f"top-5: " + ", ".join(f"{lbl}={m:.6f}" for m, lbl, _ in screened[:5]),
        flush=True,
    )

    # Deep continuation on top-K distinct finalists
    n_deep = 5 if d <= 10 else 4
    deep_candidates = []
    for mu_s, label, Us in screened[:n_deep]:
        Us_cur = [U.copy() for U in Us]
        # Sharp LSE continuation + p-norm cross-stage
        for b in (4500.0, 12000.0, 32000.0):
            Us_cur = cayley_lbfgs_stage(Us_cur, beta=b, maxiter=180, mode="lse")
        # Try a high-order excess p-norm pass and keep whichever is tighter
        Us_p = cayley_lbfgs_stage(Us_cur, beta=0.0, maxiter=150, mode="pnorm", p_norm=24.0)
        if eval_mu_sq(Us_p) < eval_mu_sq(Us_cur):
            Us_cur = Us_p
        Us_cur = cayley_lbfgs_stage(Us_cur, beta=60000.0, maxiter=180, mode="lse")
        mu_d = math.sqrt(eval_mu_sq(Us_cur))
        deep_candidates.append((mu_d, label, Us_cur))

    deep_candidates.sort(key=lambda x: x[0])
    print(
        f"[{inst_id}] Deep continuation top-3: "
        + ", ".join(f"{lbl}={m:.6f}" for m, lbl, _ in deep_candidates[:3]),
        flush=True,
    )

    # Exact active-set minimax polish (Proximal QP + HiGHS SLP) on top-2 finalists
    best_Us = None
    best_mu = float("inf")
    best_label = None
    for mu_d, label, Us_d in deep_candidates[:2]:
        Us_pol = active_set_minimax_polish(
            Us_d,
            n_lp_iters=50 if d <= 10 else 35,
            n_qp_iters=40 if d <= 10 else 25,
            eps_rel=0.008 if d <= 10 else 0.006,
            max_act=450 if d <= 10 else 400,
        )
        # One final ultra-sharp LSE + short SLP pass if it helps
        Us_pol2 = cayley_lbfgs_stage(Us_pol, beta=120000.0, maxiter=150, mode="lse")
        Us_pol2 = active_set_minimax_polish(
            Us_pol2,
            n_lp_iters=30 if d <= 10 else 20,
            n_qp_iters=15,
            eps_rel=0.004,
            max_act=400,
        )
        for cand in (Us_d, Us_pol, Us_pol2):
            cand_proj = [cand[0]] + [polar_project(U) for U in cand[1:]]
            _, mu_c = eval_unitaries(cand_proj)
            if mu_c < best_mu:
                best_mu = mu_c
                best_Us = cand_proj
                best_label = label

    u_err, mu_final = eval_unitaries(best_Us)
    stationarity = clarke_stationarity_check(best_Us, eps_rel=1e-3)
    elapsed = time.perf_counter() - t0
    print(
        f"[{inst_id}] FINAL ({best_label}): mu={mu_final:.6f} (u_err={u_err:.2e}, {elapsed:.1f}s) "
        f"stationarity={stationarity}",
        flush=True,
    )
    return best_Us, {
        "mu": mu_final,
        "max_unitarity_err": u_err,
        "best_seed": best_label,
        "runtime_s": elapsed,
        "stationarity": stationarity,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--no-update", action="store_true", help="Run without overwriting submissions/L3_challenger.json")
    args = parser.parse_args()

    l3_path = ROOT / "submissions" / "L3_challenger.json"
    warm_all = load_submission_unitaries(l3_path) if l3_path.exists() else {}

    t_total = time.perf_counter()
    final_unitaries = {}
    summary = {}
    improved_any = False

    for idx, (inst_id, (d, k)) in enumerate(INSTANCE_SPECS.items()):
        warm_Us = warm_all.get(inst_id)
        old_u_err, old_mu = eval_unitaries(warm_Us) if warm_Us is not None else (0.0, float("inf"))
        new_Us, info = solve_instance_minimax(inst_id, d, k, warm_Us, seed=args.seed + 1000 * idx)

        if info["mu"] < old_mu and info["max_unitarity_err"] <= 1e-12:
            final_unitaries[inst_id] = new_Us
            info["old_L3_mu"] = old_mu
            info["improved"] = True
            improved_any = True
        else:
            final_unitaries[inst_id] = warm_Us
            info["old_L3_mu"] = old_mu
            info["mu"] = old_mu
            info["max_unitarity_err"] = old_u_err
            info["improved"] = False
        summary[inst_id] = info

    total_elapsed = time.perf_counter() - t_total
    if improved_any and not args.no_update:
        save_submission(
            l3_path,
            tier="L3",
            instance_unitaries=final_unitaries,
            metadata={
                "solver": "solve_minimax.py:L3_riemannian_lbfgs_slp",
                "seed": args.seed,
                "runtime_s": total_elapsed,
                "stats": summary,
            },
        )
        print(f"\nUpdated {l3_path} in {total_elapsed:.2f}s.", flush=True)
    else:
        print(f"\nNo update written ({total_elapsed:.2f}s).", flush=True)

    print(json.dumps({"total_runtime_s": total_elapsed, "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
