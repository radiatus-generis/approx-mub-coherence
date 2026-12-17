#!/usr/bin/env python3
"""Multi-start Riemannian minimax solver for approx-mub-coherence-v1 (L2 and L3 tiers)."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mub_utils import (
    INSTANCE_SPECS,
    eval_unitaries,
    exact_mub_seed,
    haar_unitary,
    polar_project,
    save_submission,
)

ROOT = Path(__file__).resolve().parent.parent


def smooth_loss_and_riem_grad(Us, beta: float):
    """Compute log-sum-exp minimax loss on |<u_{a,j}|u_{b,l}>|^2 and Riemannian gradients on U(d)."""
    k = len(Us)
    overlaps_sq = {}
    G_dict = {}
    max_sq = 0.0

    for a in range(k):
        for b in range(a + 1, k):
            G = Us[a].conj().T @ Us[b]
            M = G.real * G.real + G.imag * G.imag
            G_dict[(a, b)] = G
            overlaps_sq[(a, b)] = M
            m_ab = float(np.max(M))
            if m_ab > max_sq:
                max_sq = m_ab

    exp_terms = {}
    total_sum = 0.0
    for key, M in overlaps_sq.items():
        E = np.exp(beta * (M - max_sq))
        exp_terms[key] = E
        total_sum += float(np.sum(E))

    loss = max_sq + np.log(total_sum) / beta

    # Euclidean gradients for a = 1..k-1 (U_0 = I_d is fixed)
    euc_grads = [np.zeros_like(Us[a]) for a in range(k)]
    for (a, b), G in G_dict.items():
        W = exp_terms[(a, b)] / total_sum
        C = W * G
        if a > 0:
            euc_grads[a] += 2.0 * (Us[b] @ C.conj().T)
        euc_grads[b] += 2.0 * (Us[a] @ C)

    # Project onto tangent space T_{U_a} U(d): grad = 0.5 * (E - U E^H U)
    riem_grads = [None] * k
    for a in range(1, k):
        E = euc_grads[a]
        U = Us[a]
        riem_grads[a] = 0.5 * (E - U @ (E.conj().T @ U))

    return float(loss), float(np.sqrt(max_sq)), riem_grads


def optimize_instance(d: int, k: int, restarts: int, beta_schedule, steps_per_beta: int, seed: int):
    rng = np.random.default_rng(seed)
    seed_bases = exact_mub_seed(d)

    best_Us = None
    best_mu = float("inf")

    for r_idx in range(restarts):
        # First restart: exact MUB seed + small perturbation on seed_bases[1:] and Haar for new bases
        # Subsequent restarts: mix of perturbed exact MUBs and full Haar
        Us = [seed_bases[0].copy()]
        if r_idx == 0:
            for a in range(1, k):
                if a < len(seed_bases):
                    Us.append(seed_bases[a].copy())
                else:
                    Us.append(polar_project(haar_unitary(d, rng)))
        elif r_idx < restarts // 2:
            eps = 0.15 * (1.0 + 0.5 * r_idx)
            for a in range(1, k):
                if a < len(seed_bases):
                    noise = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
                    Us.append(polar_project(seed_bases[a] + eps * noise / np.sqrt(d)))
                else:
                    Us.append(polar_project(haar_unitary(d, rng)))
        else:
            for a in range(1, k):
                Us.append(polar_project(haar_unitary(d, rng)))

        # Riemannian Adam + Armijo polish across beta continuation
        m_buf = [np.zeros((d, d), dtype=np.complex128) for _ in range(k)]
        v_buf = [np.zeros((d, d), dtype=np.float64) for _ in range(k)]
        t_step = 0

        for beta in beta_schedule:
            lr = 0.08 if beta <= 100 else (0.04 if beta <= 500 else 0.015)
            for _ in range(steps_per_beta):
                t_step += 1
                _, mu_cur, grads = smooth_loss_and_riem_grad(Us, beta)
                if mu_cur < best_mu:
                    best_mu = mu_cur
                    best_Us = [U.copy() for U in Us]

                b1, b2, eps_adam = 0.9, 0.999, 1e-8
                for a in range(1, k):
                    g = grads[a]
                    m_buf[a] = b1 * m_buf[a] + (1.0 - b1) * g
                    v_buf[a] = b2 * v_buf[a] + (1.0 - b2) * float(np.sum(np.abs(g) ** 2))
                    m_hat = m_buf[a] / (1.0 - b1 ** t_step)
                    v_hat = v_buf[a] / (1.0 - b2 ** t_step)
                    step_dir = m_hat / (np.sqrt(v_hat) + eps_adam)
                    Us[a] = polar_project(Us[a] - lr * step_dir)

        # Final Armijo backtracking polish at high beta
        beta_polish = beta_schedule[-1] * 2.0
        for _ in range(40):
            loss_cur, mu_cur, grads = smooth_loss_and_riem_grad(Us, beta_polish)
            if mu_cur < best_mu:
                best_mu = mu_cur
                best_Us = [U.copy() for U in Us]
            gnorm2 = sum(float(np.sum(np.abs(grads[a]) ** 2)) for a in range(1, k))
            if gnorm2 < 1e-16:
                break
            alpha = 0.2
            accepted = False
            for _ in range(10):
                cand = [Us[0]] + [polar_project(Us[a] - alpha * grads[a]) for a in range(1, k)]
                loss_cand, mu_cand, _ = smooth_loss_and_riem_grad(cand, beta_polish)
                if loss_cand < loss_cur - 1e-4 * alpha * gnorm2:
                    Us = cand
                    if mu_cand < best_mu:
                        best_mu = mu_cand
                        best_Us = [U.copy() for U in Us]
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

    # Final polar projection for exact unitarity
    best_Us = [best_Us[0]] + [polar_project(U) for U in best_Us[1:]]
    u_err, mu_final = eval_unitaries(best_Us)
    return best_Us, u_err, mu_final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["L2", "L3"], required=True)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()

    if args.tier == "L2":
        restarts = 3
        beta_schedule = [25.0, 100.0]
        steps_per_beta = 60
        out_path = ROOT / "submissions" / "L2_challenger.json"
    else:
        restarts = 12
        beta_schedule = [25.0, 100.0, 400.0, 1500.0]
        steps_per_beta = 120
        out_path = ROOT / "submissions" / "L3_challenger.json"

    t0 = time.perf_counter()
    out = {}
    stats = {}
    for idx, (inst_id, (d, k)) in enumerate(INSTANCE_SPECS.items()):
        t_inst = time.perf_counter()
        Us, u_err, mu = optimize_instance(
            d=d,
            k=k,
            restarts=restarts,
            beta_schedule=beta_schedule,
            steps_per_beta=steps_per_beta,
            seed=args.seed + 100 * idx + (0 if args.tier == "L2" else 5000),
        )
        out[inst_id] = Us
        stats[inst_id] = {
            "mu": mu,
            "max_unitarity_err": u_err,
            "runtime_s": time.perf_counter() - t_inst,
        }

    elapsed = time.perf_counter() - t0
    save_submission(
        out_path,
        tier=args.tier,
        instance_unitaries=out,
        metadata={
            "solver": f"solve_challenger.py:{args.tier}",
            "seed": args.seed,
            "restarts": restarts,
            "beta_schedule": beta_schedule,
            "steps_per_beta": steps_per_beta,
            "runtime_s": elapsed,
            "stats": stats,
        },
    )
    print(f"{args.tier} ({elapsed:.3f}s):", json.dumps(stats))


if __name__ == "__main__":
    main()
