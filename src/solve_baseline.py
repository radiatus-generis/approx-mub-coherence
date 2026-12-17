#!/usr/bin/env python3
"""Deterministic L0 (Haar extension) and L1 (structured baseline) generators."""

import json
import math
import time
from pathlib import Path

import numpy as np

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


def generate_l0(seed: int = 20261217):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    out = {}
    stats = {}
    for inst_id, (d, k) in INSTANCE_SPECS.items():
        Us = exact_mub_seed(d)
        while len(Us) < k:
            Us.append(polar_project(haar_unitary(d, rng)))
        u_err, mu = eval_unitaries(Us)
        out[inst_id] = Us
        stats[inst_id] = {"mu": mu, "max_unitarity_err": u_err}
    elapsed = time.perf_counter() - t0
    save_submission(
        ROOT / "submissions" / "L0_haar.json",
        tier="L0",
        instance_unitaries=out,
        metadata={"solver": "solve_baseline.py:L0_haar", "seed": seed, "runtime_s": elapsed, "stats": stats},
    )
    return stats, elapsed


def generate_l1(seed: int = 20261217):
    """Structured baseline: extend exact MUBs with best of deterministic chirp/Fourier + Haar candidates."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 1000)
    out = {}
    stats = {}
    for inst_id, (d, k) in INSTANCE_SPECS.items():
        seed_bases = exact_mub_seed(d)
        F = fourier_matrix(d)
        idx = np.arange(d, dtype=np.float64)

        best_Us = None
        best_mu = float("inf")

        # Deterministic chirp-Fourier candidates: D(a, b) @ F
        for a in range(1, d):
            for b in range(0, d, max(1, d // 4)):
                diag = np.exp(2j * np.pi * (a * idx * idx / (2.0 * d) + b * idx / d))
                cand = polar_project(np.diag(diag) @ F)
                Us = seed_bases + [cand]
                while len(Us) < k:
                    Us.append(polar_project(haar_unitary(d, rng)))
                _, mu = eval_unitaries(Us)
                if mu < best_mu:
                    best_mu = mu
                    best_Us = Us

        # Also check a small deterministic pool of Haar candidates
        for _ in range(32):
            Us = list(seed_bases)
            while len(Us) < k:
                Us.append(polar_project(haar_unitary(d, rng)))
            _, mu = eval_unitaries(Us)
            if mu < best_mu:
                best_mu = mu
                best_Us = Us

        u_err, mu = eval_unitaries(best_Us)
        out[inst_id] = best_Us
        stats[inst_id] = {"mu": mu, "max_unitarity_err": u_err}
    elapsed = time.perf_counter() - t0
    save_submission(
        ROOT / "submissions" / "L1_baseline.json",
        tier="L1",
        instance_unitaries=out,
        metadata={"solver": "solve_baseline.py:L1_structured", "seed": seed + 1000, "runtime_s": elapsed, "stats": stats},
    )
    return stats, elapsed


def main():
    l0_stats, t0 = generate_l0()
    l1_stats, t1 = generate_l1()
    print(f"L0 ({t0:.3f}s):", json.dumps(l0_stats))
    print(f"L1 ({t1:.3f}s):", json.dumps(l1_stats))


if __name__ == "__main__":
    main()
