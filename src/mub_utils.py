"""Shared MUB seed constructions, evaluation, and JSON encoding utilities."""

import json
import math
from pathlib import Path

import numpy as np

BENCHMARK_ID = "approx-mub-coherence-v1"

INSTANCE_SPECS = {
    "easy_d6_k4": (6, 4),
    "med_d10_k4": (10, 4),
    "hard_d12_k6": (12, 6),
}


def fourier_matrix(d: int) -> np.ndarray:
    """Normalized d x d discrete Fourier transform matrix."""
    w = np.exp(2j * np.pi / d)
    j = np.arange(d)[:, None]
    k = np.arange(d)[None, :]
    return (w ** (j * k)) / np.sqrt(d)


def mub_d2():
    """Three exact MUBs in C^2: I_2, H_2, S H_2."""
    I = np.eye(2, dtype=np.complex128)
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    S = np.diag([1.0, 1j])
    return [I, H, S @ H]


def mub_prime_odd(p: int):
    """p+1 exact MUBs in odd prime dimension p via Weyl-Heisenberg quadratic phases."""
    w = np.exp(2j * np.pi / p)
    F = fourier_matrix(p)
    bases = [np.eye(p, dtype=np.complex128)]
    idx = np.arange(p)
    for r in range(p):
        diag = w ** (r * (idx * (idx - 1) // 2))
        bases.append(np.diag(diag) @ F)
    return bases


def exact_mub_seed(d: int):
    """Return maximal known exact MUBs for d in {6, 10, 12} (including I_d at index 0)."""
    if d == 6:
        m2 = mub_d2()
        m3 = mub_prime_odd(3)
        return [np.kron(m2[i], m3[i]) for i in range(3)]
    if d == 10:
        m2 = mub_d2()
        m5 = mub_prime_odd(5)
        return [np.kron(m2[i], m5[i]) for i in range(3)]
    if d == 12:
        # Verified d=12, k=5 phased H4 x F3 MUBs from PC-000259 (cyclotomic order 6)
        H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
        H4 = np.kron(H2, H2)
        F3 = fourier_matrix(3)
        B0 = np.kron(H4, F3)
        exponents = [
            [0, 0, 2, 0, 0, 4, 0, 0, 2, 3, 3, 1],
            [0, 0, 0, 0, 2, 4, 1, 5, 3, 4, 0, 4],
            [0, 0, 2, 0, 2, 0, 1, 5, 5, 1, 3, 3],
        ]
        bases = [np.eye(12, dtype=np.complex128), B0]
        for exp_vec in exponents:
            diag = np.exp(1j * np.pi / 3.0 * np.asarray(exp_vec, dtype=np.float64))
            bases.append(np.diag(diag) @ B0)
        return bases
    raise ValueError(f"Unsupported dimension d={d}")


def polar_project(X: np.ndarray) -> np.ndarray:
    """Nearest unitary matrix to X in Frobenius norm via SVD polar decomposition."""
    W, _, Vh = np.linalg.svd(X, full_matrices=False)
    return W @ Vh


def haar_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-random unitary matrix in U(d) via QR with phase normalization."""
    Z = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    Q, R = np.linalg.qr(Z)
    diag = np.diag(R)
    phases = np.where(np.abs(diag) > 0, diag / np.abs(diag), 1.0 + 0j)
    return Q * phases[None, :]


def eval_unitaries(unitaries):
    """Return (max_unitarity_err, mu) for a list of d x d unitary matrices."""
    d = unitaries[0].shape[0]
    eye = np.eye(d, dtype=np.complex128)
    max_u_err = max(float(np.max(np.abs(U.conj().T @ U - eye))) for U in unitaries)
    mu = 0.0
    for a in range(len(unitaries)):
        for b in range(a + 1, len(unitaries)):
            overlap = float(np.max(np.abs(unitaries[a].conj().T @ unitaries[b])))
            if overlap > mu:
                mu = overlap
    return max_u_err, mu


def encode_basis(U: np.ndarray):
    """Encode U[row, col] as [column][row][re, im] nested Python lists."""
    d = U.shape[0]
    out = []
    for c in range(d):
        col = []
        for r in range(d):
            val = U[r, c]
            col.append([float(val.real), float(val.imag)])
        out.append(col)
    return out


def save_submission(path: Path, tier: str, instance_unitaries: dict, metadata: dict):
    """Write a schema-compliant approx-mub-coherence-v1 submission JSON."""
    instances_payload = {}
    for inst_id, (d, k) in INSTANCE_SPECS.items():
        Us = instance_unitaries[inst_id]
        assert len(Us) == k, f"{inst_id}: expected {k} bases, got {len(Us)}"
        # Include standard basis explicitly if Us[0] is not I_d, else omit I_d
        is_std = np.allclose(Us[0], np.eye(d, dtype=np.complex128), atol=1e-14)
        raw_list = Us[1:] if is_std else Us
        instances_payload[inst_id] = {
            "dimension": d,
            "num_bases": k,
            "include_standard_basis": bool(is_std),
            "bases": [encode_basis(U) for U in raw_list],
        }

    payload = {
        "benchmark": BENCHMARK_ID,
        "tier": tier,
        "instances": instances_payload,
        "metadata": metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
