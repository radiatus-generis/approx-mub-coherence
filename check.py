#!/usr/bin/env python3
"""Deterministic verifier for approx-mub-coherence-v1.

Modes:
  1. Single submission verification:
       python3 check.py SUBMISSION_JSON [--mpmath] [--tol 1e-12]

  2. Full L0->L3 ladder monotonicity & verification check:
       python3 check.py --ladder L0.json L1.json L2.json L3.json [--mpmath] [--tol 1e-12]
"""

import json
import math
import os
import stat
import sys
from pathlib import Path

import numpy as np

BENCHMARK_ID = "approx-mub-coherence-v1"
MAX_FILE_BYTES = 10 << 20  # 10 MiB
DEFAULT_TOL = 1e-12
MPMATH_DPS = 50
MPMATH_AGREEMENT_TOL = 1e-13

INSTANCES = {
    "easy_d6_k4": (6, 4),
    "med_d10_k4": (10, 4),
    "hard_d12_k6": (12, 6),
}

# Tier thresholds on mean normalized coherence: (1/3) sum_i sqrt(d_i) * mu_i
# Will be calibrated tightly against verified L0-L3 submissions.
TIER_THRESHOLDS = {
    "L3": 1.15,
    "L2": 1.35,
    "L1": 1.95,
    "L0": 3.50,
}


class InvalidSubmission(ValueError):
    """Raised when a submission violates schema, finiteness, or unitarity rules."""


def reject_constant(token):
    raise InvalidSubmission(f"Non-finite JSON constant '{token}' is not allowed.")


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InvalidSubmission("Duplicate JSON object key.")
    return result


def read_submission_json(path: Path):
    flags = os.O_RDONLY | os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise InvalidSubmission(f"{path} must be a regular file.")
        if st.st_size > MAX_FILE_BYTES:
            raise InvalidSubmission(f"{path} exceeds {MAX_FILE_BYTES} bytes.")
        raw = f.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise InvalidSubmission(f"{path} exceeds {MAX_FILE_BYTES} bytes.")
    return json.loads(
        raw.decode("utf-8"),
        parse_constant=reject_constant,
        object_pairs_hook=unique_object,
    )


def validate_real_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise InvalidSubmission(f"Expected real number, got {type(x).__name__}.")
    if not math.isfinite(float(x)):
        raise InvalidSubmission("Non-finite floating point value.")


def parse_instance_unitaries(inst_id: str, inst_data: dict, d: int, k: int):
    if not isinstance(inst_data, dict):
        raise InvalidSubmission(f"Instance {inst_id} must be a JSON object.")
    if inst_data.get("dimension") != d:
        raise InvalidSubmission(f"Instance {inst_id} dimension must be {d}.")
    if inst_data.get("num_bases") != k:
        raise InvalidSubmission(f"Instance {inst_id} num_bases must be {k}.")

    include_std = inst_data.get("include_standard_basis", True)
    if not isinstance(include_std, bool):
        raise InvalidSubmission(f"Instance {inst_id} include_standard_basis must be boolean.")

    raw_bases = inst_data.get("bases")
    expected_len = k - 1 if include_std else k
    if not isinstance(raw_bases, list) or len(raw_bases) != expected_len:
        raise InvalidSubmission(
            f"Instance {inst_id} expected {expected_len} bases (include_standard_basis={include_std}), "
            f"got {len(raw_bases) if isinstance(raw_bases, list) else type(raw_bases).__name__}."
        )

    unitaries = []
    if include_std:
        unitaries.append(np.eye(d, dtype=np.complex128))

    for b_idx, basis in enumerate(raw_bases):
        if not isinstance(basis, list) or len(basis) != d:
            raise InvalidSubmission(f"{inst_id} basis {b_idx} must have {d} columns.")
        for col in basis:
            if not isinstance(col, list) or len(col) != d:
                raise InvalidSubmission(f"{inst_id} basis {b_idx} column must have {d} entries.")
            for entry in col:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise InvalidSubmission(f"{inst_id} basis {b_idx} entry must be [re, im].")
                validate_real_number(entry[0])
                validate_real_number(entry[1])

        arr = np.asarray(basis, dtype=np.float64)
        # Encoded as [column][row][re, im] -> U[row, col]
        U = (arr[:, :, 0] + 1j * arr[:, :, 1]).T
        if not np.all(np.isfinite(U)):
            raise InvalidSubmission(f"{inst_id} basis {b_idx} has non-finite entries.")
        unitaries.append(U)

    return unitaries


def evaluate_instance_numpy(unitaries, d: int):
    eye = np.eye(d, dtype=np.complex128)
    max_u_err = 0.0
    for U in unitaries:
        err = float(np.max(np.abs(U.conj().T @ U - eye)))
        if err > max_u_err:
            max_u_err = err

    mu = 0.0
    for a in range(len(unitaries)):
        for b in range(a + 1, len(unitaries)):
            overlap = float(np.max(np.abs(unitaries[a].conj().T @ unitaries[b])))
            if overlap > mu:
                mu = overlap

    floor = 1.0 / math.sqrt(d)
    norm_coh = math.sqrt(d) * mu
    return {
        "dimension": d,
        "num_bases": len(unitaries),
        "welch_floor": floor,
        "mu": mu,
        "normalized_coherence": norm_coh,
        "excess_above_floor": mu - floor,
        "max_unitarity_err": max_u_err,
    }


def evaluate_instance_mpmath(inst_data: dict, d: int, tol: float):
    import mpmath as mp

    mp.mp.dps = MPMATH_DPS
    include_std = inst_data.get("include_standard_basis", True)
    raw_bases = inst_data["bases"]

    unitaries = []
    if include_std:
        eye = [[mp.mpc(1, 0) if r == c else mp.mpc(0, 0) for c in range(d)] for r in range(d)]
        unitaries.append(eye)

    for basis in raw_bases:
        U = [[None] * d for _ in range(d)]
        for c in range(d):
            for r in range(d):
                re = mp.mpf(repr(float(basis[c][r][0])))
                im = mp.mpf(repr(float(basis[c][r][1])))
                U[r][c] = mp.mpc(re, im)
        unitaries.append(U)

    max_u_err = mp.mpf("0")
    for U in unitaries:
        for j in range(d):
            for l in range(d):
                ip = mp.fsum(mp.conj(U[r][j]) * U[r][l] for r in range(d))
                target = mp.mpf("1") if j == l else mp.mpf("0")
                err = abs(ip - target)
                if err > max_u_err:
                    max_u_err = err

    max_mu = mp.mpf("0")
    k = len(unitaries)
    for a in range(k):
        Ua = unitaries[a]
        for b in range(a + 1, k):
            Ub = unitaries[b]
            for j in range(d):
                for l in range(d):
                    ip = abs(mp.fsum(mp.conj(Ua[r][j]) * Ub[r][l] for r in range(d)))
                    if ip > max_mu:
                        max_mu = ip

    return {
        "dps": MPMATH_DPS,
        "mpmath_max_unitarity_err": float(max_u_err),
        "mpmath_mu": float(max_mu),
        "mpmath_unitarity_pass": bool(max_u_err <= mp.mpf(repr(tol))),
    }


def classify_tier(mean_norm_coh: float, valid: bool) -> str:
    if not valid:
        return "INVALID"
    if mean_norm_coh <= TIER_THRESHOLDS["L3"]:
        return "L3"
    if mean_norm_coh <= TIER_THRESHOLDS["L2"]:
        return "L2"
    if mean_norm_coh <= TIER_THRESHOLDS["L1"]:
        return "L1"
    return "L0"


def verify_submission(path: Path, tol: float = DEFAULT_TOL, use_mpmath: bool = False):
    data = read_submission_json(path)
    if not isinstance(data, dict):
        raise InvalidSubmission("Top-level JSON must be an object.")
    if data.get("benchmark") != BENCHMARK_ID:
        raise InvalidSubmission(f"Expected benchmark '{BENCHMARK_ID}'.")

    instances = data.get("instances")
    if not isinstance(instances, dict) or set(instances.keys()) != set(INSTANCES.keys()):
        raise InvalidSubmission(f"instances must contain exact keys {sorted(INSTANCES.keys())}.")

    per_instance = {}
    all_valid = True
    max_u_err_overall = 0.0
    norm_cohs = []

    for inst_id, (d, k) in INSTANCES.items():
        inst_data = instances[inst_id]
        unitaries = parse_instance_unitaries(inst_id, inst_data, d, k)
        res = evaluate_instance_numpy(unitaries, d)
        inst_valid = res["max_unitarity_err"] <= tol and math.isfinite(res["mu"])

        if use_mpmath:
            mp_res = evaluate_instance_mpmath(inst_data, d, tol)
            u_diff = abs(mp_res["mpmath_max_unitarity_err"] - res["max_unitarity_err"])
            mu_diff = abs(mp_res["mpmath_mu"] - res["mu"])
            mp_res["mpmath_agreement_pass"] = bool(
                u_diff <= MPMATH_AGREEMENT_TOL and mu_diff <= MPMATH_AGREEMENT_TOL
            )
            res["mpmath"] = mp_res
            inst_valid = inst_valid and mp_res["mpmath_unitarity_pass"] and mp_res["mpmath_agreement_pass"]

        res["valid"] = inst_valid
        if not inst_valid:
            all_valid = False
        if res["max_unitarity_err"] > max_u_err_overall:
            max_u_err_overall = res["max_unitarity_err"]
        norm_cohs.append(res["normalized_coherence"])
        per_instance[inst_id] = res

    mean_norm_coh = sum(norm_cohs) / len(norm_cohs)
    milestone = classify_tier(mean_norm_coh, all_valid)

    return {
        "valid": all_valid,
        "benchmark": BENCHMARK_ID,
        "file": str(path),
        "declared_tier": data.get("tier"),
        "milestone": milestone,
        "objective": mean_norm_coh if all_valid else None,
        "max_unitarity_err": max_u_err_overall,
        "tolerance": tol,
        "improves_record": bool(all_valid and milestone == "L3"),
        "instances": per_instance,
        "message": (
            f"Verified {milestone} submission: mean sqrt(d)*mu = {mean_norm_coh:.6f}, "
            f"max unitarity err = {max_u_err_overall:.3e}."
            if all_valid
            else f"Verification failed (max unitarity err = {max_u_err_overall:.3e} > tol={tol:.1e})."
        ),
    }


def main():
    args = sys.argv[1:]
    use_mpmath = "--mpmath" in args
    tol = DEFAULT_TOL
    if "--tol" in args:
        idx = args.index("--tol")
        if idx + 1 >= len(args):
            print(json.dumps({"valid": False, "message": "Missing value after --tol"}))
            sys.exit(1)
        tol = float(args[idx + 1])

    if "--ladder" in args:
        idx = args.index("--ladder")
        ladder_files = [
            a for a in args[idx + 1 :]
            if a not in ("--mpmath", "--tol") and a != str(tol)
        ]
        # Filter out the value right after --tol if --tol came after --ladder
        cleaned = []
        skip_next = False
        for a in args[idx + 1 :]:
            if skip_next:
                skip_next = False
                continue
            if a == "--tol":
                skip_next = True
                continue
            if a == "--mpmath":
                continue
            cleaned.append(a)
        ladder_files = cleaned

        results = []
        for fpath in ladder_files:
            try:
                results.append(verify_submission(Path(fpath), tol=tol, use_mpmath=use_mpmath))
            except Exception as exc:
                results.append({"valid": False, "file": fpath, "message": f"{type(exc).__name__}: {exc}"})

        all_valid = all(r.get("valid", False) for r in results)
        monotonic = True
        monotonic_details = {}
        if all_valid and len(results) >= 2:
            for inst_id in INSTANCES:
                mus = [r["instances"][inst_id]["mu"] for r in results]
                is_strict = all(mus[i] > mus[i + 1] for i in range(len(mus) - 1))
                monotonic_details[inst_id] = {"mus": mus, "strictly_decreasing": is_strict}
                if not is_strict:
                    monotonic = False
        else:
            monotonic = False

        out = {
            "valid": all_valid and monotonic,
            "strictly_monotonic": monotonic,
            "monotonic_details": monotonic_details,
            "tiers": results,
        }
        print(json.dumps(out, indent=2, allow_nan=False))
        sys.exit(0 if out["valid"] else 1)

    pos_args = []
    skip_next = False
    for a in args:
        if skip_next:
            skip_next = False
            continue
        if a == "--tol":
            skip_next = True
            continue
        if a == "--mpmath":
            continue
        pos_args.append(a)

    if len(pos_args) != 1:
        print(json.dumps({"valid": False, "message": "Usage: python3 check.py SUBMISSION_JSON [--mpmath] [--tol 1e-12]"}))
        sys.exit(1)

    try:
        res = verify_submission(Path(pos_args[0]), tol=tol, use_mpmath=use_mpmath)
    except Exception as exc:
        res = {"valid": False, "message": f"{type(exc).__name__}: {exc}"}

    print(json.dumps(res, indent=2, allow_nan=False))
    sys.exit(0 if res.get("valid", False) else 1)


if __name__ == "__main__":
    main()
