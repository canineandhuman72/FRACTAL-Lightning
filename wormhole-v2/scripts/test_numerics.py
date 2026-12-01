#!/usr/bin/env python3
"""Numerical self-tests for the fitting code (run before stage 05; no model or image is needed).

Checks, on synthetic data with known answers:
  - ridge equals (X^T X + lambda I)^-1 X^T Y, with lambda = c * mean(diag(X^T X));
  - the effective degrees of freedom equal the trace of the ridge hat matrix;
  - PCR equals the pseudo-inverse of the rank-k truncation, and k is capped at the numerical rank;
  - Procrustes returns a semi-orthogonal map and the least-squares scale;
  - cosine helper, derangement (no fixed points, a permutation), and grouped folds (no scene on both sides).
Exit status is non-zero on any failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import importlib  # noqa: E402

fit = importlib.import_module("05_fit")
from common import rng_for  # noqa: E402


def check(name: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(f"FAILED: {name}")
    print(f"ok  {name}")


def main() -> None:
    rng = rng_for("unit_test")
    N, Ds, Dt = 400, 12, 7
    X = rng.standard_normal((N, Ds)) @ np.diag(np.linspace(3.0, 0.05, Ds))   # decaying spectrum
    Y = X @ rng.standard_normal((Ds, Dt)) + 0.3 * rng.standard_normal((N, Dt))
    S = fit.Solver(X)

    for c in (0.02, 2.0):
        lam = c * np.mean(np.diag(X.T @ X))
        W_ref = np.linalg.inv(X.T @ X + lam * np.eye(Ds)) @ X.T @ Y
        W, info = S.fit(Y, "ridge", c)
        check(f"ridge closed form, c={c}", np.allclose(W, W_ref, rtol=1e-9, atol=1e-10) and abs(info["lambda"] - lam) < 1e-12)

    lam = 2.0 * np.mean(np.diag(X.T @ X))
    e = S.eigvals_desc()
    hat_trace = np.trace(X @ np.linalg.inv(X.T @ X + lam * np.eye(Ds)) @ X.T)
    check("eff_df = sum e/(e+lambda) equals trace of the hat matrix", abs(np.sum(e / (e + lam)) - hat_trace) < 1e-8)

    U, Sv, Vt = np.linalg.svd(X, full_matrices=False)
    for k in (3, 8, 12):
        W, info = S.fit(Y, "pcr", k)
        Xk_pinv = Vt[:k].T @ np.diag(1.0 / Sv[:k]) @ U[:, :k].T
        check(f"PCR equals truncated pseudo-inverse, k={k}", np.allclose(W, Xk_pinv @ Y, rtol=1e-8, atol=1e-9)
              and info["rank_used"] == k)

    Xr = X[:, :5] @ rng.standard_normal((5, Ds))            # rank 5
    Sr = fit.Solver(Xr)
    _, info = Sr.fit(Y, "pcr", 16)
    check("PCR k=16 on a rank-5 matrix caps at rank 5", info["rank_used"] == 5 == Sr.rank())

    W, info = S.fit(Y, "procrustes", None)
    W0 = W / info["scale"]
    semi = np.allclose(W0.T @ W0, np.eye(Dt), atol=1e-9) if Ds >= Dt else np.allclose(W0 @ W0.T, np.eye(Ds), atol=1e-9)
    s_star = np.sum((X @ W0) * Y) / np.sum((X @ W0) ** 2)
    check("Procrustes W0 is semi-orthogonal", semi)
    check("Procrustes scale equals the least-squares scale", abs(info["scale"] - s_star) < 1e-9)

    P = rng.standard_normal((50, 9))
    check("cosine of a scaled copy is 1", np.allclose(fit.cos_rows(P, 2.0 * P), 1.0))
    d = fit.derangement(30, rng_for("d"))
    check("derangement is a permutation with no fixed points",
          not np.any(d == np.arange(30)) and sorted(d.tolist()) == list(range(30)))

    scenes = [f"s{i % 7}" for i in range(70)]
    folds, scheme = fit.make_folds(scenes, ("t",))
    te_all = np.concatenate([te for _, te in folds])
    check("5-fold: every record is held out exactly once", sorted(te_all.tolist()) == list(range(70)))
    check("5-fold: no scene on both sides of any split",
          all(not (set(np.array(scenes)[tr]) & set(np.array(scenes)[te])) for tr, te in folds))
    folds2, scheme2 = fit.make_folds(["a"] * 12 + ["b"] * 12, ("t",))
    check("two scenes use leave-one-scene-out", scheme2.startswith("leave-one-scene-out") and len(folds2) == 2)
    print("all numerical self-tests passed")


if __name__ == "__main__":
    main()
