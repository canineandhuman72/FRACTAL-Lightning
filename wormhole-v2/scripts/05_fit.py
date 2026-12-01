#!/usr/bin/env python3
"""Stage 05: all fits, cross-validation, held-out metrics, shuffled-pairing nulls and bootstrap (Sections 5-6).

For each unit (A seeds, B sizes, C sizes) and direction:
  - training rows = records x 64 tokens; X = residuals of the source model, Y = residuals of the target model;
  - settings: ridge c in {0.02, 0.2, 2, 20, 100}; PCR k in {16, 64, 256} (capped at rank); Procrustes, scale fitted;
  - cross-validation grouped by scene (5 folds; leave-one-scene-out when a set has fewer than 5 scenes),
    for every setting; the ridge penalty is chosen by the highest mean CV record cosine, within the training set;
  - held-out metrics on the shared test set: record cosine (1,600 records) and contrast cosine (800 pairs),
    both scored against the REAL held-out targets;
  - the same fit with each training record's Y taken from a different record (seeded derangement), for every setting.
All linear algebra is float64. Features were stored as float16 (stage 03).
Self-bridges (256M->256M, 500M->500M) are run for condition A only, as a pipeline check.

Interpretation choices (also in DEVIATIONS.md): null rows report train_cos and cv_cos against the shuffled
targets the fit was given; their held-out metrics use the real held-out targets.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA_DIR, DIRECTIONS, FEAT_DIR, MANIFEST_DIR, MODELS, MODEL_NAMES, N_BOOT,  # noqa: E402
                    N_FOLDS, N_TOKENS, PCR_K, RESULTS_DIR, RIDGE_C, STRENGTH, TINT_PALETTES, StageLog,
                    read_csv, rng_for, seed_everything, update_receipt_key, write_csv)

import numpy as np  # noqa: E402

LOG = StageLog("05_fit")
SETTINGS = [("ridge", c) for c in RIDGE_C] + [("pcr", k) for k in PCR_K] + [("procrustes", None)]
N_TEST_SCENES, N_TEST_RECORDS, N_PAIRS = 200, 1600, 800


def setting_name(method: str, param) -> str:
    if method == "ridge":
        return f"c={param:g}"
    if method == "pcr":
        return f"k={param}"
    return "scale_fitted"


class Solver:
    """Fits W (Ds x Dt) from rows X (N x Ds) and targets Y (N x Dt). Caches X-only quantities across targets."""

    def __init__(self, X: np.ndarray):
        self.X = X
        self.N, self.Ds = X.shape
        self.G = X.T @ X
        self.mean_diag = float(np.mean(np.diag(self.G)))
        self._svd = None
        self._eig = None

    def eigvals_desc(self) -> np.ndarray:
        if self._eig is None:
            self._eig = np.clip(np.linalg.eigvalsh(self.G), 0.0, None)[::-1].copy()
        return self._eig

    def svd(self):
        if self._svd is None:
            self._svd = np.linalg.svd(self.X, full_matrices=False)
        return self._svd

    def rank(self) -> int:
        _, S, _ = self.svd()
        tol = max(self.N, self.Ds) * np.finfo(np.float64).eps * S[0]   # numpy.linalg.matrix_rank convention
        return int(np.sum(S > tol))

    def fit(self, Y: np.ndarray, method: str, param):
        if method == "ridge":
            lam = param * self.mean_diag                                  # lambda = c * mean(diag(X^T X))
            W = np.linalg.solve(self.G + lam * np.eye(self.Ds), self.X.T @ Y)  # (X^T X + lambda I)^-1 X^T Y
            return W, {"lambda": lam}
        if method == "pcr":
            U, S, Vt = self.svd()
            k = min(param, self.rank())                                   # capped at X's rank
            W = Vt[:k].T @ ((U[:, :k].T @ Y) / S[:k, None])               # V_k S_k^-1 U_k^T Y
            return W, {"rank_used": k}
        if method == "procrustes":
            B = self.X.T @ Y                                              # X^T Y = U Sigma V^T ; W0 = U V^T
            U, _, Vt = np.linalg.svd(B, full_matrices=False)
            W0 = U @ Vt
            s = float(np.sum(W0 * B)) / float(np.trace(W0.T @ self.G @ W0))  # trace(W0^T X^T Y) / ||X W0||_F^2
            return s * W0, {"scale": s}
        raise ValueError(method)


def cos_rows(P: np.ndarray, A: np.ndarray) -> np.ndarray:
    num = np.sum(P * A, axis=1)
    den = np.linalg.norm(P, axis=1) * np.linalg.norm(A, axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def make_folds(scene_of: list[str], tags: tuple):
    uniq = sorted(set(scene_of))
    scenes = np.array(scene_of)
    if len(uniq) < N_FOLDS:
        groups = [[s] for s in uniq]
        scheme = f"leave-one-scene-out ({len(uniq)} folds)"
    else:
        perm = rng_for(*tags).permutation(len(uniq))
        groups = [[] for _ in range(N_FOLDS)]
        for j, idx in enumerate(perm):
            groups[j % N_FOLDS].append(uniq[idx])
        scheme = f"{N_FOLDS}-fold grouped by scene"
    folds = []
    for g in groups:
        te = np.where(np.isin(scenes, g))[0]
        tr = np.where(~np.isin(scenes, g))[0]
        assert len(te) > 0 and len(tr) > 0
        folds.append((tr, te))
    return folds, scheme


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    assert n >= 2
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def load_features(needed: set[str]) -> dict[str, dict[str, np.ndarray]]:
    feats = {}
    for name in MODEL_NAMES:
        d = {}
        for sha in needed:
            with np.load(FEAT_DIR / name / f"{sha}.npz") as z:
                d[sha] = z["post"]                                      # float16 (64, D)
        feats[name] = d
    return feats


def residuals(records: list[dict], feats: dict, name: str) -> np.ndarray:
    """Residual per record: features(tinted) - features(gray of the same scene), float64, (n, 64, D)."""
    out = np.empty((len(records), N_TOKENS, MODELS[name]["text_dim"]), dtype=np.float64)
    for i, r in enumerate(records):
        out[i] = (feats[name][r["tinted_sha256"]].astype(np.float64)
                  - feats[name][r["gray_sha256"]].astype(np.float64))
    return out


def main() -> None:
    t0 = time.time()
    seed_everything()
    images = read_csv(MANIFEST_DIR / "images.csv")
    records = read_csv(MANIFEST_DIR / "records.csv")
    conds = {r["unit"]: r for r in read_csv(MANIFEST_DIR / "conditions.csv")}
    needed = {r["tinted_sha256"] for r in records} | {r["gray_sha256"] for r in records}
    encodable = {r["sha256"] for r in images if r["encode"] == "1"}
    assert needed <= encodable, "records reference images that were not encoded"
    LOG(f"loading float16 features for {len(needed)} images x {len(MODEL_NAMES)} models")
    feats = load_features(needed)
    LOG("features loaded")

    by_unit = defaultdict(list)
    for r in records:
        by_unit[r["unit"]].append(r)

    # ------------------------------------------------------------ shared test set
    test_recs = by_unit["TEST"]
    test_scenes = sorted({r["scene_id"] for r in test_recs})
    assert len(test_scenes) == N_TEST_SCENES and len(test_recs) == N_TEST_RECORDS
    row_of = {(r["scene_id"], r["variant_key"]): i for i, r in enumerate(test_recs)}
    pair_i0, pair_i1, pair_meta = [], [], []     # scene-major: 4 pairs per scene (2 palettes x 2 strengths)
    for s in test_scenes:
        for pal in TINT_PALETTES:
            for pat in STRENGTH:
                i0, i1 = row_of[(s, f"{pat}|{pal}|a0")], row_of[(s, f"{pat}|{pal}|a1")]
                pair_i0.append(i0)
                pair_i1.append(i1)
                pair_meta.append({"scene_id": s, "palette": pal, "strength": pat,
                                  "domain": test_recs[i0]["domain"]})
    pair_i0, pair_i1 = np.array(pair_i0), np.array(pair_i1)
    assert len(pair_i0) == N_PAIRS
    test_res = {m: residuals(test_recs, feats, m) for m in MODEL_NAMES}
    test_dx = {m: test_res[m][pair_i0] - test_res[m][pair_i1] for m in MODEL_NAMES}   # F(a0) - F(a1) per pair
    boot_idx = rng_for("bootstrap").integers(0, N_TEST_SCENES, size=(N_BOOT, N_TEST_SCENES))
    LOG(f"test set: {len(test_recs)} records, {N_PAIRS} contrast pairs, {N_BOOT} bootstrap resamples")

    fit_rows, margin_rows, cv_rows, spec_rows, grp_rows, pair_lines = [], [], [], [], [], []
    unit_names = sorted((u for u in by_unit if u.startswith(("A_", "B_", "C_"))),
                        key=lambda u: (u[0], u))
    assert len(unit_names) == 27, len(unit_names)

    for unit in unit_names:
        recs = by_unit[unit]
        cmeta = conds[unit]
        n = len(recs)
        dirs = [(dn, src, tgt, "cross") for dn, (src, tgt) in DIRECTIONS.items()]
        if unit.startswith("A_"):
            dirs += [(f"{m}_to_{m}", m, m, "self") for m in MODEL_NAMES]
        scene_of = [r["scene_id"] for r in recs]
        for dname, src, tgt, bridge in dirs:
            Rs = residuals(recs, feats, src)                      # (n, 64, Ds)
            Rt = residuals(recs, feats, tgt)                      # (n, 64, Dt)
            Ds, Dt = Rs.shape[2], Rt.shape[2]
            X = Rs.reshape(n * N_TOKENS, Ds)
            perm = derangement(n, rng_for("null", unit, src, tgt, bridge))
            Rt_null = Rt[perm]                                    # record i takes record perm[i]'s token rows
            folds, scheme = make_folds(scene_of, ("folds", unit, src, tgt, bridge))
            LOG(f"{unit} {dname} ({bridge}): n={n} records, rows={n * N_TOKENS}, Ds={Ds}, Dt={Dt}, CV={scheme}")

            # ---- cross-validation for every setting, real and null targets
            cv_rec = {(m, p, nl): np.zeros(n) for m, p in SETTINGS for nl in (False, True)}
            for tr, te in folds:
                rows_tr = (tr[:, None] * N_TOKENS + np.arange(N_TOKENS)).ravel()
                solver = Solver(X[rows_tr])                 # design matrix is shared by real and null targets
                for nl in (False, True):
                    Yrec = Rt_null if nl else Rt
                    Ytr = Yrec[tr].reshape(-1, Dt)
                    for m, p in SETTINGS:
                        W, _ = solver.fit(Ytr, m, p)
                        pred = (Rs[te] @ W).reshape(len(te), -1)
                        cv_rec[(m, p, nl)][te] = cos_rows(pred, Yrec[te].reshape(len(te), -1))
            cv_sum = {k: float(np.mean(v)) for k, v in cv_rec.items()}
            ridge_cv = {c: cv_sum[("ridge", c, False)] for c in RIDGE_C}
            c_chosen = max(RIDGE_C, key=lambda c: (ridge_cv[c], -c))    # highest CV cosine; ties -> smaller c
            cv_rows.append(dict(unit=unit, condition=cmeta["condition"], seed=cmeta["seed"], direction=dname,
                                bridge=bridge, cv_scheme=scheme, n_folds=len(folds), n_records=n,
                                c_chosen=c_chosen, **{f"cv_cos_c{c:g}": round(ridge_cv[c], 6) for c in RIDGE_C}))

            # ---- full-training-set fits, real and null
            full = Solver(X)
            eig = full.eigvals_desc()
            spec_rows.append(dict(unit=unit, condition=cmeta["condition"], seed=cmeta["seed"], direction=dname,
                                  bridge=bridge, n_rows=n * N_TOKENS, n_features=Ds,
                                  participation_ratio=float(eig.sum() ** 2 / np.sum(eig ** 2)),
                                  numerical_rank=full.rank(),
                                  top50_eigenvalues=";".join(f"{v:.6g}" for v in eig[:50])))
            results = {}
            for nl in (False, True):
                Yrec = Rt_null if nl else Rt
                Yfull = Yrec.reshape(n * N_TOKENS, Dt)
                for m, p in SETTINGS:
                    W, info = full.fit(Yfull, m, p)
                    train_cos = cos_rows((Rs @ W).reshape(n, -1), Yrec.reshape(n, -1))
                    rec_cos = cos_rows((test_res[src] @ W).reshape(N_TEST_RECORDS, -1),
                                       test_res[tgt].reshape(N_TEST_RECORDS, -1))
                    pred_dx = (test_dx[src] @ W).reshape(N_PAIRS, -1)
                    dy = test_dx[tgt].reshape(N_PAIRS, -1)
                    pair_cos = cos_rows(pred_dx, dy)
                    norm_ratio = np.linalg.norm(pred_dx, axis=1) / np.linalg.norm(dy, axis=1)
                    scene_means = pair_cos.reshape(N_TEST_SCENES, 4).mean(axis=1)
                    boot = scene_means[boot_idx].mean(axis=1)
                    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
                    results[(m, p, nl)] = dict(
                        train_cos=float(train_cos.mean()), rec_cos=float(rec_cos.mean()),
                        contrast=float(pair_cos.mean()), contrast_median=float(np.median(pair_cos)),
                        ci_lo=float(ci_lo), ci_hi=float(ci_hi), norm_ratio=float(norm_ratio.mean()),
                        scene_means=scene_means, pair_cos=pair_cos, norm_ratio_pair=norm_ratio, info=info,
                        eff_df=(float(np.sum(eig / (eig + info["lambda"]))) if m == "ridge" else ""))
            for (m, p, nl), r in results.items():
                st = setting_name(m, p)
                fit_rows.append(dict(
                    unit=unit, condition=cmeta["condition"], seed=cmeta["seed"], param=cmeta["param"],
                    direction=dname, bridge=bridge, source_model=src, target_model=tgt,
                    n_scenes=cmeta["n_scenes"], n_records=n, n_rows=n * N_TOKENS, cv_scheme=scheme,
                    method=m, setting=st, null=nl,
                    cv_chosen=bool(m == "ridge" and p == c_chosen and not nl),
                    train_cos=r["train_cos"], cv_cos=cv_sum[(m, p, nl)],
                    heldout_record_cos=r["rec_cos"], heldout_contrast_cos=r["contrast"],
                    heldout_contrast_median=r["contrast_median"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                    norm_ratio=r["norm_ratio"], eff_df=r["eff_df"], rank_used=r["info"].get("rank_used", ""),
                    lambda_value=r["info"].get("lambda", ""), procrustes_scale=r["info"].get("scale", ""),
                    n_pairs=N_PAIRS, n_test_records=N_TEST_RECORDS))
                # group breakdowns and pair-level values
                for gtype in ("palette", "strength", "domain"):
                    for gval in sorted({pm[gtype] for pm in pair_meta}):
                        sel = np.array([pm[gtype] == gval for pm in pair_meta])
                        grp_rows.append(dict(unit=unit, condition=cmeta["condition"], seed=cmeta["seed"],
                                             direction=dname, bridge=bridge, method=m, setting=st, null=nl,
                                             group_type=gtype, group=gval, n_pairs=int(sel.sum()),
                                             heldout_contrast_cos=float(r["pair_cos"][sel].mean()),
                                             norm_ratio=float(r["norm_ratio_pair"][sel].mean())))
                for pi, pm in enumerate(pair_meta):
                    pair_lines.append(f"{unit},{dname},{bridge},{m},{st},{int(nl)},{pi},{pm['scene_id']},"
                                      f"{pm['palette']},{pm['strength']},{r['pair_cos'][pi]:.8f},"
                                      f"{r['norm_ratio_pair'][pi]:.8f}")

            # ---- shuffled-pairing null margin, paired by test scene (Section 6)
            for m, p in SETTINGS:
                real, nul = results[(m, p, False)], results[(m, p, True)]
                diff = real["scene_means"] - nul["scene_means"]
                mb = diff[boot_idx].mean(axis=1)
                m_lo, m_hi = np.percentile(mb, [2.5, 97.5])
                margin_rows.append(dict(
                    unit=unit, condition=cmeta["condition"], seed=cmeta["seed"], direction=dname, bridge=bridge,
                    method=m, setting=setting_name(m, p),
                    real_heldout_contrast=real["contrast"], null_heldout_contrast=nul["contrast"],
                    null_margin=float(diff.mean()), margin_ci_lo=float(m_lo), margin_ci_hi=float(m_hi),
                    margin_ci_includes_zero=bool(m_lo <= 0.0 <= m_hi)))
            LOG(f"  done {unit} {dname}: CV-chosen c = {c_chosen:g}")

    # ------------------------------------------------------------ outputs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fit_fields = ["unit", "condition", "seed", "param", "direction", "bridge", "source_model", "target_model",
                  "n_scenes", "n_records", "n_rows", "cv_scheme", "method", "setting", "null", "cv_chosen",
                  "train_cos", "cv_cos", "heldout_record_cos", "heldout_contrast_cos", "heldout_contrast_median",
                  "ci_lo", "ci_hi", "norm_ratio", "eff_df", "rank_used", "lambda_value", "procrustes_scale",
                  "n_pairs", "n_test_records"]
    write_csv(RESULTS_DIR / "fits.csv", fit_rows, fit_fields)
    write_csv(RESULTS_DIR / "null_margins.csv", margin_rows)
    write_csv(RESULTS_DIR / "cv_choices.csv", cv_rows)
    write_csv(RESULTS_DIR / "spectra.csv", spec_rows)
    write_csv(RESULTS_DIR / "breakdown_palette_strength_domain.csv", grp_rows)
    det = DATA_DIR / "fit_details"
    det.mkdir(parents=True, exist_ok=True)
    with open(det / "pair_level_contrast_cos.csv", "w", encoding="utf-8") as f:
        f.write("unit,direction,bridge,method,setting,null,pair_index,scene_id,palette,strength,"
                "contrast_cos,norm_ratio\n")
        f.write("\n".join(pair_lines) + "\n")
    update_receipt_key("timing_s", "05_fit", round(time.time() - t0, 1))
    update_receipt_key("counts", "fit_rows", len(fit_rows))
    update_receipt_key("counts", "margin_rows", len(margin_rows))
    LOG(f"wrote {len(fit_rows)} fit rows, {len(margin_rows)} margin rows, {len(cv_rows)} CV rows")
    LOG("stage 05 done")


if __name__ == "__main__":
    main()
