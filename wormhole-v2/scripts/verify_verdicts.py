#!/usr/bin/env python3
"""Independent check of the Section 9 verdicts.

Reads only results/fits.csv, results/null_margins.csv, results/cv_choices.csv and receipt.json, and recomputes
every verdict input with its own code (it does not import 06_report.py). It then asserts that its verdicts match the
ones stage 06 wrote to receipt.json. Exit status is non-zero on any mismatch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RECEIPT_PATH, RESULTS_DIR, read_csv  # noqa: E402

DIRS = ("256M_to_500M", "500M_to_256M")
A_UNITS = [f"A_s{s}" for s in range(1, 6)]
C1000 = "C_N1000_s1"
RIDGE = ["c=0.02", "c=0.2", "c=2", "c=20", "c=100"]


def main() -> None:
    fits = read_csv(RESULTS_DIR / "fits.csv")
    margins = read_csv(RESULTS_DIR / "null_margins.csv")
    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    truth = rec["verdicts"]["section9"]

    def real(unit, d, setting, bridge="cross"):
        hits = [r for r in fits if r["unit"] == unit and r["direction"] == d and r["setting"] == setting
                and r["null"] == "False" and r["bridge"] == bridge]
        assert len(hits) == 1, (unit, d, setting, bridge, len(hits))
        return hits[0]

    def chosen(unit, d, bridge="cross"):
        hits = [r for r in fits if r["unit"] == unit and r["direction"] == d and r["null"] == "False"
                and r["bridge"] == bridge and r["cv_chosen"] == "True"]
        assert len(hits) == 1, (unit, d, bridge, len(hits))
        return hits[0]

    def margin(unit, d, setting):
        hits = [r for r in margins if r["unit"] == unit and r["direction"] == d and r["setting"] == setting
                and r["bridge"] == "cross"]
        assert len(hits) == 1
        return hits[0]

    all_settings = RIDGE + ["k=16", "k=64", "k=256", "scale_fitted"]

    # Predicate 1: training cosine at each seed's CV-chosen c, seed mean >= 0.8 in both directions
    p1_vals = {d: sum(float(chosen(u, d)["train_cos"]) for u in A_UNITS) / 5 for d in DIRS}
    p1 = all(v >= 0.8 for v in p1_vals.values())
    # Predicate 2: seed-mean held-out contrast <= 0.10 at every ridge c, both directions
    p2_max = {d: max(sum(float(real(u, d, c)["heldout_contrast_cos"]) for u in A_UNITS) / 5 for c in RIDGE)
              for d in DIRS}
    p2 = all(v <= 0.10 for v in p2_max.values())
    # Predicate 3: C1000 at its CV-chosen c: margin CI excludes 0 (lower bound > 0) and beats A's best seed mean
    p3_parts = {}
    for d in DIRS:
        cv = chosen(C1000, d)
        setting = cv["setting"]
        m = margin(C1000, d, setting)
        excl = float(m["margin_ci_lo"]) > 0
        a_best = max(sum(float(real(u, d, s)["heldout_contrast_cos"]) for u in A_UNITS) / 5 for s in all_settings)
        p3_parts[d] = (excl, float(cv["heldout_contrast_cos"]) > a_best, setting, a_best)
    p3 = all(v[0] and v[1] for v in p3_parts.values())
    v2b = p1 and p2 and p3
    # V2c: best ridge c (seed mean) minus c = 0.02 (seed mean) >= 0.10, both directions
    gaps = {}
    for d in DIRS:
        means = {c: sum(float(real(u, d, c)["heldout_contrast_cos"]) for u in A_UNITS) / 5 for c in RIDGE}
        best = max(RIDGE, key=lambda c: means[c])
        gaps[d] = (best, means[best] - means["c=0.02"])
    v2c = all(g[1] >= 0.10 for g in gaps.values())
    # V2a: every C1000 method/setting, both directions: margin CI includes 0
    n_incl = sum(1 for d in DIRS for s in all_settings
                 if float(margin(C1000, d, s)["margin_ci_lo"]) <= 0 <= float(margin(C1000, d, s)["margin_ci_hi"]))
    v2a = n_incl == 2 * len(all_settings)
    # Replication: self-bridges at their CV-chosen c, seed mean >= 0.9
    rep = {}
    for dn in ("256M_to_256M", "500M_to_500M"):
        rep[dn] = sum(float(chosen(u, dn, "self")["heldout_contrast_cos"]) for u in A_UNITS) / 5
    rep_met = all(v >= 0.9 for v in rep.values())

    print(f"Predicate 1 (train cos at CV-chosen c >= 0.8): {p1}  values {({d: round(v, 4) for d, v in p1_vals.items()})}")
    print(f"Predicate 2 (held-out <= 0.10 at every c):   {p2}  max over c {({d: round(v, 4) for d, v in p2_max.items()})}")
    for d in DIRS:
        excl, beats, setting, a_best = p3_parts[d]
        print(f"Predicate 3 {d}: C1000 {setting} CI excludes 0 = {excl}; beats A best {a_best:.4f} = {beats}")
    print(f"V2b overall: {v2b}")
    for d in DIRS:
        print(f"V2c {d}: best {gaps[d][0]} gap {gaps[d][1]:.4f}")
    print(f"V2c overall: {v2c}")
    print(f"V2a: {n_incl} of {2 * len(all_settings)} intervals include 0 -> {v2a}")
    print(f"Replication (self-bridges at CV-chosen c): {({k: round(v, 4) for k, v in rep.items()})} -> {rep_met}")

    checks = [
        ("V2b", v2b, truth["V2b"]["met"]),
        ("predicate 1", p1, truth["V2b"]["p1_met"]),
        ("predicate 2", p2, truth["V2b"]["p2_met"]),
        ("predicate 3", p3, truth["V2b"]["p3_met"]),
        ("V2c", v2c, truth["V2c"]["met"]),
        ("V2a", v2a, truth["V2a"]["met"]),
        ("replication", rep_met, truth["replication_self_bridge_ge_0_9"]["met_at_cv_c"]),
    ]
    bad = [name for name, mine, theirs in checks if bool(mine) != bool(theirs)]
    for name, mine, theirs in checks:
        print(f"  {name:12s} independent={bool(mine)!s:5s} stage06={bool(theirs)!s:5s} {'ok' if bool(mine) == bool(theirs) else 'MISMATCH'}")
    if bad:
        raise SystemExit(f"verdict mismatch: {bad}")
    print("all verdicts agree with stage 06")


if __name__ == "__main__":
    main()
