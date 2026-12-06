# Exploratory follow-up: is the weak cross-model transfer a token-alignment problem?

**Status: exploratory, not preregistered.** Written on 2026-12-06, after the main run's results were known and
before any follow-up analysis was run. The Section 9 verdicts in `results/summary.md` are unchanged, and nothing here
revises them.

## Why this follow-up

The main run found that cross-model transfer is modest. At condition C with N = 1,000 scenes, held-out contrast is
0.34. The 500M model's peak token matches the moving dot in only 56% of images, against 100% for 256M. The open
question is whether the shortfall comes from:

- the two token grids being mismatched or spatially diffuse (a token-level problem), or
- the box-level content not being shared between the two representations (a representational problem).

The two models use the same 8 x 8 pixel-shuffle grid, so a fixed correspondence between tokens is implied by the
architecture. Whether each token's content is localized to its own patch depends on the encoder, and that is what the
tests below try to separate.

## Questions, measurements and decision rules

All rules are fixed here, before any follow-up number exists.

**Q1. Token convention for the dot probe.** Measure peak-token accuracy under 13 transforms of the true cell: identity,
the 7 non-identity dihedral symmetries of the 8 x 8 grid, and the 4 unit shifts (up, down, left, right). Do this for each
model.
- *Supported* if identity accuracy for 500M is within 0.05 of the best of the 13 transforms.
- *Convention mismatch flagged* if a non-identity transform beats identity by more than 0.10.

**Q2. Probe dependence.** Measure peak-token accuracy for three probes, for each model: the black dot of radius 24
(existing), a red square of side 48 px (color #cc3038), and a black disk of radius 28. All three are centred on the 64
cell centres.
- *Dot-specific* if 500M reaches at least 0.90 on the square or the disk.
- *Weak across probes* if 500M stays below 0.70 on both new probes.
- *Mixed* otherwise.

**Q3. Region-level versus token-level transfer.** Region-level: each record's residual is averaged over the 4 x 4 token
block that covers each box. The left block is rows 2-5 by columns 0-3, and the right block is rows 2-5 by columns 4-7.
The block averages are mapped with a ridge fit, and held-out contrast is scored per block. Box-token: the per-token map
is scored on the 32 box tokens only.
Both are evaluated at each unit's CV-chosen penalty from the main run, in both directions.
- *H3a, diffuse token content:* region-level exceeds box-token by at least 0.10 for N = 1,000 in both directions.
- *H3b, box content not shared:* region-level is at most 0.30 for N = 1,000 in both directions.

Caveat, stated in advance: averaging 16 tokens raises signal relative to noise. So H3a is a weaker test than H3b, and a
region-level advantage alone does not settle the question.

**Q4. Token convention inside the regression.** For each unit and direction, at the CV-chosen penalty, score the
per-token map under each of the 8 dihedral permutations of the target tokens, with the same permutation applied to the
training and test targets.
- *Flagged* if the best non-identity permutation beats identity by at least 0.02 in both directions.

**Q5. Seed variance at N = 1,000.** Two new training draws (seeds 2 and 3) are built with the same procedure as the
preregistered condition C: the same proportional allocation, the same scene draw, and the same variant permutation.
For each seed, report the predicate-3 quantities with the same rule as the main run. The rule is not changed.

## Data and exclusions

- New probe images (Q2) and new N = 1,000 draws (Q5) are stored under `data/`, which is git-ignored. Their manifests
  are committed.
- The test set, the main features, the main results and the main receipt are not modified.
- Nothing is excluded. All measured transforms, probes and units are reported, not only those that meet a rule.
- No p-values. Uncertainty comes from the same scene bootstrap used in the main run (2,000 resamples over the 200 test
  scenes), and for Q5 also from the spread across seeds.
