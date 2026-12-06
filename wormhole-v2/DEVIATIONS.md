# Deviations and interpretations

Two kinds of entry:

- **Deviation**: the spec could not be followed exactly, or was followed in a different way than written. Each one
  says what was done instead and why.
- **Interpretation**: the spec does not say how to handle a detail. Each one says what was chosen. The choice does
  not change any Section 9 rule, but a reader may disagree with it, so each is listed here.

Nothing in Section 9 was edited. No verdict was adjusted to fit a different reading.

## Deviations

0. **Spec not committed.** The preregistration is not in the repository. Its header names model identifiers, and the
   repository rules forbid model identifiers in anything pushed. The spec was otherwise used exactly as written. Its
   SHA-256 (`b9aa7d5a6a798d37adc2d8402157707495b128b0b9d332ab4692713cf278272d`, 129 lines) is in `receipt.json`
   under `spec`, and the user holds the original. Section 9 was not edited.

1. **Run machine.** The spec header names a different run machine. The run used a cloud container
   (4 logical CPUs, Intel Xeon with AVX-512 and AMX, 15 GiB RAM, no GPU). Section 2 asks for CPU float32 when no
   GPU is present, which is what was done. The container is recorded in `receipt.json [environment]`.

2. **Pre-connector control not run.** Section 7 runs the pre-connector upper-bound control only if every
   vision-encoder tensor is identical across the two models. They are not: `checks/encoder_hash.csv` shows 197 of
   197 tensor names match in name and shape, and 0 of 197 are identical (median relative L2 difference in
   `receipt.json [encoder_check]`). The control therefore did not run, as the spec's wording requires.
   Pre-connector outputs were still saved for every image and both models, as Section 3 asks (see interpretation 15).

3. **Processor arguments.** Section 3 names `do_image_splitting=False` and `size={"longest_edge": 512}`. The installed
   processor also takes `max_image_size`. Its class default is 364, and with splitting off the square step resizes to
   `max_image_size`, so 364 would silently produce 364-pixel inputs. It was set to 512 explicitly, which is the value
   in both models' Hub `preprocessor_config.json`. The spec's shape assertions (64 tokens, 1,024 patches) confirm
   the setting.

## Interpretations

4. **Processor backend and normalization.** `AutoImageProcessor` resolved to `Idefics3ImageProcessorPil` in this
   environment, so resizing used PIL LANCZOS. Normalization uses the mean and std of 0.5 from each model's Hub config,
   not the ImageNet constants that appear in the class defaults. Both processors produced identical `pixel_values`,
   which stage 03 asserts for every image.

5. **Hashing.** "SHA-256 of the image" is the SHA-256 of the raw uint8 buffer of the 512 x 512 x 3 array in C order.
   Stored files are lossless PNGs named by that hash, and a PNG round trip is checked on every write.

6. **Tint boxes.** Boxes are half-open, so the left box is `x in [44, 240)`, `y in [132, 374)` and the right box is
   `x in [272, 468)`, `y in [132, 374)`. This matches the earlier run's 256-pixel boxes scaled by 2 under slice semantics.
   Visual check: `data/contact_sheet_test_scenes.png` (not committed) shows the outlines drawn on a base image, the
   gray image, and six test variants for one photo, one interface and one line-art scene. The assignment swap and
   the strength levels are visible in it.

7. **Ramp pattern.** Strength rises from 0 at the top row of each box to 0.5 at the bottom row, using
   `np.linspace(0, 0.5, 242)` over the 242 rows. Both boxes follow the same ramp.

8. **Tinted pixels.** Values are computed in float64 and rounded to the nearest integer with `np.rint`
   (round half to even), then stored as uint8. Pixels outside the boxes are unchanged.

9. **Scene draws.** Each domain's test scenes come from a seeded permutation (`160 / 20 / 20`). Stage 01 asserts the
   split counts.

10. **Condition A seeds.** "5 seeds, each with different scenes" was read as 10 distinct photo scenes, with seed k
   using the pair at permutation positions `2k` and `2k+1`. That makes the five seeds disjoint.

11. **Domain proportions in B and C.** Counts come from largest-remainder rounding of the pool's proportions
    (photo 1,090, interface 130, line-art 130), with ties broken toward photo, then interface, then line-art.
    Resulting counts: N = 6 gives 5 photo, 1 interface, 0 line-art; N = 12 gives 10, 1, 1; N = 24 gives 20, 2, 2;
    N = 100 gives 81, 10, 9; N = 300 gives 242, 29, 29; N = 1,000 gives 808, 96, 96. For N = 6 the largest-remainder
    rule leaves no line-art scene in any B_S6 unit. That follows from the rule, and it is reported, not patched.

12. **Variant schedule.** Condition B: a seeded permutation of the 12 variants is repeated twice, giving 24 slots.
    Scene i takes the slots `[i*v, (i+1)*v)` with `v = 24/S`. Every variant then appears exactly twice per unit, and
    no scene repeats a variant. Condition C: scene i takes variant `P[i mod 12]` from a seeded permutation `P`.
    `manifests/conditions.csv` lists the pattern, palette and assignment balance for every unit.

13. **Cross-validation folds.** Scenes are shuffled with a seeded permutation and assigned round-robin to 5 folds.
    Sets with fewer than 5 scenes (condition A, 2 scenes) use leave-one-scene-out, so each A fold trains on one
    scene's 12 variants. Folds are grouped by scene. `scripts/test_numerics.py` asserts that every record is held out
    exactly once and that no scene appears on both sides of any split.

14. **Ridge penalty choice.** The chosen c is the one with the highest mean CV record cosine. If two c values tie
    exactly, the smaller c is chosen. Only ridge is chosen by CV. PCR and Procrustes report CV cosines but have no
    selection step.

15. **Pre-connector storage.** Section 3 asks for the vision-encoder output before the connector, which is saved for
    every image and both models as float16 (`data/pre_connector/`, about 17 GB, not committed). Section 7 uses it only
    for the upper-bound control (deviation 2). It is kept because the spec asks for it, not because any reported
    result depends on it. The cross-model comparison in `checks/pre_connector_cross_model.txt` is informational.

16. **PCR.** The top k singular directions come from `numpy.linalg.svd(X)` on the full float64 training matrix. Rank
    uses numpy's `matrix_rank` convention, `max(N, D) * eps * sigma_max`. k is capped at that rank. The fitted map is
    `W = V_k S_k^-1 U_k^T Y`, checked against the truncated pseudo-inverse in `scripts/test_numerics.py`.

17. **Procrustes with unequal widths.** For 256M to 500M, `X^T Y` is 576 x 960. The thin SVD gives `W0 = U V^T` of
    shape 576 x 960, a semi-orthogonal map whose rank is the smaller width. The scale is
    `trace(W0^T X^T Y) / ||X W0||_F^2`, computed as `sum(W0 * X^T Y) / trace(W0^T (X^T X) W0)`. The scale is checked
    against the least-squares scale in `scripts/test_numerics.py`.

18. **Null fits.** For each training set and direction, one seeded derangement is drawn and shared across every
    setting. Null rows report `train_cos` and `cv_cos` against the shuffled targets the fit was given. Their held-out
    metrics use the real held-out targets, because the spec's null margin compares real and null held-out contrast.

19. **Contrast statistic and bootstrap.** The held-out contrast cosine is the mean of the 800 pair cosines. Each
    test scene contributes four pairs (two palettes x two strengths), so resampling scenes and taking the mean is
    the same as resampling pairs by scene. The 2,000 bootstrap resamples are drawn once and shared across all fits,
    so margins are paired by scene. Intervals are 2.5th and 97.5th percentiles.

20. **Condition-level values.** Seeds are averaged with equal weight. Ranges over seeds are reported alongside every
    seed mean in `results/summary.md`.

21. **Operational reading of Section 9.** The rules were coded as follows (`scripts/06_report.py`).
    - V2b predicate 1: seed-mean training cosine at each seed's CV-chosen c, both directions at least 0.8.
      Values at c = 0.02 are reported as well.
    - V2b predicate 2: seed-mean held-out contrast at every ridge c, both directions at most 0.10.
    - V2b predicate 3: C N = 1,000 at its CV-chosen c, held-out contrast above the null, with the margin's 95% CI
      excluding 0, and above A's best value. A's best is the maximum seed-mean held-out contrast over every real A fit
      (all methods and settings) in that direction.
    - V2c: best-c seed-mean held-out contrast in A exceeds the c = 0.02 value by at least 0.10, both directions.
    - V2a: in C N = 1,000, the real-minus-null CI includes 0 for every method and setting, both directions.
    - Replication: A self-bridge seed-mean held-out contrast at the CV-chosen c is at least 0.9, both self-bridges.

22. **Moving-dot warning.** Section 7 requires a warning at the top of `summary.md` when agreement is below 90%.
    Agreement is 56.25% (36 of 64). The warning is in the summary. Per the spec, the run continued. Diagnostics are in
    `checks/moving_dot_diagnostics.txt`. They are informational and do not change the pass/fail rule.

23. **Determinism images.** Stage 04 takes the first TEST record of each of the first five distinct test scenes in
    `records.csv` order. Each of those tinted images is encoded twice per model in fresh forward passes.

24. **Stimulus details the spec leaves open.** Interface scenes use DejaVu Sans with 28 short UI labels, random
    rounded cards and buttons, and a few text strings, circles and triangles. Line-art scenes use strokes of width 3 to 8
    px, arcs, open and closed polylines, drawn with PIL. Both are seeded per image through `rng_for`.

25. **COCO transfer.** The zip was fetched over plain HTTP from `images.cocodataset.org` (815.6 MB). Only the 1,250
    sampled JPEGs were extracted. No EXIF orientation step was applied: I checked all 1,250 files and none has an EXIF
    block, so there is nothing to apply. The sample includes portrait frames (480 x 640), which the center crop handles.

## Results-dependent notes

These record where a verdict depends on a reading of the spec, and how far each reading moves the result.
Values are from `results/summary.md`; each can be recomputed with `scripts/verify_verdicts.py`.

A. **Predicate 1 depends on which penalty is read.** Read at each seed's CV-chosen c (c = 20 in every seed), the
   training cosine is 0.5978 and 0.6349 (seed means), so predicate 1 is not met. Read at c = 0.02, it is 0.9163 and
   0.9502, so predicate 1 would be met. The overall V2b verdict does not depend on this, because predicate 2 fails
   under either reading (item B).

B. **Predicate 2 fails under every reading considered.** Every ridge penalty in condition A has a seed-mean held-out contrast above
   0.10. The smallest is 0.1379 (256M to 500M at c = 100), and the chosen c = 20 gives 0.1980 and 0.2155.

C. **Predicate 3's comparison.** A's best is a ridge fit at c = 2 in both directions (0.2504 and 0.2710). A ridge-only
   reading therefore gives the same comparison. Condition C at N = 1,000 uses c = 0.2 in both directions. Its held-out
   contrast is 0.3367 and 0.3422, and its margin interval excludes 0 in both.

D. **V2c is close in one direction, and not met under either reading considered** (best c on the grid, or the CV-chosen c). The best-c gap is 0.0827 (256M to 500M) and 0.0969
   (500M to 256M), against a threshold of 0.10. At the CV-chosen c = 20 the gaps are 0.030 and 0.041.

E. **The replication check uses c = 0.02.** Every self-bridge seed chose c = 0.02, which is also the best c on the grid.
   The self-bridge contrasts are 0.9817 (256M) and 0.9570 (500M), both at or above the 0.9 threshold.

F. **The cross-model comparison with the earlier run is not like-for-like.** At c = 0.02 our condition-A cross-model
   contrast is 0.1678 (256M to 500M) and 0.1741 (500M to 256M). The earlier run reported 0.055 and 0.052. The self-bridges
   reproduce the earlier run closely. The stimuli and test scenes differ, as Section 9 notes, so this run does not
   establish the cause of the gap. The value is reported, not adjusted.

G. **Token alignment caveat for 500M.** The moving-dot check gives 56.25% agreement (threshold 90%), so the per-token map's
   alignment assumption is not verified for 500M. Every cross-model result above carries this caveat. Diagnostics are in
   `checks/moving_dot_diagnostics.txt`.
