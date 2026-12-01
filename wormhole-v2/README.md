# wormhole-v2: preregistered run on the SmolVLM cross-model bridge

This folder holds the run specified in the preregistration supplied by the user. The spec itself is not committed,
because its header line names model identifiers and repository artifacts must not carry them (see `DEVIATIONS.md`,
item 0). Its SHA-256 is recorded in `receipt.json`; the user holds the original. Section 9 was not edited. The question: what limits a per-token linear map between
the connector outputs of SmolVLM-256M and SmolVLM-500M (V2a: no linear map generalises across scenes; V2b: the map
is specific to the calibration scenes; V2c: variance from a weak ridge penalty).

## Layout

| path | what | in git |
|---|---|---|
| (spec) | the preregistration; not committed, SHA-256 in `receipt.json` | no |
| `DEVIATIONS.md` | every deviation from the spec, and every interpretation where the spec was silent | yes |
| `scripts/` | one script per stage (`00`..`06`), shared code in `common.py`, `run_all.sh`, and `all_scripts.txt` (one plain-text bundle of all code) | yes |
| `manifests/` | `scenes.csv` (1,550 base scenes and split), `conditions.csv` (design and balance per unit), `records.csv` (every training and test record), `images.csv` (every image encoded, with SHA-256) | yes |
| `checks/` | `moving_dot.csv`, `moving_dot_diagnostics.txt`, `encoder_hash.csv`, `determinism.txt`, `pre_connector_cross_model.txt`, `installed_source_check.txt` | yes |
| `results/` | `fits.csv` (one row per condition, seed, direction, method, setting and null flag), `null_margins.csv`, `cv_choices.csv`, `spectra.csv`, `breakdown_palette_strength_domain.csv`, `summary.md` | yes |
| `receipt.json` | versions, device, model SHAs, seeds, timings, image counts, SHA-256 of every tracked file | yes |
| `data/` | COCO photos (research use only), PNG stimuli, float16 feature caches (post- and pre-connector), logs, per-pair details | **no** (git-ignored; about 20 GB) |

Images are never uploaded or copied anywhere else. They exist only under `data/` in the run container.

## Reproducing

Pinned: torch 2.15.0 (CPU build), transformers 5.25.0, huggingface_hub 2.5.0, safetensors 0.8.0, numpy 2.5.5,
pillow 13.0.0, Python 3.13. Model commits: `HuggingFaceTB/SmolVLM-256M-Instruct` at
`d039ab0d4b9311b617e8ffec1d06c8464364aeb3` and `HuggingFaceTB/SmolVLM-500M-Instruct` at
`753c1752602b5e739af7a7fa6947a635051897a3`. Stage 00 asserts that the hub still resolves to these commits.

```bash
python3 -m venv .venv-wormhole && . .venv-wormhole/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers==5.25.0 huggingface_hub==2.5.0 safetensors==0.8.0 numpy==2.5.5 pillow==13.0.0
PY=python bash wormhole-v2/scripts/run_all.sh
```

Every stage is cached by SHA-256 and resumes where it stopped. On the run container (4 vCPU, no GPU, float32),
feature extraction for both models over the 5,608 images takes about 2.5 hours; the fits take minutes.

## Order of stages

0. `00_env_and_models.py`: environment record, pinned model commits, installed-source check, encoder comparison.
1. `01_stimuli.py`: COCO sample, 512 px square composition, synthetic interface and line-art scenes, scene split.
2. `02_conditions_and_tint.py`: conditions A, B, C, the shared test set, tinting, moving-dot and blank images.
3. `03_extract_features.py`: post-connector (64 tokens) and pre-connector (1,024 patches) features, float16.
4. `04_checks.py`: moving-dot check, cross-model pre-connector comparison, determinism.
4b. `test_numerics.py`: 14 self-tests of the fitting code (closed forms, truncation, folds, derangements); no model needed.
5. `05_fit.py`: ridge, PCR and Procrustes; grouped cross-validation; test metrics; shuffled-pairing nulls; bootstrap.
6. `06_report.py`: `results/summary.md` (Section 9 verdicts), `receipt.json` hashes, `scripts/all_scripts.txt`.

## Results

- `results/summary.md`: run record, checks, every condition's table, and the Section 9 verdicts. It starts with the
  moving-dot warning.
- `results/fits.csv`: 1,152 rows, one per condition, seed, direction, method, setting and null flag.
- `python scripts/verify_verdicts.py`: recomputes every verdict from the CSVs and checks them against stage 06.
- Interpretation choices and the verdict readings are in `DEVIATIONS.md`.
