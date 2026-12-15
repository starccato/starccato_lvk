# OzSTAR packed campaigns

**Production is blocked without reviewed private inputs.** Neither the repository
nor a successful historical smoke qualifies a cohort. Both production stages
submit jobs: **`--preflight` creates a run and calls `sbatch`**, and `--launch`
queues the array. Do not use either as a local test.

## Historical smoke only

The separate `submit.sh` submits **one** historical regression allocation for one
previously completed group (CCSN injection, real blip, noise-only), under
all four frozen prior combinations. It does not submit a production array.
Keep existing results untouched. You submit from your own authorized session.

1. Choose an existing project workspace, set its absolute path as
   `STAR_PROJECT`, and unpack the **private** smoke-assets tarball there.
   It contains the verified cohort plan and four model files. No data or
   weights are provided by this Git branch.
2. Point `$STAR_PROJECT/smoke-assets/data` at the old snapshot's
   `starccato_lvk/out_burst_confirmation/data` directory (a symlink is
   fine). This leaves the source data unchanged. The default group is
   `H1_403`; set `STAR_FIXTURE_GROUP` to another complete historical group
   if needed.
3. Use a matching Linux Python 3.12 environment via `STAR_PY`; the default
   is `$STAR_PROJECT/.venv/bin/python`. Do not copy a Mac virtualenv. If
   needed, on an allocated compute node with your normal Python/uv setup:
   `UV_CACHE_DIR="$STAR_PROJECT/.uv-cache" uv venv --python 3.12 "$STAR_PROJECT/.venv"`
   and
   `UV_CACHE_DIR="$STAR_PROJECT/.uv-cache" uv pip install --python "$STAR_PROJECT/.venv/bin/python" -r ozstar/requirements-smoke.txt`
   from the repo root. This cache and environment use project inodes;
   check quota first or use an existing matching environment. Linux wheel
   availability and end-to-end numerical performance are not yet verified.
   Do not substitute package versions silently.
4. From the repo root, `bash ozstar/submit.sh --check` only checks historical
   inputs. Omitting `--check` submits a job.

Full input/strain validation and evidence calculations run on the compute
node. Loose checkpoints live in Slurm's job-local scratch; each completed
case publishes a verified `.tar` and `.json` receipt under the printed
run directory. A failed or interrupted case may need to start again. An
on-node unpack test is part of the smoke. Passing this historical test
does not qualify an independent new cohort.

## Prospective production array

`richers-selection-exposed-v1` is prospective in detector epochs and scoring,
**not blind waveform generalization**. Only original seed-0 simulations: remove
14 fit/dev physical siblings from 353 previously examined rows. No generated
signals, holdout attestations, historical fixtures or smaller runs in this path.
The old candidate example is not an input. Keep all data and approvals outside Git.

### Offline only

Use the pinned Python 3.12 environment, absolute paths, assertions enabled and
the same CPU/x64 stack throughout (plan and injection replay are exact). From
the repo root with `STAR_PY` set and `BASELINE` pointing to the saved audit:

    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/studies"
    export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    "$STAR_PY" tests/test_ozstar_production.py -v
    "$STAR_PY" ozstar/freeze.py --baseline-only "$BASELINE"
    bash ozstar/submit-production.sh --help

The baseline checks the private files named in `qualification.json:baseline`.
339 keys and 1,136 guarded candidates do **not** mean any are qualified.
The tests use a disposable copy with synthetic pins and an `sbatch` trap.

### Private evidence contract

Obtain independent review of completeness, provenance, cutoff and hashes **before**
scoring. SHA-256 detects drift, not omissions or forged provenance. Never approve
an index merely by hashing it locally. Keep the signed decisions, original logs,
failed reads, held IDs and all normalized records. A ref is `{path, sha256}` to
a nonempty local file under the review directory, relative to it unless noted.
Use JSON, numeric GPS seconds, unique keys and lowercase hex digests.

Place `STAR_REVIEW` (JSON: `scope`, `deadline_utc` formatted `YYYY-MM-DDTHH:MM:SSZ`,
`sources`) beside the seven pinned baseline files. The waveform ledger and report
bind CCSN fit, development and selection; `history.json` supplies prior intervals
and exact GPS guards. Supply these six additional `sources` refs:

- `blip_plan`, `blip_train_and_selection`, `blip_bank`: original `training_plan.json`,
  `selection.json`, `blip_o3a_grouped.npz`. Verify split, signed example groups,
  array hashes, VAE and train-only PCA8 reconstruction against the frozen assets.
  Any discrepancy requires new review, not an assumption of shared training.
- `historical_data`: `{inventories, legacy}`. `inventories` maps each scope in
  `screening.HISTORY` to a ref for `{scope, coverage, provenance, evidence, records}`.
  Include an `evidence` ref to the source or reconciliation report, nonempty
  provenance text and both detectors' `{det,id,gps,start,end}` records. Cover actual
  donors, longer reads, rejected/fetched windows and training IDs, not just scores;
  guard at least `[gps-67,gps+3]`. `coverage` is `complete` or `conservative_superset`.
  `legacy` maps every `history.json:legacy_file_hashes` key and `data_availability.json`
  to the original ref or the scope name of a reviewed conservative superset covering it.
- `omicron`: map `O3a_H1`, `O3a_L1`, `O3b_H1`, `O3b_L1` to `search` (Omicron), `era`,
  detector-prefixed `channel`, `release`, `config`, `clustering`, `gps_precision`,
  `threshold` (complete through 8), `frequency_hz` (cover 10–2048), `complete`,
  `unfiltered_by_class`, `includes_crossing_triggers` (all true), and two refs
  relative to this file: `triggers` → `{stream, rows}` with nonempty lists of
  `[start,peak,end,snr]`, `livetime` → `{stream,searched,gaps}` with sorted merged
  `[start,end)` intervals. `stream` is the map key. Include padding for outside peaks.
  Cover the entire guarded pool after history exclusions, including reserves.
  Use the pinned interval CSV as the join by candidate and detector. Reject any
  ≥8 overlap on either detector over inclusive `[t-169,t-95]`; hold unknown coverage.
  Classified catalogs and DATA segments cannot stand in for search coverage.
- `strain`: candidate ID → `H1_real`, `L1_real`, `H1_noise`, `L1_noise` → `gps`,
  `raw_sha256`, `chunk_sha256`, `full_sha256`, `psd_sha256` (hash C-order array
  bytes). Only documented objective failures may instead give `reject` (`nonfinite`,
  `invalid_psd`, `confirmed_gap`) and `report_sha256`. Repair unresolved reads.

### Freeze, stage and check locally

Set `STAR_ASSETS` to the private model root (`priors/` and actual `models/*-vae/model.h5`),
`STAR_REVIEW_SHA256` to the approved review digest and `STAR_BANK` to the local
`ccsne_data.npz`. Use `STAR_DATA=$NEW_ROOT/data` with **new**, absent `NEW_ROOT`.
Only after evidence clearance, `"$STAR_PY" ozstar/freeze.py "$STAR_REVIEW" "$NEW_ROOT/cohort.json"`
writes the immutable plan and sibling digest. Archive both. SHA-256 orders UTF-8
`20261216|domain|ID` (tie by ID): first 1,000 passes in `pool` order, never cache
priority. `assign` order is the array order. Cycle `wave`-ordered physical keys
and SNR 4/6/8/12/16 independently (322 keys thrice, 17 twice, 200 per SNR).
Keep natural era/host counts and report all 20 strata. No substitutions after freeze.

Set `STAR_CROPS` to reviewed HDF5, datasets `<candidate_id>/<det>_<role>` at
4096 Hz from floor(GPS)−67 to ceil(GPS)+3 exclusive. Verify masks, sample grid
and gapless adjacent-file joins without padding. Run `"$STAR_PY" ozstar/prepare.py INDEX`
once per index 0–999. Never reuse stale directories. Keep 4,000 sources, 1,000
schema-4 manifests and 6,000 final bundles. Recheck after transfer.

After independent staging review set `STAR_EXCLUSIONS` to a separate JSON containing
only `scope`, `cohort_sha256`, `review` (ref relative to this audit) and
`verified_noise_and_blip_groups` (exact group ID → manifest SHA-256), plus set
`STAR_EXCLUSIONS_SHA256` **in the environment** from independent approval. Set
`STAR_PROJECT` to an existing workspace and `STAR_RUN` to a new path with existing
parent. Use suitable offline compute for the full data replay, not a login node:

    bash ozstar/submit-production.sh --local-check

This does not submit, write a run or seal it. Before requesting authorization,
use a **separate disposable** `STAR_RUN` and `STAR_REPO=$PWD`, source `ozstar/env.sh`,
run `gate.py --data "$STAR_DATA" --exclusions "$STAR_EXCLUSIONS" --out "$STAR_RUN/inventory.json"`
via `STAR_PY` from `ozstar/`, then `run.py --mode preflight --case ID_real_glitch`
for one group per era/host. This Python mode only checks model setup. **Never**
use `pilot` or `first-term` for this. Do not create or copy a launch seal.

### Release conditions (operator only)

Review hashes, cutoff, strata, paths, Linux environment, account (`oz303` default),
space and allocation. Only Avi authorizes the first Slurm stage. After successful
exit and log review, `bash ozstar/submit-production.sh --check` verifies the seal
and replays the data without submitting. Only then consider separate array approval.

The launch requires 10,000 free project-group inodes **after input staging**.
This is a reservation estimate, not a quota lock: other users or jobs can
consume the shared quota. The array caps concurrency at 12. Each of 1,000
tasks processes a matched triplet serially, streams timestamped fit starts
and completions to one Slurm log, and writes temporary checkpoints to JOBFS.
Expected new shared output: 1,000 logs + up to 3,000 archives and 3,000
receipts, plus a handful of preflight files/directories. Retries and staging
are not included. Measure `STAR_SHARED_INODES_FREE` again and confirm JOBFS.
Reconcile receipts; retry only failed indices under the same seal. Keep both
attempts and failure diagnostics. Unresolved pairs block a complete claim.

### Paired analysis

Reuse both repeats across all four model combinations on identical triplets.
Report both VAE–VAE minus PCA–PCA AUC contrasts (blip and conditional noise
separately), half credit for ties, weight each encounter `1/(339 × key repeats)`.
Use 10,000 paired PCG64 draws (seed 20261217) of 339 keys with replacement,
carrying all encounters, classes and scores together; recompute ROCs and cuts.
Use two 97.5% percentile intervals. Report mixed models, equal-triplet and strata
secondarily; check GPS-day, crossed key/day and EOS/rotation sensitivity. At ≤1%
FPR report counts without breaking ties; 0.1% is descriptive only, not a FAR.
