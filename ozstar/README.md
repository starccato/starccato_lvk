# OzSTAR historical smoke

This branch submits **one** historical regression allocation for one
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
4. From the repo root, run `bash ozstar/submit.sh --check`, then
   `bash ozstar/submit.sh`. The default Slurm account is `oz303`; override
   with `STAR_ACCOUNT` if your approved allocation differs. Use the
   printed Slurm job ID and log to check progress.

Full input/strain validation and evidence calculations run on the compute
node. Loose checkpoints live in Slurm's job-local scratch; each completed
case publishes a verified `.tar` and `.json` receipt under the printed
run directory. A failed or interrupted case may need to start again. An
on-node unpack test is part of the smoke. Passing this historical test
does not qualify an independent new cohort.

## Prospective production array

The historical smoke does not supply a prospective cohort. Prepare and audit
1,000 new matched groups before production; see the protocol template and
candidate row example (not eligible data). The preparation helpers assume a
frozen cohort and pinned source inputs. Do not queue unbounded acquisition or
reuse the historical fixture as production.

Set absolute paths for `STAR_PROJECT`, `STAR_RUN` (new directory with existing
parent), `STAR_DATA` (1,000 prepared groups), and `STAR_EXCLUSIONS` (reviewed
overlap/data-quality audit). Reuse the checked Linux Python and private models.
The prospective `cohort.json` and `cohort.sha256` must sit beside the data directory.

    bash ozstar/submit-production.sh --preflight
    # Once the preflight job succeeds:
    bash ozstar/submit-production.sh --check
    STAR_SHARED_INODES_FREE=<measured-free-inodes> bash ozstar/submit-production.sh --launch

The launch requires 10,000 free project-group inodes **after input staging**.
This is a reservation estimate, not a quota lock: other users or jobs can
consume the shared quota. The array caps concurrency at 12. Each of 1,000
tasks processes a matched triplet serially, streams timestamped fit starts
and completions to one Slurm log, and writes temporary checkpoints to JOBFS.
Expected new shared output: 1,000 logs + up to 3,000 archives and 3,000
receipts, plus a handful of preflight files/directories. Retries and staging
are not included. Resubmit failed group indices only, after checking Slurm
and the quota; verified archives are skipped, not overwritten.
