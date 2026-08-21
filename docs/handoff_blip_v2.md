# Handoff: finish the blip-v2 glitch prior (Phase 1)

## UPDATE 2026-08-06: v1 of blip-v2 trained and validated -- FAILED Gate B, do not deploy

A first blip-v2 was trained on 122 real O3a cores (64 L1, 58 H1; `../blip_train_o3a/blip_o3a_real.npz`,
model at `../starccato_jax/out_blip_v2`) using the CCSN VAE's exact production
config. Both validation gates ran (`studies/validate_blip_v2.py`):

- **Gate A** (FF vs held-out O3b real blips, must beat ccsne): modest pass,
  66% win rate, median FF 0.202 -> 0.217. Real but small; flat-to-losing in
  the 0-150 Hz bin (expected -- no in-band content there for any decoder).
- **Gate B** (FF vs held-out CCSN, relative to current production decoder):
  **FAILED.** blip-v2 fits held-out CCSN injections BETTER than the decoder
  currently in production in 95% of cases (median FF 0.937 vs 0.758,
  n=20, paired, SNR=20, same noise realizations). This is the signal-recall
  risk the original plan flagged, and it is real and large -- a strictly bad
  trade against a small Gate A gain.

**Do not deploy this decoder.** Leading hypothesis (untested): 122 examples
is thin relative to model capacity (CCSN trains on ~1400), and the KL
capacity target (12 nats, copied verbatim from the CCSN config) is likely too
generous for that little data -- an under-constrained VAE can fall back to an
overly smooth, generic manifold that resembles CCSN's own smooth
bounce-ringdown family more than a tight, blip-specific one would.

Next agent's job: iterate on training config (start with lower
`--capacity-end`, e.g. try 6-8 instead of 12) and/or get more real training
data, re-running `studies/validate_blip_v2.py`'s Gate B after every change
before considering a candidate for deployment. Gate B is cheap (~20 min) and
decisive -- use it as the fast iteration loop; only check Gate A once Gate B
passes.


Paste this whole file as your first message to the new agent. It has no
memory of the investigation that led here — everything it needs is below.

## Repo state

`starccato_lvk` on branch `main`, commit `cf339ed` ("hackign on blip data
collection") has everything referenced below already committed. Working tree
should be clean; if `git status --short` shows changes, someone made local
edits after this handoff was written — read them before proceeding, don't
discard them.

Sibling repo `starccato_jax` (same parent directory) holds the VAE code and
training data loader; no changes needed there, `train-vae` in that package is
called as-is.

## The one-paragraph context

`starccato_lvk` runs a Bayesian coherence-ratio (BCR) analysis on real LIGO
strain: a "signal" hypothesis (CCSN VAE decoder) and a "glitch" hypothesis
(blip VAE decoder) compete to explain candidate events. The blip decoder
(`starccato_jax`'s `blip` model) was trained on `gengli` GAN output, which
in turn was trained on O2-era blips. Investigation this session found that
real O3 blips are a different, higher-frequency population than O2's, so the
current blip decoder is a poor glitch model for the actual analysis — full
diagnosis and every measurement is in `docs/blip_prior_rebuild_plan.md` in
this repo, read that file in full before touching anything, it has the
numbers behind every decision below and explains two real bugs that were
found and fixed along the way (worth understanding so you don't reintroduce
them).

**Do not re-litigate decisions already made and measured** (band choice,
no-gengli-mixing, z=5, O3a/O3b split) — they're settled, see the plan doc.
Your job is to finish executing Phase 1, not redesign it.

## What's already decided and built (read `docs/blip_prior_rebuild_plan.md` for why)

- **Extraction band: 300-800 Hz only.** A wide-band (30-1024 Hz) extraction
  attempt was tried and abandoned — a 512-sample core cannot hold a 30 Hz
  high-pass filter's impulse response (measured extraction fidelity 0.25-0.40
  wide vs 0.998 narrow). Do not widen the band.
- **No gengli mixing.** In the 300-800 Hz band gengli's in-band power
  fraction is 0.0001 — it contributes nothing where the likelihood looks.
  Earlier wide-band fitting-factor numbers suggesting otherwise are retracted
  in the plan doc; ignore them.
- **z=5 latent dimension**, matching the CCSN decoder. Leave-one-out PCA
  reconstruction of real cores is flat in k (0.894 at k=3, 0.907 at k=15) —
  a low-dimensional population, z=5 is appropriate, not under-sized.
- **Train O3a, evaluate O3b.** KS test confirms these are statistically the
  same population per detector (D=0.086 L1, 0.060 H1) while L1-vs-H1 within a
  run are genuinely different populations (D=0.345/0.268) — cross-host would
  be the wrong split.
- **Denoising pipeline validated**: extract 300-800 Hz whitened core ->
  PCA-denoise (k=8) -> un-whiten with the event's own PSD back to raw strain.
  Injection-recovery gate passed at 0.975 median match, SNR>=10, narrow band.
  BayesWave is NOT needed (Phase 3 of the plan is moot).
- **Pipeline code, already committed:**
  - `studies/blip_core_extract.py` — whiten/locate-peak/extract/PCA/unwhiten
    primitives. Read the docstrings on `unwhiten` and `peak_to_floor`
    carefully — they document two real bugs (peak-index misalignment,
    wide-band boundary artifact) that are fixed but easy to reintroduce if
    you refactor without understanding why the code is shaped this way.
  - `studies/blip_stratified_sample.py` — fetches a peak-frequency-stratified
    sample of real cataloged blips for a given `--ifo`/`--run`.
  - `studies/build_blip_training_set.py` — turns fetched bundles into a
    `TrainValData`-compatible `.npz`. Includes a GPS-based dedup step:
    GravitySpy has duplicate catalog rows for the same physical glitch
    (confirmed on H1 O3a: 8 distinct events had 12 extra duplicate rows,
    one triplicated) — do not remove the dedup, it's load-bearing.
  - `src/starccato_lvk/acquisition/config.py` — local-mirror data path now
    reads `STARCCATO_LVK_GWOSC_RUN` (env var, defaults to `O3b` for backward
    compat with all existing production scripts). Set to `O3a` to fetch O3a
    from a local mirror instead of the network.
  - `slurm/blip_o3a_fetch.sh` — SLURM batch job wired to the above. **Not yet
    verified that OzSTAR actually mirrors O3a** — check
    `ls /datasets/LIGO/public/gwosc.osgstorage.org/gwdata/O3a/strain.4k/hdf.v1/`
    before relying on it; if it's empty/absent, local fetch won't help and
    you're back to the network path (still works, just slow: ~3.4
    bundles/min combined across both detectors was the observed rate).

## Where the local (non-cluster) fetch stood at handoff time

A local, network-fetched O3a stratified sample was ~200/480 bundles complete
in `../blip_train_o3a/{L1,H1}/` (relative to this repo) when this handoff was
written, still running. If you have cluster access, decide whether to let
that finish, kill it and redo faster on the cluster, or merge both (the
directory structure is `<outdir>/e<catalog_row>/<IFO>/analysis_bundle_*.hdf5`,
so any two runs against the same catalog just need their output trees
merged — `build_blip_training_set.py` scans whatever is present in whichever
directories you point it at, and dedups by GPS regardless of source).

## Your task, in order

1. **Check/resume the O3a fetch.** If cluster access is available, verify the
   O3a mirror exists, then run:
   ```
   sbatch --export=ALL,IFO=L1 slurm/blip_o3a_fetch.sh
   sbatch --export=ALL,IFO=H1 slurm/blip_o3a_fetch.sh
   ```
   Otherwise resume/continue the local network fetch (same script, run
   directly): `./.venv/bin/python studies/blip_stratified_sample.py --ifo L1
   --run O3a --per-bin 40 --outdir <path>` (idempotent — it skips bundles
   already on disk, so resuming is safe). Target is ~40 events/bin x 6
   frequency bins x 2 detectors before the in-band quality cut; expect roughly
   60-70% to survive the peak/floor>=10 cut based on the O3b stratified
   sample measured this session (72/85 wide-band, 54/85 narrow-band).

2. **Build the training set** once fetching is done (or "done enough" — a
   few hundred usable cores per detector is the target, not a hard
   threshold):
   ```
   ./.venv/bin/python studies/build_blip_training_set.py \
       --l1-dir <o3a L1 outdir> --h1-dir <o3a H1 outdir> --run O3a \
       --out <path>/blip_o3a_real.npz --plots <path>/plots
   ```
   Look at the plots it generates (`fig_population_overlay.pdf`,
   `fig_stages_examples.pdf`, `fig_pca_spectrum.pdf`) before trusting the
   output — a smoke-test run earlier this session caught a genuine secondary-
   glitch feature in one event this way (1/98 events after dedup showed a
   real ~10 sigma compound feature; expected background rate, not concerning,
   but worth a visual sanity pass on the real run's full population too).

3. **Train blip-v2**, matching the CCSN VAE's exact production config
   (`starccato_jax/scripts/run_training_for_defaults.sh`), just swapping the
   dataset:
   ```
   cd ../starccato_jax
   uv run train-vae --dataset <path>/blip_o3a_real.npz --latent-dim 5 \
       --epochs 1000 --cycles 0 --batch-size 64 --seed 2 --data-seed 0 \
       --use-capacity --capacity-start 0 --capacity-end 12 \
       --capacity-warmup-epochs 500 --beta-capacity 5 \
       --normalize-decoder-output --outdir out_blip_v2
   ```

4. **Validate on held-out O3b** (never train on O3b, only evaluate).
   Two gates, both must pass before this decoder replaces the production one:
   - **FF(blip-v2) vs real O3b blips, binned by peak frequency, must beat
     ccsne** across the frequency range now (unlike the current gengli-based
     decoder, which loses to ccsne almost everywhere in-band — see
     `studies/blip_fitting_factors.py` output from this session,
     `../blip_ff_study/blip_ff_L1.csv`, for the baseline it needs to beat).
   - **FF(blip-v2) vs held-out CCSN injections must stay LOW.** This is the
     real risk: a glitch model that's *good* at fitting clicks will also fit
     some genuine CCSN bounces, which would hurt signal recall in the full
     BCR analysis. Nothing in this session measured this trade-off yet — it's
     the first genuinely new validation Phase 1 needs.
   `studies/blip_fitting_factors.py` and `studies/blip_gengli_ff_by_freq.py`
   are both reusable for this (swap which decoder they load).

5. **Report back** with: final training-set size (per detector, pre/post
   dedup, pre/post quality cut), the two validation FF distributions above,
   and the population-overlay plot. Do not proceed to a full campaign rerun
   or touch the manuscript (`manuscript/ms.tex`,
   `manuscript/PRD_REFEREE_NOTES.md`) without those numbers reviewed by a
   human first — this is a decoder that a scientific claim will depend on.

## Things NOT to do

- Don't widen the extraction band "to be safe" — it was tried, it's worse,
  it's in the plan doc.
- Don't mix in gengli draws "for more data" — measured to contribute nothing
  in-band.
- Don't skip the GPS dedup in `build_blip_training_set.py`.
- Don't touch `unwhiten`'s `centre_idx` requirement (no default) — a caller
  that reintroduces a default of `n//2` will silently reproduce the original
  peak-misalignment bug (0.93 -> 0.008 match, measured this session).
- Don't train past Phase 1's validation gates without reporting the CCSN-
  injection FF number specifically — that's the number that decides if this
  is safe to deploy, not just whether it looks like a better blip model in
  isolation.
