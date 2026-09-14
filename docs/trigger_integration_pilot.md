# Per-trigger evidence integration pilot

## What failed

The sampler completed, but its evidence estimate was not sufficiently reliable.
The dlogZ stop estimates remaining evidence conditional on the sampler having
explored the constrained prior correctly. It cannot certify that exploration.
A good-looking posterior likewise cannot certify the integral's normalization.

The exact answer is available only for a synthetic control, not for a real
trigger. For independent coordinates uniformly distributed on [0,1], use
L(u) = exp(-sum(((u-0.5)/sigma)**2)/2). Its integral is the product of
sqrt(2*pi)*sigma*erf(0.5/(sqrt(2)*sigma)). With five widths 0.08 and two
widths 0.001 and 0.0001, the analytic lnZ is -22.3141691421.

| Proposal | Repeat 1 lnZ | Repeat 2 lnZ |
|---|---:|---:|
| Original isotropic directions | -24.022881 | -26.894997 |
| 80% coordinate directions | -22.088056 | -21.916856 |
| Live-cloud covariance directions, 10% coordinate mixture | -22.227514 | -22.336189 |

All reached dlogZ=0.1. All controls use 250 live points and seeds 530000/1.
The original errors are much larger than the quoted ~0.33 nat uncertainties.
There is no VAE and only one mode in this control. This demonstrates a sampler
vulnerability to unequal parameter widths; it does not establish the exclusive
cause of every historical real-data or NUTS/Morph discrepancy.

## Model and output contract

The real-trigger pilot uses the existing loud blip e0 H1L1 bundle, known sky,
unknown polarization angle, source cross polarization zero, continuous arrival
time and unchanged latent/amplitude priors. The compact likelihood uses 32x
time interpolation and checks 16 posterior points against the direct version.
Polarization angle is distinct from source inclination: the training catalogue
remains optimally oriented. No VAE retraining was performed.

Each repeat integrates coherent signal, independent H1 glitch, and independent
L1 glitch evidence. In this relative-to-noise convention each noise lnZ=0.
With alpha=1 and beta=0.5:

    lnBCR = lnZ_signal - sum(logaddexp(log(0.5)+lnZ_glitch_i, log(0.5)))

The saved CSV retains all three terms, lnBCR, nominal propagated uncertainty,
runtime, and stopping status. Nominal uncertainty assumes independent term
errors and omits any sampler bias. A single-detector signal/glitch ranking is
not a network coherence test.

## Validation boundary

The covariance full-trigger pair completed with 500 live points per term:

| Seed | Signal lnZ | H1 glitch lnZ | L1 glitch lnZ | lnBCR | Sum of term runtimes |
|---|---:|---:|---:|---:|---:|
| 545000 | 2604.306322 | -1.280683 | 2596.228579 | 9.218860 | 274.60 s |
| 545001 | 2604.276661 | -1.254737 | 2596.274377 | 9.137702 | 307.26 s |

All six terms reached dlogZ=0.1 and passed the direct projection spot-check;
maximum absolute log-density discrepancy was 0.000169 nat. Each term's
between-repeat difference is below 0.046 nat. Nominal lnBCR uncertainty is
about 0.385 nat for each run. Runtime includes individual inference calls and
their compilation/checks, excludes acquisition and surrounding setup, and is
not a matched production speed benchmark. Output is in
`out_covariance_trigger/trigger_runs.csv` and `trigger_summary.json`.

This passes the local pair screen, but the coordinate signal estimates below
remain discrepant: 2602.072 versus 2604.306 exceeds the combined screen.
Do not convert the pair's small difference into an accuracy claim. A higher
live-point/replacement-chain check followed by matched noise and coherent
injection controls is the next numerical gate before a production adapter
and frozen campaign settings. Model/ranking calibration remains separate.

The coordinate proposal gives lnBCR 7.4411 and 8.5593 for this real blip.
Each evidence term passes the pre-existing within-pair screen of
max(0.5 nat, three combined quoted standard deviations). Nevertheless, the
signal terms differ from some other sampler configurations. Internal repeat
agreement is not sufficient to establish global accuracy. No result here is
production validated, and no estimates from disagreeing configurations are
averaged into a final trigger value.

A positive lnBCR for a known blip must remain visible. Integration accuracy and
classification performance are separate questions; zero is not a calibrated
detection threshold. Later noise, glitch and coherent-injection campaigns are
needed to measure ranking performance after freezing the numerical setup.

The covariance proposal is an isolated private-JAXNS-API experiment. It keeps
the live-cloud covariance fixed during each replacement chain, retains the
existing constrained slice bracket, and changes neither priors nor weights.
It is not yet a supported production adapter. Its promising analytic control
does not by itself validate real-trigger evidence or arbitrary multimodality.

## Reproduction

From starccato_lvk, using the existing uv environment:

    uv run python studies/coordinate_slice_check.py --strategy coordinate --outdir out_coordinate_gaussian --seeds 530000 530001
    uv run python studies/coordinate_slice_check.py --strategy covariance --outdir out_covariance_gaussian --seeds 530000 530001
    uv run python studies/coordinate_slice_check.py --strategy coordinate --real-trigger --outdir out_coordinate_trigger --nlive 500 --seeds 540000 540001
    uv run python studies/coordinate_slice_check.py --strategy covariance --real-trigger --outdir out_covariance_trigger --nlive 500 --seeds 545000 545001
    uv run python studies/check_trigger_repeatability.py out_coordinate_trigger
    uv run python studies/check_trigger_repeatability.py out_covariance_trigger

Choose fresh output paths when rerunning. The coordinate run began before the
strategy CLI selector was added; its original metadata omits that field.
No cluster jobs or production-default changes were made for this pilot.
The ten existing stopping-rule tests pass; the three new study scripts and
the setup helper compile, and git diff --check passes. Source/runtime snapshot:
`docs/trigger_pilot_provenance.json`.
