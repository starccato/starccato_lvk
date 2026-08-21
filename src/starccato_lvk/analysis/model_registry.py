"""Resolve a decoder from either a registered name or a trained model directory.

`starccato_jax.waveforms.get_model` only knows the two decoders shipped with
the library ("ccsne", "blip"). Phase 1 of the blip-prior rebuild produces a
locally trained decoder (blip-v2) that lives in an output directory and has no
registered name, and the Phase 2 pilot has to run the BCR analysis against it
to measure signal recall -- the number that decides whether it can replace the
production glitch prior.

`StarccatoVAE` already accepts an arbitrary `model_dir`, so the only thing
missing is a way to say "use this directory" wherever a model name is accepted.
This keeps that translation in one place rather than sprinkling isinstance
checks through the analysis, and keeps `starccato_jax` untouched.

A spec is treated as a directory if it is not a registered name and points at a
directory containing `model.h5`; anything else raises rather than silently
falling back, because a typo'd path that quietly loaded the production decoder
would produce a plausible-looking run of the wrong model.
"""

from __future__ import annotations

from pathlib import Path

from starccato_jax.waveforms import MODELS, get_model
from starccato_jax.vae import StarccatoVAE

MODEL_FNAME = "model.h5"


def resolve_model(spec: str):
    """Return a decoder for `spec`: a registered name or a model directory."""
    if spec in MODELS:
        return get_model(spec)

    path = Path(spec).expanduser()
    if path.is_dir() and (path / MODEL_FNAME).is_file():
        return StarccatoVAE(model_dir=str(path))

    raise ValueError(
        f"Unknown model {spec!r}: not one of {MODELS} and not a directory "
        f"containing {MODEL_FNAME}. Pass a registered name or the output "
        f"directory of a trained model (e.g. .../out_blip_v2)."
    )


def model_label(spec: str) -> str:
    """Short, filename-safe identifier for a spec, for run tagging//metadata."""
    return spec if spec in MODELS else Path(spec).expanduser().name


def is_blip_like(spec: str) -> bool:
    """Whether `spec` names a blip (glitch-morphology) decoder.

    The analysis samples blip decoders with `chain_method="sequential"` rather
    than "vectorized". That choice keys off the model name, so a directory spec
    such as `.../out_blip_v2` would silently fall through to "vectorized" and
    change sampler behaviour without changing anything visible in the run
    configuration -- a difference that would be very hard to attribute later.

    Matching on the label keeps a locally trained blip decoder on the same
    sampling path as the registered one. It is a naming convention, so keep
    "blip" in the directory name of any retrained glitch prior.
    """
    return "blip" in model_label(spec).lower()
