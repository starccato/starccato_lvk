"""Offline checks with synthetic pulses only."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cores import (
    ARMS,
    CORE,
    LENGTH,
    RATE,
    Sample,
    normalize,
    signed,
    training_rows,
    transform,
)


def fixture():
    rng = np.random.default_rng(41)
    time = (np.arange(512) - 256) / RATE
    frequency = rng.uniform(350, 700, (48, 1))
    pulse = np.cos(2 * np.pi * frequency * time) * np.exp(
        -((time / 0.006) ** 2)
    )
    cores = pulse + rng.normal(0, 0.04, pulse.shape)
    psd = np.full((len(cores), LENGTH // 2 + 1), np.inf)
    psd[:, 1200:3201] = np.linspace(1, 2, 2001) * 1e-46
    psd[::2, 2000] = np.inf
    return Sample(cores, psd, np.arange(len(cores)).astype(str), 32)


class StudyTest(unittest.TestCase):
    def test_input_guards(self):
        for field, index, value in (
            ("groups", -1, "0"),
            ("cores", (0, 256), -1),
            ("psd", (0, 0), 1),
            ("psd", (0, 2001), np.nan),
        ):
            sample = fixture()
            getattr(sample, field)[index] = value
            with self.assertRaises(ValueError):
                Sample(**vars(sample))

    def test_train_only_projection(self):
        for arm in ARMS:
            sample = fixture()
            train, val, scale = training_rows(sample, arm)
            np.testing.assert_array_equal(train[::2], -train[1::2])
            np.testing.assert_array_equal(val[::2], -val[1::2])
            np.testing.assert_allclose(train.std(axis=1), 1)
            if arm == "direct":
                np.testing.assert_allclose(
                    val, signed(normalize(sample.cores[32:])), atol=1e-12
                )
            sample.cores[32:, :200] *= 100
            changed, _, new_scale = training_rows(sample, arm)
            np.testing.assert_array_equal(changed, train)
            self.assertEqual(new_scale, scale)

    def test_frequency_grid(self):
        sample = fixture()
        padded = np.zeros(LENGTH)
        padded[CORE] = sample.cores[0]
        spectrum = np.fft.rfft(padded)
        spectrum[~np.isfinite(sample.psd[0])] = 0
        for operation, factor in (
            ("mask", 1),
            ("color", RATE * 1e-23),
            ("whiten", 1e23 / RATE),
        ):
            psd = np.where(np.isfinite(sample.psd[:1]), 1e-46, np.inf)
            actual = transform(sample.cores[:1], psd, operation)
            expected = np.fft.irfft(spectrum * factor)[CORE]
            np.testing.assert_allclose(
                actual[0], expected, rtol=1e-10, atol=1e-14 * factor
            )

    def test_curves_reject_mismatched_inputs(self):
        from curves import plot

        report = dict(
            train_events=32,
            validation_events=16,
            target_sha256="a",
            psd_sha256="b",
            fits=[dict(arm="direct", seed=0, mean_mse={})],
        )
        for field in ("psd_sha256", "target_sha256"):
            changed = dict(report, train_events=64)
            changed[field] = "changed"
            with self.assertRaisesRegex(ValueError, "identical targets"):
                plot([report, changed], "synthetic")

    def test_entry_point(self):
        script = Path(__file__).with_name("study.py").resolve()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root / "sample.npz", **vars(fixture()))

            def run(action, *options, failure=None):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(script),
                        action,
                        "--inputs",
                        "sample.npz",
                        *options,
                    ],
                    cwd=root,
                    env=dict(
                        os.environ, MPLBACKEND="Agg", JAX_PLATFORMS="cpu"
                    ),
                    capture_output=True,
                    text=True,
                )
                if failure:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(failure, result.stderr)
                    return
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])
                return json.loads(result.stdout.splitlines()[-1])

            trained = run("fit", "--workspace", "fresh", "--epochs", "2")
            self.assertEqual(trained["validation_events"], 16)
            self.assertEqual(
                set(trained["fits"][0]["mean_mse"]), {"pca5", "pca8", "vae5"}
            )
            run("fit", "--workspace", "fresh", failure="FileExistsError")
            self.assertEqual(run("score", "--models", "fresh"), trained)
            (root / "fresh" / "pca5.npz").write_bytes(b"broken")
            run("score", "--models", "fresh", failure="changed pca5.npz")


if __name__ == "__main__":
    unittest.main()
