"""Summarize repeated full-trigger evidence runs without hiding failed terms."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import expit

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("directory", type=Path)
args = p.parse_args()
rows = json.loads((args.directory / "results.json").read_text())
comparisons = []
if len(rows) >= 2:
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            for term in ["signal", "glitch_h1", "glitch_l1"]:
                x, y = a["terms"].get(term, {}), b["terms"].get(term, {})
                if "logZ" not in x or "logZ" not in y:
                    comparisons.append(
                        {
                            "term": term,
                            "seeds": [a["seed"], b["seed"]],
                            "passed": False,
                            "reason": "incomplete integration",
                        }
                    )
                    continue
                difference = abs(x["logZ"] - y["logZ"])
                tolerance = max(0.5, 3 * np.hypot(x["error"], y["error"]))
                comparisons.append(
                    {
                        "term": term,
                        "seeds": [a["seed"], b["seed"]],
                        "difference": float(difference),
                        "tolerance": float(tolerance),
                        "passed": bool(difference <= tolerance),
                    }
                )
complete = all(
    all(
        t.get("diagnostics", {}).get("converged", False)
        for t in r["terms"].values()
    )
    and len(r["terms"]) == 3
    for r in rows
)
passed = complete and len(rows) >= 2 and all(c["passed"] for c in comparisons)
summary = {
    "trigger": "real_blip_e0",
    "alpha": 1.0,
    "beta": 0.5,
    "repeatability_passed": passed,
    "production_validated": False,
    "lnBCR_candidates": [r.get("lnBCR") for r in rows],
    "comparisons": comparisons,
    "note": "A local repeated-trigger screen. Passing does not establish population calibration or global numerical accuracy.",
}
(args.directory / "trigger_summary.json").write_text(
    json.dumps(summary, indent=2)
)
with (args.directory / "trigger_runs.csv").open("w") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "trigger",
            "seed",
            "lnZ_signal",
            "lnZ_glitch_H1",
            "lnZ_glitch_L1",
            "lnBCR",
            "nominal_lnBCR_error",
            "term_runtime_seconds",
            "dlogZ_reached",
            "status",
        ],
    )
    writer.writeheader()
    for r in rows:
        t = r["terms"]
        if any(
            "logZ" not in t.get(k, {})
            for k in ["signal", "glitch_h1", "glitch_l1"]
        ):
            writer.writerow(
                {
                    "trigger": "real_blip_e0",
                    "seed": r["seed"],
                    "dlogZ_reached": False,
                    "status": "incomplete integration",
                }
            )
            continue
        variance = t["signal"]["error"] ** 2 + sum(
            (expit(t[k]["logZ"]) * t[k]["error"]) ** 2
            for k in ["glitch_h1", "glitch_l1"]
        )
        writer.writerow(
            {
                "trigger": "real_blip_e0",
                "seed": r["seed"],
                "lnZ_signal": t["signal"]["logZ"],
                "lnZ_glitch_H1": t["glitch_h1"]["logZ"],
                "lnZ_glitch_L1": t["glitch_l1"]["logZ"],
                "lnBCR": r["lnBCR"],
                "nominal_lnBCR_error": np.sqrt(variance),
                "term_runtime_seconds": sum(v["seconds"] for v in t.values()),
                "dlogZ_reached": all(
                    v["diagnostics"]["dlogz_reached"] for v in t.values()
                ),
                "status": "pilot only; production unvalidated",
            }
        )
print(json.dumps(summary, indent=2))
