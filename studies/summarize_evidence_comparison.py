"""Collect local comparison artifacts; never turn an unresolved reference into truth."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from evidence_comparison_models import CASES, TERMS

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--directories", nargs="+", type=Path, required=True)
p.add_argument("--outdir", type=Path, required=True)
a = p.parse_args()
a.outdir.mkdir(exist_ok=True, parents=True)
rows = []
for directory in a.directories:
    path = directory / "results.json"
    if not path.exists():
        continue
    for r in json.loads(path.read_text()):
        r["directory"] = str(directory)
        rows.append(r)
references = {
    (r["case"], r["model"]): r for r in rows if r["method"] == "reference"
}
comparisons = []
flat = []
for r in rows:
    terms = r["terms"]
    complete = all("logZ" in terms.get(k, {}) for k in TERMS)
    nominal = (
        np.sqrt(
            terms["signal"]["error"] ** 2
            + sum(
                (expit(terms[t]["logZ"]) * terms[t]["error"]) ** 2
                for t in TERMS[1:]
            )
        )
        if complete
        else None
    )
    entry = {
        "case": r["case"],
        "model": r["model"],
        "method": r["method"],
        "seed": r["seed"],
        "lnBCR": r.get("lnBCR"),
        "nominal_lnBCR_error": nominal,
        "seconds_including_setup": sum(
            t.get("seconds", 0) + t.get("setup_seconds", 0)
            for t in terms.values()
        ),
        "complete": complete,
        "production_validated": False,
        "directory": r["directory"],
        "diagnostic_passed": bool(
            complete
            and all(
                (
                    t.get("weight_screen_passed", False)
                    if r["method"].startswith("importance")
                    else t.get("valid", False)
                )
                and t.get("projection_max_error", float("inf")) < 0.01
                for t in terms.values()
            )
        ),
        "wall_seconds_including_audit": (
            sum(t["wall_seconds_including_audit"] for t in terms.values())
            if all("wall_seconds_including_audit" in t for t in terms.values())
            else None
        ),
    }
    for t in TERMS:
        entry["lnZ_" + t] = terms.get(t, {}).get("logZ")
    ref = references.get((r["case"], r["model"]))
    if r["method"].startswith("importance") and ref is not None:
        term_pass = []
        for t in TERMS:
            x, y = terms.get(t, {}), ref["terms"].get(t, {})
            c = {
                "case": r["case"],
                "term": t,
                "seed": r["seed"],
                "passed": False,
            }
            if "logZ" in x and "logZ" in y:
                difference = abs(x["logZ"] - y["logZ"])
                tolerance = max(0.5, 3 * np.hypot(x["error"], y["error"]))
                c.update(
                    difference=difference,
                    tolerance=tolerance,
                    passed=bool(
                        difference <= tolerance
                        and x.get("weight_screen_passed", False)
                        and x.get("projection_max_error", float("inf")) < 0.01
                        and y.get("valid", False)
                    ),
                    weight_screen=x.get("weight_screen_passed", False),
                )
            comparisons.append(c)
            term_pass.append(c["passed"])
        entry["local_reference_screen_passed"] = all(term_pass)
    flat.append(entry)
fields = list(dict.fromkeys(k for r in flat for k in r))
with (a.outdir / "comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(flat)
(a.outdir / "comparison.json").write_text(
    json.dumps(
        {
            "rows": flat,
            "term_comparisons": comparisons,
            "note": "Development pilot. Reference NS is not independently certified. Linear and VAE evidences belong to different waveform priors; only within-model estimators should agree.",
        },
        indent=2,
    )
)
print(json.dumps(flat, indent=2))
