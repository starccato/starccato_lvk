"""Count candidate O3b blip hosts before any strain download or evidence fit."""
import argparse
from bisect import bisect_left
import csv
import json
import math
from pathlib import Path

DETECTORS = ("H1", "L1")
MIN_SEPARATION = 70


def development_epochs(history_paths, blip_meta):
    excluded = {det: set() for det in DETECTORS}
    provenance = json.loads(blip_meta.read_text())["training_data"]["split_provenance"]
    for key in ("train_event_ids", "validation_event_ids"):
        if not provenance.get(key):
            raise ValueError(f"Missing grouped blip provenance: {key}")
        for label in provenance[key]:
            det, gps = label.split(":")
            excluded[det].add(float(gps))
    for path in history_paths:
        plan = json.loads(path.read_text())
        for det, gps in plan["excluded_gps"]:
            excluded[det].add(float(gps))
        for event in plan["events"]:
            excluded[event["host"]].add(float(event["gps"]))
            for detector_choices in event["data_sources"].values():
                for det, record in detector_choices.items():
                    excluded[det].add(float(record["source_gps"]))
    return {det: sorted(values) for det, values in excluded.items()}


def near(value, epochs):
    i = bisect_left(epochs, value)
    return any(abs(value - t) < MIN_SEPARATION for t in epochs[max(0, i - 1):i + 1])


def count(path, epochs):
    with path.open(newline="") as f:
        times = sorted(
            float(row["event_time"]) for row in csv.DictReader(f)
            if row["ml_label"] == "Blip" and float(row["ml_confidence"]) >= .9
            and float(row["duration"]) >= .125 and math.isfinite(float(row["event_time"]))
        )
    remaining = [t for t in times if not near(t, epochs)]
    separated = []
    for t in remaining:
        if not separated or t - separated[-1] >= MIN_SEPARATION:
            separated.append(t)
    return dict(catalog_blips=len(times), after_known_exclusions=len(remaining),
                separated_host_upper_bound=len(separated), excluded_epochs=len(epochs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog-dir", type=Path, required=True)
    p.add_argument("--history", type=Path, nargs="+", required=True)
    p.add_argument("--blip-metadata", type=Path, required=True)
    a = p.parse_args()
    epochs = development_epochs(a.history, a.blip_metadata)
    result = {det: count(a.catalog_dir / f"{det}_O3b.csv", epochs[det]) for det in DETECTORS}
    print(json.dumps(result, indent=2))
    print("Host-only upper bounds for these exclusions; not an approved production cohort.")
