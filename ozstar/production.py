"""Check the production preflight seal and resolve one matched Slurm task."""
import hashlib
import json
from pathlib import Path
import re
import sys


def checked_groups(root):
    seal = json.loads((root / "launch-ready.json").read_text())
    if set(seal) != {"config.json", "inventory.json"}:
        raise ValueError("Invalid preflight seal")
    for name, digest in seal.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Preflight seal mismatch: {name}")
    inv = json.loads((root / "inventory.json").read_text())
    groups = inv["groups"]
    if inv["fixture"] or len(groups) != 1000 or len(set(groups)) != 1000:
        raise ValueError("Expected 1,000 audited prospective groups, not historical fixtures")
    if not all(re.fullmatch(r"(?:H1|L1)_[0-9]+", group) for group in groups):
        raise ValueError("Unexpected group ID")
    cases = ("real_glitch", "noise", "inj_ccsn")
    expected = {f"{group}_{cat}" for group in groups for cat in cases}
    if len(inv["cases"]) != 3000 or set(inv["cases"]) != expected:
        raise ValueError("Expected one real blip, noise-only and CCSN case per group")
    return groups, cases


if __name__ == "__main__":
    mode, path, *args = sys.argv[1:]
    groups, cases = checked_groups(Path(path))
    if mode == "check" and not args:
        print("Production seal verified: 1,000 groups / 3,000 cases")
    elif mode == "cases" and len(args) == 1 and 0 <= int(args[0]) < len(groups):
        print(*(f"{groups[int(args[0])]}_{cat}" for cat in cases), sep="\n")
    else:
        raise SystemExit("Usage: production.py check RUN | cases RUN INDEX")
