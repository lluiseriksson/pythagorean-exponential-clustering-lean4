#!/usr/bin/env python3
import os, re, subprocess, sys

ALLOWED = {"propext", "Quot.sound"}
LEAN_DIR = os.path.dirname(os.path.abspath(__file__))

core = open(os.path.join(LEAN_DIR, "PythagoreanClustering", "CoreAlgebra.lean"), encoding="utf-8").read()
if re.search(r"\bsorry\b|\badmit\b|\bnative_decide\b|\baxiom\b", core):
    sys.exit("FORBIDDEN TOKEN IN CoreAlgebra.lean!")

proc = subprocess.run(["lake", "env", "lean", "Audit.lean"], cwd=LEAN_DIR, capture_output=True, text=True)
if proc.returncode != 0:
    print(proc.stdout)
    print(proc.stderr)
    sys.exit(f"Lean Audit failed: {proc.returncode}")

lines = proc.stdout.splitlines()
found = 0
all_axioms = set()
for line in lines:
    m1 = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]", line)
    m2 = re.match(r"^'([^']+)' does not depend on any axioms", line)
    if m1:
        found += 1
        axs = {a.strip() for a in m1.group(2).split(",") if a.strip()}
        bad = axs - ALLOWED
        if bad:
            sys.exit(f"FORBIDDEN AXIOMS on {m1.group(1)}: {bad}")
        all_axioms |= axs
    elif m2:
        found += 1

if found != 22:
    sys.exit(f"Expected 22 audited theorems, found {found}")

print(f"LAYER 3 PASS | {found}/22 theorems | 0 sorry | 0 native_decide | axioms={sorted(all_axioms)}")
