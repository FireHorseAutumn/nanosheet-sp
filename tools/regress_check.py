#!/usr/bin/env python3
"""regress_check.py — rerun a short host sweep and compare against the
committed reference CSV.

The behavioral tests are invariant under global rescalings (a wrong
degeneracy factor or unit conversion still converges, keeps the quantum
curve below the classical one, and satisfies the Gauss identity). This
check reruns the solver on a 7-point sweep and compares sheet densities
and subband energies against the committed artifacts, turning
data/results_ref.csv into a live pin for the absolute physics.

Usage: regress_check.py /path/to/sp_reference data/results_ref.csv
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

NS_TOL = 1e-9   # relative; same-platform reruns are deterministic
E_TOL = 1e-9    # eV, absolute


def load_csv(path):
    names, rows = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if names is None:
                names = line.split(",")
            else:
                rows.append([float(x) for x in line.split(",")])
    arr = np.array(rows)
    return {n: arr[:, i] for i, n in enumerate(names)}


def main():
    exe, ref_path = sys.argv[1], sys.argv[2]
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "regress.csv")
        r = subprocess.run([exe, "--vg-min", "-0.2", "--vg-max", "1.0",
                            "--vg-step", "0.2", "--out", out],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr)
            print("REGRESS-CHECK sweep run failed")
            return 1
        new = load_csv(out)
    ref = load_csv(ref_path)
    refidx = {round(v, 6): i for i, v in enumerate(ref["Vg"])}
    ecols = [f"E_d2_{k}" for k in range(1, 5)] + [f"E_d4_{k}" for k in range(1, 5)]
    ok = True
    worst_ns = 0.0
    worst_e = 0.0
    for i, v in enumerate(new["Vg"]):
        j = refidx.get(round(v, 6))
        if j is None:
            print(f"MISMATCH: Vg={v:.6f} not present in committed CSV")
            ok = False
            continue
        for key in ("Ns_quantum", "Ns_classical"):
            a, b = new[key][i], ref[key][j]
            rel = abs(a - b) / max(abs(b), 1.0)
            worst_ns = max(worst_ns, rel)
            if rel > NS_TOL:
                print(f"MISMATCH: {key} at Vg={v:.2f}: {a:.10e} vs committed "
                      f"{b:.10e} (rel {rel:.2e})")
                ok = False
        for c in ecols:
            d = abs(new[c][i] - ref[c][j])
            worst_e = max(worst_e, d)
            if d > E_TOL:
                print(f"MISMATCH: {c} at Vg={v:.2f}: abs diff {d:.2e} eV")
                ok = False
        for c in ("converged_q", "converged_cl"):
            if new[c][i] != ref[c][j]:
                print(f"MISMATCH: {c} at Vg={v:.2f}")
                ok = False
    print(f"regress vs committed: max Ns rel diff {worst_ns:.3e} "
          f"(tol {NS_TOL:g}), max E abs diff {worst_e:.3e} eV (tol {E_TOL:g})")
    print("REGRESS-CHECK " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
