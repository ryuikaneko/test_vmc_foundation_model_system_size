#!/usr/bin/env python3
"""Generate exact finite-L Bethe-ansatz energies for the periodic XXX chain."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from chain.bethe import solve_ground_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L-min", type=int, default=8)
    ap.add_argument("--L-max", type=int, default=256)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "references" / "chain_bethe_finite.csv"))
    args = ap.parse_args()
    if args.L_min % 2 or args.L_max % 2 or args.step <= 0:
        raise SystemExit("L-min/L-max must be even and step positive")
    rows = []
    for L in range(args.L_min, args.L_max + 1, args.step):
        r = solve_ground_state(L)
        rows.append({k: r[k] for k in ("L", "N", "E_total", "E_per_site", "residual_max", "iterations")})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
