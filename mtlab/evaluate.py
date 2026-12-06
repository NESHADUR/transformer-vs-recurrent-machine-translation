# -*- coding: utf-8 -*-
"""Stand-alone evaluation of finished runs.

    python -m mtlab.evaluate --run runs/en-de/transformer_s13 --beam 4
    python -m mtlab.evaluate --all --split test
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

from . import config as C
from .engine import evaluate_checkpoint


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate trained checkpoints.")
    p.add_argument("--run", default=None, help="one run directory (containing best.pt)")
    p.add_argument("--all", action="store_true", help="evaluate every run under --root")
    p.add_argument("--root", default=C.RUNS_ROOT, help="root directory holding runs")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--beam", type=int, default=1, help="1 = greedy, >1 = beam search")
    p.add_argument("--no-bootstrap", action="store_true", help="skip bootstrap CIs")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.run and not args.all:
        print("specify --run <dir> or --all")
        return 2

    if args.run:
        run_dirs = [args.run]
    else:
        run_dirs = sorted(d for d in glob.glob(os.path.join(args.root, "*", "*"))
                          if os.path.isdir(d) and os.path.exists(os.path.join(d, "best.pt")))
    if not run_dirs:
        print(f"no runs with best.pt found under {args.root}")
        return 2

    failures = 0
    for run_dir in run_dirs:
        try:
            evaluate_checkpoint(run_dir, split=args.split, beam=args.beam,
                                bootstrap=not args.no_bootstrap, verbose=True)
        except Exception as exc:  # keep going; report at the end
            failures += 1
            print(f"  !! {run_dir}: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"\nEvaluated {len(run_dirs) - failures}/{len(run_dirs)} runs.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
