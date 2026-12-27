"""Attach motion feedback learned from verified branches to a frozen policy."""
import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from src.control import fit_feedback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--recoveries", required=True, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.suffix != ".zip":
        p.error("Choose a fresh .zip output path")
    normal, corrections = [], []
    for path in args.recoveries:
        with np.load(path) as demo:
            normal.extend(demo["normal"])
            corrections.extend(demo["corrections"])
    rules = fit_feedback(normal, corrections)
    if not rules:
        raise SystemExit("No reliable feedback rules found")
    model = PPO.load(args.model, device="cpu", custom_objects={"object_memory": None})
    model.motion_feedback = rules
    model.save(args.out)
    print(f"{len(corrections)} training cases, learned {rules}")


if __name__ == "__main__":
    main()
