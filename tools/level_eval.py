"""Headless, deterministic evaluation of one policy across explicit level starts."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from src import config as C
from src.control import Controller
from src.env import make_env, parse_starts
from src.stages import active_lives, live_reset, settle


def evaluate(model, starts, chain=False):
    env = make_env()
    results = []
    try:
        first = env.unwrapped.initial_state
        for name, path in starts.items():
            if chain and results:
                delay = settle(env, lives)
                obs, info = live_reset(env)
            else:
                delay = 0
                if path is None:
                    env.unwrapped.initial_state = first
                else:
                    with gzip.open(path, "rb") as f:
                        env.unwrapped.initial_state = f.read()
                obs, info = env.reset(seed=0)
            start = info["score"]
            lives = None
            controller = Controller(model)
            for steps in range(1, C.MAX_EPISODE_STEPS + 1):
                action = controller.predict(obs, info)
                lives = active_lives(env, lives)
                obs, _, term, trunc, info = env.step(action)
                if term or trunc:
                    break
            reason = ("life_loss" if info.get("life_lost") else "truncated" if trunc else
                      "clear" if info.get("stage_cleared") else "termination")
            result = dict(level=name, steps=steps, score=info["score"], gain=info["score"] - start,
                          outcome=reason, fly_in_steps=delay, corrections=controller.corrections)
            results.append(result)
            print(json.dumps(result), flush=True)
            if chain and reason != "clear":
                break
    finally:
        env.close()
    return results


def main():
    import torch
    from stable_baselines3 import PPO
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--starts", required=True, nargs="+", metavar="LABEL=STATE")
    p.add_argument("--chain", action="store_true",
                   help="continue live after clears, using only the first start and later labels")
    p.add_argument("--out", type=Path, help="optional new JSON results file")
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("Choose a new results path")
    try:
        starts = parse_starts(args.starts)
    except ValueError as exc:
        p.error(str(exc))
    torch.set_num_threads(1)
    results = evaluate(PPO.load(args.model, device="cpu"), starts, args.chain)
    if args.out:
        with args.out.open("x") as f:
            json.dump(dict(model=args.model, chain=args.chain, results=results), f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
