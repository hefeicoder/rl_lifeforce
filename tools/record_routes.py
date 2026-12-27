"""Regenerate the three demonstration files and settled starts from controller input."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from src import config as C
from src.env import make_env
from src.stages import active_lives, live_reset, settle

EXPECTED = [(3642, 2932, 1), (4721, 5511, 0), (3013, 8688, 1)]


def decode(text):
    moves = []
    for pair in text.split():
        movement, count = map(int, pair.split("x"))
        if not 0 <= movement < len(C.MOVES) or not 1 <= count <= C.MAX_EPISODE_STEPS:
            raise ValueError(f"Invalid movement run {pair}")
        moves.extend([[movement, 0]] * count)
    return np.array(moves, dtype=np.int64)


def record(env, root):
    routes = json.loads(Path(__file__).with_name("clear_moves.json").read_text())
    obs, info = env.reset(seed=0)
    for i, (steps, score, vertical) in enumerate(EXPECTED, start=1):
        actions = decode(routes[f"L{i}"])
        if len(actions) != steps:
            raise ValueError(f"L{i} expected {steps} actions")
        frames, objects = [], []
        lives = None
        for t, action in enumerate(actions, 1):
            frames.append(obs)
            objects.append(info["objects"])
            lives = active_lives(env, lives)
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        if (t != steps or trunc or not info.get("stage_cleared") or info.get("life_lost")
                or info["score"] != score or info["stage_vertical"] != vertical):
            raise RuntimeError(f"L{i} route diverged at step {t}: {info}")
        delay = settle(env, lives)
        state = env.unwrapped.em.get_state()
        obs, info = live_reset(env)
        if info["stage_vertical"] != vertical or info["score"] != score:
            raise RuntimeError(f"Unexpected L{i+1} start: {info}")
        with (root / f"l{i}.npz").open("xb") as f:
            np.savez_compressed(f, obs=frames, actions=actions, objects=objects)
        directory = root / "heldout" if i == len(EXPECTED) else root
        directory.mkdir(exist_ok=True)
        with gzip.open(directory / f"l{i+1}_start.state", "xb") as f:
            f.write(state)
        print(f"L{i} cleared in {steps}, score {score}, {delay} fly-in steps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory under demos/")
    args = parser.parse_args()
    if not C.AUTO_BUY or C.FRAME_SKIP != 4 or C.FRAME_STACK != 4 or C.FRAME_SIZE != 128:
        parser.error("Use the original frame and auto-buy settings")
    args.out.mkdir(parents=True, exist_ok=False)
    env = make_env()
    try:
        record(env, args.out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
