"""Collect position corrections or compare controllers on disjoint perturbations."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src import config as C
from src.control import Controller
from src.env import LifeForceWrapper, make_env

# Position deltas before scaling for ship speed.
DIRECTIONS = {("RIGHT" in m) - ("LEFT" in m) + 1j * (("DOWN" in m) - ("UP" in m)): i
              for i, m in enumerate(C.MOVES)}
STACK = C.FRAME_STACK
LABEL_STEPS = 6
CHECK_STEPS = 48
TEST_STEPS = 300


def points(n, count, seed):
    """Fixed test points. Exclude their neighborhoods even when training with new seeds."""
    if n < 650:
        raise ValueError("Need at least 650 decisions for this benchmark")
    test = np.linspace(200, n - 400, 10, dtype=int)
    pool = np.arange(30, n - CHECK_STEPS - 30)
    pool = pool[(np.abs(pool[:, None] - test) > 12).all(axis=1)]
    rng = np.random.default_rng(seed)
    train = np.sort(rng.choice(pool, size=count, replace=False))
    return train, test


def xy(info):
    return np.array([info["x_pos"], info["y_pos"]], dtype=int)


def aim(delta):
    dx, dy = np.sign(delta)
    return DIRECTIONS[complex(dx, dy)]


class Branches:
    """Cache exact emulator prefixes. Validate each restored stack and RAM before use."""

    def __init__(self, env, demo, times):
        self.env = env
        self.game = env
        while not isinstance(self.game, LifeForceWrapper):
            self.game = self.game.env
        with np.load(demo) as f:
            self.actions = f["actions"]
            obs = f["obs"]
        self.snapshots = {}
        self.reference = {}
        self.locations = []
        self.objects = []
        self.histories = {}
        current, info = env.reset(seed=0)
        times = set(times)
        for t, action in enumerate(self.actions):
            self.locations.append(xy(info))
            self.objects.append(info["objects"])
            if t + STACK in times:
                self.snapshots[t + STACK] = env.unwrapped.em.get_state()
            if t in times:
                self.reference[t] = env.unwrapped.get_ram().copy()
            if not np.array_equal(current, obs[t]):
                raise ValueError(f"Demo does not match this reset at step {t}")
            current, _, term, trunc, info = env.step(action)
            if (term or trunc) and t + 1 != len(self.actions):
                raise ValueError(f"Reference terminated early at {t + 1}")
        if not info.get("stage_cleared") or info.get("life_lost") or trunc:
            raise ValueError("Use a verified full clear as the reference route")
        self.obs = obs

    def resume(self, t):
        self.env.reset()
        self.game.restore_branch(self.snapshots[t], t - STACK)
        for action in self.actions[t - STACK:t]:
            obs, _, term, trunc, info = self.env.step(action)
            if term or trunc:
                raise RuntimeError("Branch terminated before intervention")
        if (not np.array_equal(obs, self.obs[t]) or
                not np.array_equal(self.env.unwrapped.get_ram(), self.reference[t])):
            raise RuntimeError(f"Branch diverged at step {t}")
        return obs, info

    def collect(self, t, forced):
        """Steer back toward the route, then validate by following its remaining actions."""
        self.resume(t)
        obs, _, term, trunc, info = self.env.step([forced, 0])
        if term or trunc or np.array_equal(xy(info), self.locations[t + 1]):
            return []
        displacement = xy(info) - self.locations[t]
        samples = []
        for offset in range(1, CHECK_STEPS + 1):
            i = t + offset
            move = int(self.actions[i, 0])
            if offset <= LABEL_STEPS and not np.array_equal(obs, self.obs[i]):
                if not np.array_equal(xy(info), self.locations[i]):
                    move = aim(self.locations[i + 1] - xy(info))
                samples.append((obs, [move, 0], t, forced, displacement, info["objects"], offset))
            # After the labels, skip image processing for the survival check.
            env = self.env if offset < LABEL_STEPS else self.game
            obs, _, term, trunc, info = env.step([move, 0])
            if term or trunc:
                return []
            if offset == LABEL_STEPS and not np.array_equal(xy(info), self.locations[i + 1]):
                return []
        return samples

    def evaluate(self, t, forced, model):
        before, prior_info = self.resume(t)
        if model is not None:
            # A cold start even one window back can change the prior commands.
            # Advance once from reset, then fork the history for each intervention.
            if model not in self.histories or self.histories[model][0] > t:
                self.histories[model] = (0, Controller(model))
            start, clean = self.histories[model]
            if clean.memory is not None:
                for i in range(start, t):
                    clean.predict(self.obs[i], {"objects": self.objects[i]})
                self.histories[model] = (t, clean)
            controller = clean.fork()
            # Issue a command as usual. The environment alone overrides it.
            # Controllers never see the forced move or the reference actions.
            controller.predict(before, prior_info)
        obs, _, term, trunc, info = self.env.step([forced, 0])
        changed = not np.array_equal(xy(info), self.locations[t + 1])
        if term or trunc:
            return changed, 0, False
        for j in range(1, TEST_STEPS + 1):
            action = (self.actions[t + j] if model is None else
                      controller.predict(obs, info))
            obs, _, term, trunc, info = self.env.step(action)
            if term or trunc:
                return changed, j, bool(info.get("stage_cleared") and not info.get("life_lost"))
        return changed, TEST_STEPS, True


def benchmark(branches, times, paths, out):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    models = {str(p): PPO.load(p, device="cpu") for p in paths}
    models["replay"] = None
    rows = []
    for t in times:
        x, y = branches.locations[t]
        for move in (4 if x < 124 else 3, 2 if y < 111 else 1):
            forced = 0 if move == branches.actions[t, 0] else move
            for label, model in models.items():
                changed, steps, success = branches.evaluate(t, forced, model)
                rows.append(dict(prefix=t, forced=forced, changed=changed, model=label,
                                 steps=steps, survived=success))
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for label in models:
        cases = [row for row in rows if row["model"] == label and row["changed"]]
        print(label, sum(row["survived"] for row in cases), "/", len(cases))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", required=True)
    p.add_argument("--initial-state", help="omit for Level 1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=180, help="number of training points")
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--evaluate", nargs="+", help="evaluate checkpoints instead of collecting data")
    p.add_argument("--fresh", action="store_true", help="additional test points away from training")
    args = p.parse_args()
    ext = ".csv" if args.evaluate else ".npz"
    if args.out.exists() or args.out.suffix != ext or args.count < 1 or not C.AUTO_BUY:
        p.error(f"Require a new {ext} path, positive count and AUTO_BUY")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.demo) as demo:
        n = len(demo["actions"])
    train, test = points(n, args.count, args.seed)
    if args.fresh:
        if not args.evaluate:
            p.error("--fresh is for evaluation only")
        # Keep new tests away from both previous test points and correction labels.
        pool = np.arange(100, n - TEST_STEPS - 40)
        pool = pool[(np.abs(pool[:, None] - np.r_[train, test]) > 10).all(axis=1)]
        test = np.sort(np.random.default_rng(2026).choice(pool, 10, replace=False))
    env = make_env(initial_state=args.initial_state)
    try:
        branches = Branches(env, args.demo, test if args.evaluate else train)
        if args.evaluate:
            benchmark(branches, test, args.evaluate, args.out)
            return
        rng = np.random.default_rng(args.seed)
        data = []
        for t in train:
            for move in rng.permutation([1, 2, 3, 4]):
                samples = branches.collect(t, int(move))
                if samples:
                    data.extend(samples)
                    break
        if not data:
            raise SystemExit("No verified corrections")
        obs, actions, prefixes, forced, displacements, objects, offsets = zip(*data)
        _, first = np.unique(prefixes, return_index=True)
        # For each verified branch, keep the motion actually observed in RAM
        # after the deviation, plus the first demonstrated correction.
        corrections = np.column_stack((branches.actions[np.asarray(prefixes)[first], 0],
                                       np.asarray(displacements)[first], np.asarray(actions)[first, 0]))
        normal = np.column_stack((branches.actions[:-1, 0], np.diff(branches.locations, axis=0)))
        with args.out.open("xb") as f:
            np.savez_compressed(f, obs=obs, actions=actions, prefixes=prefixes, forced=forced,
                                objects=objects, offsets=offsets,
                                test=test, seed=args.seed, normal=normal, corrections=corrections)
        print(f"{len(set(prefixes))}/{len(train)} verified recoveries, {len(data)} labels")
    finally:
        env.close()


if __name__ == "__main__":
    main()
