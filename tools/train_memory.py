"""Fit a short GRU on frozen visual scores, player motion and object tracks."""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.nn import functional as F

from src import config as C
from src.memory import HISTORY, MemoryHead, scene_features, visual_logits


def encode(policy, demo):
    if "objects" not in demo:
        raise ValueError("Re-record the route and recovery examples with object snapshots")
    images = torch.from_numpy(demo["obs"])
    objects, moves = demo["objects"], demo["actions"][:, 0]
    if (len(images) != len(moves) or objects.shape != (len(moves), C.OBJECT_SLOTS, 3)
            or not len(images) or tuple(images.shape[1:]) != policy.observation_space.shape):
        raise ValueError("Inconsistent demonstration shapes")
    scores = torch.cat([visual_logits(policy, batch) for batch in images.split(64)])
    return scores, objects, moves, images.flatten(1).any(dim=1).bool().numpy()


def sequence(scores, objects, moves, previous=None, command=0):
    """The input for t uses only the command issued at t-1, never the forced action."""
    rows = []
    for obj, move in zip(objects, moves):
        rows.append(scene_features(obj, previous, command))
        previous, command = obj, move
    return torch.cat((scores, torch.from_numpy(np.stack(rows))), dim=1)


def windows(rows, history):
    padded = F.pad(rows, (0, 0, history - 1, 0))
    return padded.unfold(0, history, 1).transpose(1, 2)


def level_examples(route, recovery, prefixes, offsets, history):
    """Return clean, first correction and follow-up examples for one level."""
    scores, objects, moves, visible = route
    clean = sequence(scores[visible], objects[visible], moves[visible])
    route_windows = windows(clean, history)
    rs, ro, rm, rv = recovery
    if len(prefixes) != len(rm) or len(offsets) != len(rm):
        raise ValueError("Missing recovery timing")
    branches, labels, first = [], [], []
    for t in np.unique(prefixes):
        ix = np.flatnonzero(prefixes == t)
        # The visual collector omits frames identical to the reference. Never
        # splice across a gap or substitute the clean ship position for a deviation.
        if not np.array_equal(offsets[ix], np.arange(1, len(ix) + 1)) or not rv[ix].all():
            continue
        if t < 0 or t >= len(moves) or not visible[t]:
            raise ValueError("Recovery prefix is outside the visible route")
        prefix = route_windows[visible[:t+1].sum() - 1]
        branch = sequence(rs[ix], ro[ix], rm[ix], objects[t], moves[t])
        joined = torch.cat((prefix[1:], branch))
        branches.append(joined.unfold(0, history, 1).transpose(1, 2))
        labels.extend(rm[ix])
        first.extend(offsets[ix] == 1)
    if not branches or all(first):
        raise ValueError("No complete recovery sequences")
    x, y, mask = torch.cat(branches), torch.tensor(labels).long(), torch.tensor(first)
    return [(route_windows, torch.from_numpy(moves[visible]).long()),
            (x[mask], y[mask]), (x[~mask], y[~mask])]


def train(head, levels, epochs, lr):
    # Equal weight per level. Emphasize the rare first decision after a deviation.
    x, y = [torch.cat(parts) for parts in zip(*(pair for level in levels for pair in level))]
    sizes = [len(labels) for level in levels for _, labels in level]
    weights = torch.cat([torch.full((n,), share / n)
                         for n, share in zip(sizes, [.4, .4, .2] * len(levels))])
    weights /= weights.mean()
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    best, state = None, None
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(y)).split(256):
            loss = F.cross_entropy(head(x[idx]), y[idx], reduction="none")
            opt.zero_grad(set_to_none=True)
            (loss * weights[idx]).mean().backward()
            opt.step()
        with torch.no_grad():
            scores = torch.cat([head(batch) for batch in x.split(512)])
            errors = [int(part.sum()) for part in (scores.argmax(1) != y).split(sizes)]
            clean, first, later = (sum(errors[i::3]) for i in range(3))
            print(f"epoch {epoch} errors: clean={clean} first={first} later={later}", flush=True)
            # Only use training labels for selection. Test points and Level 4
            # are reserved for emulator evaluation after the checkpoint is fixed.
            if clean == 0 and (best is None or first + later < best):
                state = {k: v.clone() for k, v in head.state_dict().items()}
                best = first + later
                print(f"selected epoch {epoch}", flush=True)
                if best == 0:
                    break
    if state is None:
        raise RuntimeError("No epoch preserved the clean routes")
    head.load_state_dict(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="joint visual checkpoint")
    parser.add_argument("--data", type=Path, required=True, help="directory with l1..3 and r1..3 NPZs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--history", type=int, choices=range(1, HISTORY + 1), default=HISTORY)
    parser.add_argument("--no-objects", action="store_true", help="ablate nearby objects, retain ship motion")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".zip" or not C.AUTO_BUY:
        parser.error("Require a fresh .zip path and AUTO_BUY")
    if args.epochs < 1 or args.lr <= 0:
        parser.error("Use positive epochs and learning rate")
    torch.set_num_threads(4)
    model = PPO.load(args.base, device="cpu")
    model.policy.set_training_mode(False)
    torch.manual_seed(args.seed)
    head = MemoryHead(args.history, not args.no_objects)
    levels = []
    for i in (1, 2, 3):
        with np.load(args.data / f"l{i}.npz") as route, np.load(args.data / f"r{i}.npz") as recovery:
            examples = level_examples(encode(model.policy, route), encode(model.policy, recovery),
                                      recovery["prefixes"], recovery["offsets"], args.history)
        print(f"L{i}: {[len(y) for _, y in examples]} examples", flush=True)
        levels.append(examples)
    train(head, levels, args.epochs, args.lr)
    model.motion_feedback = {}
    model.object_memory = head.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
