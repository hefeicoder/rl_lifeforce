"""Clone full routes and optional recovery demonstrations into one movement policy."""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from src import config as C


@torch.no_grad()
def encode(policy, path):
    """Cache the frozen convolutional features once per example."""
    with np.load(path) as demo:
        images = torch.from_numpy(demo["obs"])
        moves = torch.from_numpy(demo["actions"][:, 0]).long()
    if (len(images) != len(moves) or not len(moves)
            or tuple(images.shape[1:]) != policy.observation_space.shape
            or images.dtype != torch.uint8 or moves.min() < 0 or moves.max() >= len(C.MOVES)):
        raise ValueError(f"Invalid demonstration: {path}")
    # Black transition screens have identical inputs and conflicting actions.
    # level_eval retains the previous movement through these screens.
    visible = images.flatten(1).any(dim=1).bool()
    if not visible.any():
        raise ValueError(f"All observations are blank: {path}")
    images, moves = images[visible], moves[visible]
    features = torch.cat([policy.features_extractor.cnn(batch.float() / 255)
                          for batch in images.split(64)])
    print(f"{path}  {len(moves)} steps", flush=True)
    return features, moves


def example_weights(lengths, recovery_lengths, share):
    """Give each level equal total loss weight, split across its two datasets."""
    fraction = share if recovery_lengths else 0.
    chunks = [torch.full((n,), (1 - fraction) / n) for n in lengths]
    chunks.extend(torch.full((n,), fraction / n) for n in recovery_lengths)
    weights = torch.cat(chunks)
    return weights / weights.mean()


@torch.no_grad()
def margins(net, x, y):
    logits = torch.cat([net(b)[:, :len(C.MOVES)] for b in x.split(512)])
    correct = logits.gather(1, y[:, None]).squeeze(1)
    logits.scatter_(1, y[:, None], -torch.inf)
    return correct - logits.amax(dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--routes", nargs="+", required=True, help="one full demo per level")
    p.add_argument("--recoveries", nargs="+", default=[], help="in the same order as --routes")
    p.add_argument("--share", type=float, default=0.2, help="fraction of loss assigned to recovery")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not C.AUTO_BUY or args.out.suffix != ".zip" or args.out.exists():
        p.error("Require AUTO_BUY and a fresh .zip output")
    if args.recoveries and (len(args.recoveries) != len(args.routes) or not 0 < args.share < 1):
        p.error("Supply one recovery file per level and a share in (0, 1)")
    if args.epochs < 1 or args.lr <= 0:
        p.error("Expected positive epochs and learning rate")
    torch.set_num_threads(4)
    model = PPO.load(args.base, device="cpu", custom_objects={"object_memory": None})
    # Any existing rules were fitted against the old actor's commands.
    if hasattr(model, "motion_feedback"):
        del model.motion_feedback
    torch.manual_seed(args.seed)
    data = [encode(model.policy, path) for path in args.routes + args.recoveries]
    sizes = [len(labels) for _, labels in data]
    routes = sizes[:len(args.routes)]
    weights = example_weights(routes, sizes[len(routes):], args.share)
    x, y = [torch.cat(tensors) for tensors in zip(*data)]
    del data
    # AUTO_BUY ignores activation. The critic is inherited, not fitted here.
    net = nn.Sequential(model.policy.features_extractor.linear, model.policy.action_net)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    best = None
    for epoch in range(1, args.epochs + 1):
        # A few mistakes can derail an entire route. Finish by giving more
        # weight to the clean paths, keeping the recovery data in the mix.
        if args.recoveries and epoch == int(args.epochs * 0.8):
            weights = example_weights(routes, sizes[len(routes):], args.share / 10)
            opt.param_groups[0]["lr"] *= 0.4
        for indices in torch.randperm(len(y)).split(128):
            scores = net(x[indices])[:, :len(C.MOVES)]
            loss = nn.functional.cross_entropy(scores, y[indices], reduction="none")
            opt.zero_grad(set_to_none=True)
            (loss * weights[indices]).mean().backward()
            opt.step()
        delta = margins(net, x, y)
        errors = [int((m <= 0).sum()) for m in delta.split(sizes)]
        minimum = float(delta[:sum(routes)].min())
        print(f"epoch {epoch} errors {errors}  min route margin {minimum:.3f}", flush=True)
        # Require all reference moves to be greedy. Keep the best recovery fit
        # satisfying that constraint and verify the resulting model in the emulator.
        misses = sum(errors[len(routes):])
        if minimum > 0.01 and (best is None or misses < best):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            model.save(args.out)
            print(f"saved {args.out} at epoch {epoch}", flush=True)
            best = misses
            if not best:
                break
        if epoch == int(args.epochs * 0.7):
            opt.param_groups[0]["lr"] *= 0.25
    if best is None:
        raise SystemExit("No checkpoint preserved every reference movement")


if __name__ == "__main__":
    main()
