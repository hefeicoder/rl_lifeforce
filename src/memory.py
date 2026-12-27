"""Short, causal history of visual decisions and nearby moving objects."""
from collections import deque

import numpy as np
import torch
from torch import nn

from . import config as C

HISTORY = 16
NEAREST = 6
MOVES = len(C.MOVES)
DIRECTIONS = np.array([(("RIGHT" in m) - ("LEFT" in m), ("DOWN" in m) - ("UP" in m))
                       for m in C.MOVES], np.float32)


def active_slots(scene):
    x, y, sprite = scene[2:].T
    return (sprite != 0) & (x > 0) & (y > 0) & (y < 208)


def scene_features(objects, previous, command):
    """Encode ship motion and the nearest active slots in ship-relative coordinates."""
    now = objects.astype(np.float32)
    before = now if previous is None else previous.astype(np.float32)
    ship = now[0, :2]
    motion = (ship - before[0, :2]) / 5
    requested = DIRECTIONS[command]
    player = np.concatenate((ship / 128 - 1, motion, requested, motion - requested))

    # Slots 0 and 1 are reserved for players. Empty slots retain stale positions.
    xy = now[2:, :2]
    active = active_slots(now)
    delta = xy - ship
    distance = np.linalg.norm(delta, axis=1)
    nearest = np.argsort(np.where(active, distance, np.inf), kind="stable")[:NEAREST]
    velocity = xy - before[2:, :2]
    # Ignore new slots, screen wraps and likely slot reuse.
    tracked = active_slots(before) & (np.abs(velocity).max(axis=1) <= 32) & (previous is not None)
    velocity[~tracked] = 0
    slots = np.column_stack((delta / 128, velocity / 16, distance / 128, tracked, active))
    slots[~active] = 0
    return np.concatenate((player, slots[nearest].ravel())).astype(np.float32)


@torch.no_grad()
def visual_logits(policy, images):
    """Use the frozen visual policy's movement scores in both training and play."""
    features = policy.extract_features(images)
    return policy.action_net(policy.mlp_extractor.forward_actor(features))[:, :MOVES]


class MemoryHead(nn.Module):
    """Learn a residual over the frozen actor. Every window starts with zero state."""

    def __init__(self, history=HISTORY, use_objects=True):
        super().__init__()
        self.history = history
        self.use_objects = use_objects
        self.gru = nn.GRU(MOVES + 8 + (7 * NEAREST if use_objects else 0), 128, batch_first=True)
        self.readout = nn.Linear(128, MOVES)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, windows):
        logits = windows[:, :, :MOVES]
        scene = windows[:, :, MOVES:self.gru.input_size]
        _, hidden = self.gru(torch.cat((torch.tanh(logits / 6), scene), dim=-1))
        return logits[:, -1] / 2 + self.readout(hidden[0])


class MemoryController:
    """Keep history local to one controller, never in the shared checkpoint."""

    def __init__(self, policy, head):
        self.policy = policy
        self.head = head
        self.window = deque(maxlen=head.history)
        self.previous = None

    @torch.inference_mode()
    def predict(self, obs, objects, command, deterministic):
        image = torch.as_tensor(obs, device=self.policy.device).unsqueeze(0)
        logits = visual_logits(self.policy, image)[0].cpu()
        scene = scene_features(objects, self.previous, command)
        self.previous = objects
        row = torch.cat((logits, torch.from_numpy(scene)))
        if not self.window:
            self.window.extend([torch.zeros_like(row)] * (self.head.history - 1))
        self.window.append(row)
        scores = self.head(torch.stack(list(self.window)).unsqueeze(0))[0]
        move = scores.argmax() if deterministic else torch.distributions.Categorical(logits=scores).sample()
        return int(move), int(logits.argmax())
