"""Optional motion feedback shared by all levels. Never reads the stage or clock."""
from collections import Counter, defaultdict
from copy import copy

import numpy as np

from .memory import MemoryController, MemoryHead


def motion_key(requested, dx, dy):
    # Preserve pixel distances. An automatic fly-out moves farther per
    # decision than an ordinary button press in the same direction.
    return f"{int(requested)},{int(dx)},{int(dy)}"


def fit_feedback(normal, corrections, min_count=5, agreement=0.8):
    """Use only consistent responses to deviations absent during ordinary play."""
    known = {motion_key(*row) for row in normal}
    counts = defaultdict(Counter)
    for requested, dx, dy, target in corrections:
        key = motion_key(requested, dx, dy)
        counts[key][int(target)] += 1
    rules = {}
    for key, votes in counts.items():
        action, n = votes.most_common(1)[0]
        if key not in known and n >= min_count and n >= agreement * sum(votes.values()):
            rules[key] = action
    return rules


class Controller:
    """Run a visual policy alone, with motion rules, or with a short object history."""

    def __init__(self, model, deterministic=True):
        self.model = model
        self.deterministic = deterministic
        self.rules = getattr(model, "motion_feedback", {})
        head = getattr(model, "object_memory", None)
        self.memory = MemoryController(model.policy, head) if isinstance(head, MemoryHead) else None
        self.previous = None
        self.action = np.array([0, 0])
        self.corrections = 0

    def fork(self):
        """Branch a trial without copying the policy or mutating the clean history."""
        other = copy(self)
        other.action = self.action.copy()
        if self.memory is not None:
            other.memory = copy(self.memory)
            # Rows and snapshots are immutable once observed.
            other.memory.window = self.memory.window.copy()
        return other

    def predict(self, obs, info):
        # The game keeps reading the last command through blank fly-out screens.
        if not obs.any():
            return self.action
        if self.memory is not None:
            move, base = self.memory.predict(obs, info["objects"], self.action[0], self.deterministic)
            self.corrections += int(move != base)
            self.action = np.array([move, 0])
            return self.action
        pos = info["x_pos"], info["y_pos"]
        correction = None
        if self.rules and self.previous is not None:
            key = motion_key(self.action[0], pos[0] - self.previous[0], pos[1] - self.previous[1])
            correction = self.rules.get(key)
        if correction is None:
            self.action, _ = self.model.predict(obs, deterministic=self.deterministic)
        else:
            self.action = np.array([correction, 0])
            self.corrections += 1
        self.previous = pos
        return self.action
