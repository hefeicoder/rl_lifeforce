"""ROM-free checks for perception, sequence construction and live playback."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from stable_baselines3.common.save_util import data_to_json, json_to_data

from src import config as C
from src.control import Controller
from src.env import object_snapshot
from src.memory import MOVES, NEAREST, MemoryHead, scene_features
from tools.recovery import Branches
from tools.train_memory import level_examples, sequence, windows


def scene(x=100):
    objects = np.zeros((C.OBJECT_SLOTS, 3), dtype=np.uint8)
    objects[0] = [x, 90, 129]
    return objects


class MemoryTests(unittest.TestCase):
    def test_ram_snapshot_is_independent_and_uses_parallel_tables(self):
        ram = np.zeros(2048, np.uint8)
        ram[[C.ADDR_X_POS + 2, C.ADDR_Y_POS + 2, C.ADDR_SPRITE + 2]] = [42, 75, 15]
        objects = object_snapshot(ram)
        ram.fill(0)
        np.testing.assert_array_equal(objects[2], [42, 75, 15])

    def test_object_ranking_signed_velocity_and_stale_slots(self):
        before, now = scene(95), scene()
        before[3] = [110, 87, 10]
        now[2:7] = [[150, 90, 1], [105, 90, 11], [101, 90, 0], [100, 220, 3], [0, 85, 1]]
        features = scene_features(now, before, 4)
        np.testing.assert_allclose(features[2:8], [1, 0, 1, 0, 0, 0])
        slots = features[8:].reshape(NEAREST, 7)
        np.testing.assert_allclose(slots[0], [5/128, 0, -5/16, 3/16, 5/128, 1, 1])
        np.testing.assert_allclose(slots[1], [50/128, 0, 0, 0, 50/128, 0, 1])
        self.assertFalse(slots[2:].any())
        before[3, 0] = 250
        for prev in (before, None):
            self.assertFalse(scene_features(now, prev, 0)[8:].reshape(-1, 7)[0, [2, 3, 5]].any())

    def test_recovery_windows_are_causal_and_separate(self):
        def demo(steps, moves):
            scores = torch.tensor(steps).float()[:, None].repeat(1, MOVES)
            objects = np.stack([scene(100 + i) for i in steps])
            return scores, objects, np.array(moves), np.ones(len(moves), bool)
        route = demo([0, 1, 2, 3], [1, 2, 3, 4])
        recovery = demo([11, 12, 21, 22, 31], [5, 6, 7, 8, 1])
        clean, first, later = level_examples(route, recovery, np.array([1, 1, 2, 2, 3]),
                                             np.array([1, 2, 1, 2, 2]), 3)
        self.assertEqual(clean[0][1, :, 0].tolist(), [0, 0, 1])
        self.assertEqual(first[0][:, :, 0].tolist(), [[0, 1, 11], [1, 2, 21]])
        self.assertEqual(later[0][:, :, 0].tolist(), [[1, 11, 12], [2, 21, 22]])
        self.assertEqual(first[1].tolist(), [5, 7])
        # The command before the first recovery is the one the actor requested.
        self.assertEqual(first[0][0, -1, MOVES+4:MOVES+6].tolist(), [0, 1])
        self.assertEqual(later[0][0, -1, MOVES+4:MOVES+6].tolist(), [-1, -1])

    def test_live_history_matches_training_and_resets(self):
        scores = torch.eye(MOVES)[:5]
        moves = np.arange(5)
        objects = np.stack([scene(100 + i) for i in range(5)])
        expected = windows(sequence(scores, objects, moves), 3)
        saved = data_to_json({"object_memory": MemoryHead(history=3)})
        model = SimpleNamespace(policy=SimpleNamespace(device="cpu"), **json_to_data(saved))
        live = Controller(model)
        with patch("src.memory.visual_logits", side_effect=scores.split(1)):
            for i, obj in enumerate(objects):
                action = live.predict(np.ones(1), {"objects": obj})
                self.assertEqual(action.tolist(), [i, 0])
                self.assertIs(live.predict(np.zeros(1), {}), action)
                torch.testing.assert_close(torch.stack(list(live.memory.window)), expected[i])
        fresh = Controller(model)
        self.assertFalse(fresh.memory.window)
        self.assertIsNone(fresh.memory.previous)
        trial = live.fork()
        trial.memory.window.clear()
        self.assertEqual(len(live.memory.window), 3)
        self.assertIs(trial.memory.head, live.memory.head)

    def test_history_and_objects_influence_learned_scores(self):
        # Probe nonzero readout weights. Initialization deliberately preserves the base.
        head = MemoryHead(history=3)
        torch.nn.init.eye_(head.readout.weight)
        inputs = torch.zeros(1, 3, head.gru.input_size, requires_grad=True)
        head(inputs).sum().backward()
        self.assertGreater(inputs.grad[0, 0, MOVES+8:].abs().sum(), 0)
        ship = MemoryHead(history=3, use_objects=False)
        torch.nn.init.eye_(ship.readout.weight)
        changed = inputs.detach().clone()
        changed[:, :, MOVES+8:] = 1
        torch.testing.assert_close(ship(inputs), ship(changed))

    def test_benchmark_warms_history_without_revealing_override(self):
        branches = Mock()
        branches.histories = {}
        branches.obs = np.arange(10)
        branches.objects = list(range(10))
        branches.resume.return_value = (8, {"objects": 8})
        branches.locations = np.zeros((10, 2))
        branches.env.step.return_value = (9, 0, True, False, dict(x_pos=1, y_pos=1))
        with patch("tools.recovery.Controller") as cls:
            controller = cls.return_value
            model = object()
            Branches.evaluate(branches, 8, 4, model)
            Branches.evaluate(branches, 8, 3, model)
        self.assertEqual([call.args[0] for call in controller.predict.call_args_list], list(range(8)))
        self.assertEqual(controller.fork.call_count, 2)
        self.assertEqual([c.args[0] for c in controller.fork.return_value.predict.call_args_list], [8, 8])
        self.assertEqual([c.args[0] for c in branches.env.step.call_args_list], [[4, 0], [3, 0]])


if __name__ == "__main__":
    unittest.main()
