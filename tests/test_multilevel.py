"""Run with python -m unittest discover -s tests. No ROM or checkpoints needed."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np

from src import config as C
from src.control import Controller, fit_feedback
from src.env import LevelStart, parse_starts
from src.stages import active_lives, live_reset, settle
from tools.joint_train import example_weights
from tools.record_routes import EXPECTED, decode
from tools.recovery import aim, points
from tools.segment_search import beam_search


class FakeGame(gym.Env):
    initial_state = b"start"

    def reset(self, **kwargs):
        return self.initial_state, {}


class MultiLevelTests(unittest.TestCase):
    def test_start_cycles_include_only_requested_levels(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "second.state"
            path.write_bytes(gzip.compress(b"second"))
            (Path(root) / "unseen.state").write_bytes(gzip.compress(b"heldout"))
            starts = parse_starts(["L1=RESET", f"L2={path}"])
            env = LevelStart(FakeGame(), starts, 7)
            for _ in range(5):
                results = [env.reset(), env.reset()]
                self.assertEqual({info["start_state"]: obs for obs, info in results},
                                 {"L1": b"start", "L2": b"second"})

    def test_invalid_starts(self):
        for specs in ([], ["L1"], ["a=RESET", "a=RESET"], ["L4=missing.state"]):
            with self.assertRaises(ValueError):
                parse_starts(specs)

    def test_live_reset_retains_default(self):
        game = FakeGame()
        self.assertIsNone(live_reset(game)[0])
        self.assertEqual(game.reset()[0], b"start")

    def test_fly_in_does_not_count_temporary_bonus(self):
        def ram(lives, ctrl):
            r = np.zeros(2048, np.uint8)
            r[[C.ADDR_LIVES, C.ADDR_CTRL, C.ADDR_X_POS, C.ADDR_Y_POS]] = [lives, ctrl, 64, 142]
            return r
        env = Mock()
        env.unwrapped.get_ram.side_effect = [ram(6, 1), ram(6, 1), ram(5, 2), ram(5, 3), ram(5, 3)]
        lives = active_lives(env, 5)
        self.assertEqual(lives, 5)
        self.assertEqual(settle(env, lives), 3)
        env.unwrapped.get_ram.side_effect = [ram(5, 1), ram(4, 2)]
        with self.assertRaises(RuntimeError):
            settle(env, 5)

    def test_balanced_loss(self):
        w = example_weights([2, 8], [4, 6], .2).split([2, 8, 4, 6])
        np.testing.assert_allclose([v.sum().item() for v in w], [8, 8, 2, 2], rtol=1e-6)

    def test_training_excludes_held_out_times(self):
        for n, _, _ in EXPECTED:
            train, test = points(n, 180, 77)
            self.assertGreater(np.abs(train[:, None] - test).min(), 12)
            self.assertEqual(len(set(train)), 180)

    def test_action_recipe_lengths(self):
        data = json.loads(Path("tools/clear_moves.json").read_text())
        for key, (n, _, _) in zip(("L1", "L2", "L3"), EXPECTED):
            moves = decode(data[key])
            self.assertEqual(moves.shape, (n, 2))
            self.assertFalse(moves[:, 1].any())
        with self.assertRaises(ValueError):
            decode("10x2")

    def test_boss_search_requires_clear_on_both_replays(self):
        args = SimpleNamespace(seed=0, moves=[0], greedy_move=False, durations=[2],
                               activate=False, rank_powerups=False, rank_handoff_y=True,
                               workers=1, rounds=1, warmup=0, continuation=50, beam=1,
                               min_gain=30, require_clear=True, record_continuation=True)
        clear = dict(cleared=True, steps=40, max_x=120, min_y=10, max_y=110,
                     handoff_y=100, pu=0, loadout={}, survived_segments=True)
        for replay, expected in [(clear, clear), (dict(clear, cleared=False), None)]:
            with patch("tools.segment_search.rollout", side_effect=[clear, clear, replay]):
                result = beam_search(None, None, None, args, {"steps": 90})
                self.assertIs(result, expected)

    def test_feedback_suppresses_normal_and_ambiguous_motion(self):
        rules = fit_feedback([(0, 5, 0)], [(0, 5, 0, 3)] * 10 + [(0, 0, 5, 1)] * 8
                             + [(4, 0, -5, m) for m in (1, 2) for _ in range(6)])
        self.assertEqual(rules, {"0,0,5": 1})
        model = Mock(motion_feedback=rules)
        model.predict.return_value = (np.array([0, 0]), None)
        controller = Controller(model)
        frame = np.ones(1)
        self.assertEqual(controller.predict(frame, dict(x_pos=13, y_pos=50))[0], 0)
        self.assertEqual(controller.predict(frame, dict(x_pos=13, y_pos=55))[0], aim([0, -5]))
        self.assertEqual(controller.predict(np.zeros(1), {})[0], 1)
        self.assertEqual(controller.corrections, 1)
        self.assertEqual(model.predict.call_count, 1)


if __name__ == "__main__":
    unittest.main()
