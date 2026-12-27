"""Train a PPO agent on Life Force Level 1.

Usage:
  python -m src.train                      # full run (config.TOTAL_TIMESTEPS)
  python -m src.train --timesteps 50000    # short run
  python -m src.train --smoke              # tiny end-to-end sanity run

Note: stable-retro allows only ONE emulator per process, so we use
SubprocVecEnv (one env per subprocess). DummyVecEnv would crash for N_ENVS > 1.
"""
import argparse
import datetime
import os
import re
from collections import deque

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from . import config as C
from .env import make_thunk, parse_starts

VECNORM_NAME = "vecnormalize.pkl"   # canonical name (final save)


def vecnorm_for(ckpt):
    """Find the reward-norm stats saved beside a checkpoint, for --resume.

    CheckpointCallback(save_vecnormalize=True) writes per-checkpoint stats named
    '<prefix>_vecnormalize_<N>_steps.pkl' next to each '<prefix>_<N>_steps.zip', so
    any mid-run checkpoint is independently resumable. The final save writes the
    canonical 'vecnormalize.pkl'. Prefer the exact per-checkpoint file, else fall
    back to the canonical name (also covers '..._final.zip').
    """
    d = os.path.dirname(ckpt) or "."
    m = re.match(r"(.+?)_(\d+)_steps\.zip$", os.path.basename(ckpt))
    if m:
        cand = os.path.join(d, f"{m.group(1)}_vecnormalize_{m.group(2)}_steps.pkl")
        if os.path.exists(cand):
            return cand
    return os.path.join(d, VECNORM_NAME)


class LifeForceStatsCallback(BaseCallback):
    """Log Life-Force-specific metrics to TensorBoard:

      reward/total, reward/score, reward/alive, reward/death, reward/clear
        -> per-episode reward broken into its components (rolling mean)
      lifeforce/stage_clears, lifeforce/clear_rate
        -> level-clear progress
    """

    def __init__(self, window=100):
        super().__init__()
        self._clears = 0
        self._episodes = 0
        self._comp = deque(maxlen=window)    # recent per-episode reward-component dicts
        self._best_score = 0                 # all-time max ABSOLUTE in-game score (progress marker)
        self._recent = deque(maxlen=window)  # recent end-of-episode absolute scores
        # survival time (= distance in this auto-scroller). The cleaner progress metric
        # once score is de-weighted (best_score stops tracking distance when the agent
        # scores less per distance). best_steps rising = the agent is getting FURTHER.
        self._best_steps = 0
        self._recent_steps = deque(maxlen=window)
        # true furthest screen-x reached (forward-progress proxy at the camp-left wall).
        # Pair with steps: max_x up + steps recovering = basin escape; max_x up but
        # steps collapsing = ratchet coeff too high.
        self._best_max_x = 0
        self._recent_max_x = deque(maxlen=window)
        # Vertical-stage screen-position diagnostics. These deliberately have no
        # "best" semantics: top/bottom position is tactical, not level progress.
        self._recent_min_y = deque(maxlen=window)
        self._recent_max_y = deque(maxlen=window)
        self._recent_mean_y = deque(maxlen=window)
        # SAME metrics but only for curriculum-start episodes (e.g. l3_wall). With
        # curriculum_mix<1, the full-level starts survive ~880 steps and pollute the
        # aggregate best_steps; this bucket is the clean drill-section signal.
        self._curr_steps = deque(maxlen=window)
        self._curr_max_x = deque(maxlen=window)
        self._curr_best_steps = 0
        self._levels = {}
        self._curr_best_max_x = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if info.get("stage_cleared"):
                self._clears += 1
            rc = info.get("reward_components")
            if rc is not None:             # set by LifeForceWrapper at episode end
                self._episodes += 1
                self._comp.append(rc)
                sc = int(info.get("score", 0))   # absolute score — the save state preserves it,
                st = int(info.get("ep_steps", 0))
                label = info.get("start_state")
                if label and label != "level_start" and not info.get("curriculum_start"):
                    recent = self._levels.setdefault(label, deque(maxlen=self._comp.maxlen))
                    recent.append((st, bool(info.get("stage_cleared"))))
                    self.logger.record(f"levels/{label}/steps", np.mean([x[0] for x in recent]))
                    self.logger.record(f"levels/{label}/clear_rate", np.mean([x[1] for x in recent]))
                self._recent.append(sc)          # so "best ever" rising past the wall (~2620)
                self._best_score = max(self._best_score, sc)  # = a breakthrough, regardless of start
                self._recent_steps.append(st)
                self._best_steps = max(self._best_steps, st)
                mx = int(info.get("max_x", 0))                # true furthest screen-x this episode
                self._recent_max_x.append(mx)
                self._best_max_x = max(self._best_max_x, mx)
                if info.get("min_y") is not None:
                    self._recent_min_y.append(float(info["min_y"]))
                    self._recent_max_y.append(float(info["max_y"]))
                    self._recent_mean_y.append(float(info["mean_y"]))
                if info.get("curriculum_start"):              # drill-section episodes only
                    self._curr_steps.append(st)
                    self._curr_max_x.append(mx)
                    self._curr_best_steps = max(self._curr_best_steps, st)
                    self._curr_best_max_x = max(self._curr_best_max_x, mx)

        self.logger.record("lifeforce/stage_clears", self._clears)
        if self._episodes:
            self.logger.record("lifeforce/clear_rate", self._clears / self._episodes)
        self.logger.record("lifeforce/best_score", self._best_score)        # all-time
        self.logger.record("lifeforce/best_steps", self._best_steps)        # all-time furthest (distance)
        if self._recent:
            self.logger.record("lifeforce/recent_best_score", max(self._recent))  # current capability
        if self._recent_steps:
            self.logger.record("lifeforce/recent_best_steps", max(self._recent_steps))  # current furthest
        if self._recent_max_x:
            self.logger.record("lifeforce/best_max_x", self._best_max_x)               # all-time furthest x
            self.logger.record("lifeforce/recent_max_x",
                               sum(self._recent_max_x) / len(self._recent_max_x))       # recent mean max_x
        if self._recent_mean_y:
            self.logger.record("lifeforce/recent_min_y",
                               sum(self._recent_min_y) / len(self._recent_min_y))
            self.logger.record("lifeforce/recent_max_y",
                               sum(self._recent_max_y) / len(self._recent_max_y))
            self.logger.record("lifeforce/recent_mean_y",
                               sum(self._recent_mean_y) / len(self._recent_mean_y))
        if self._curr_steps:   # clean drill-section (curriculum-start) signal
            self.logger.record("curr/recent_best_steps", max(self._curr_steps))
            self.logger.record("curr/best_steps", self._curr_best_steps)
            self.logger.record("curr/recent_max_x", sum(self._curr_max_x) / len(self._curr_max_x))
            self.logger.record("curr/best_max_x", self._curr_best_max_x)
        if self._comp:
            n = len(self._comp)
            for k in self._comp[0]:              # score, alive, death, clear, powerup
                self.logger.record(f"reward/{k}", sum(c[k] for c in self._comp) / n)
            self.logger.record("reward/total",
                               sum(sum(c.values()) for c in self._comp) / n)
        return True


def build_vec_env(n_envs, load_norm=None, initial_state=None,
                  curriculum_glob=None, curriculum_mix=None,
                  frame_skip=None, reward_score_scale=None, reward_alive=None,
                  reward_death=None, reward_xpos=None, x_front_frac=None,
                  reward_xmax=None, reward_move_cost=None, reward_churn=None,
                  level_starts=None):
    # Order: SubprocVecEnv -> VecMonitor (logs RAW episode returns) -> VecNormalize
    # (normalizes only what the algorithm trains on; raw reward_components in info
    # are untouched, so TensorBoard reward/* stays interpretable).
    base = VecMonitor(SubprocVecEnv([
        make_thunk(seed=i, initial_state=initial_state, level_starts=level_starts,
                   curriculum=not level_starts,
                   curriculum_glob=curriculum_glob,
                   curriculum_mix=curriculum_mix, frame_skip=frame_skip,
                   reward_score_scale=reward_score_scale,
                   reward_alive=reward_alive,
                   reward_death=reward_death,
                   reward_xpos=reward_xpos,
                   x_front_frac=x_front_frac,
                   reward_xmax=reward_xmax,
                   reward_move_cost=reward_move_cost,
                   reward_churn=reward_churn)
        for i in range(n_envs)]))
    if not C.NORM_REWARD:
        return base
    if load_norm and os.path.exists(load_norm):
        print(f"Loading reward-norm stats from {load_norm}")
        return VecNormalize.load(load_norm, base)
    return VecNormalize(base, norm_obs=False, norm_reward=True,
                        clip_reward=C.CLIP_REWARD, gamma=C.GAMMA)


def linear_schedule(initial, floor=0.0):
    """LR schedule: progress_remaining goes 1 -> 0, decaying `initial` down to
    `floor * initial` (floor=0.0 anneals all the way to zero)."""
    def f(progress_remaining):
        return (floor + (1.0 - floor) * progress_remaining) * initial
    return f


def resolve_device(device):
    """Resolve --device. SB3's own 'auto' only ever picks CUDA-or-CPU (never MPS),
    so on Apple Silicon 'auto' would silently train on CPU. We benchmarked the PPO
    learn phase (batch-1024 conv backprop) at ~85% of wall-clock and MPS ~2.5x
    faster end-to-end than CPU (and CPU thermally throttles on long runs), so we
    prefer MPS when available. Pass --device cpu to force CPU."""
    if device == "auto":
        try:
            import torch
            if torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
    return device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=C.TOTAL_TIMESTEPS)
    p.add_argument("--n-envs", type=int, default=C.N_ENVS)
    p.add_argument("--smoke", action="store_true", help="tiny sanity run")
    p.add_argument("--resume", default=None, help="path to a checkpoint .zip to continue from")
    p.add_argument("--initial-state", default=None, dest="initial_state",
                   help="gzipped emulator state used as the real reset target "
                        "(e.g. states/l2_start.state); distinct from curriculum")
    p.add_argument("--level-starts", nargs="+", metavar="LABEL=STATE",
                   help="balanced episodes, e.g. L1=RESET L2=states/l2_start.state. "
                        "Disables curriculum and defaults to zero horizontal shaping.")
    p.add_argument("--device", default="auto",
                   help="torch device: 'auto' (=mps on Apple Silicon, ~2.5x faster) / 'cpu' / 'mps'")
    p.add_argument("--save-freq", type=int, default=C.CHECKPOINT_EVERY,
                   help="save a checkpoint every N total timesteps")
    p.add_argument("--run-name", default=None, dest="run_name",
                   help="name for this run's output folder (default: timestamp)")
    p.add_argument("--ent-coef", type=float, default=None, dest="ent_coef",
                   help="override entropy coefficient (higher = more exploration; default config.ENT_COEF)")
    p.add_argument("--batch-size", type=int, default=None, dest="batch_size",
                   help="minibatch size (default config.BATCH_SIZE); larger = better GPU utilization")
    p.add_argument("--n-steps", type=int, default=None, dest="n_steps",
                   help="rollout length per env (default config.N_STEPS); fresh runs only")
    p.add_argument("--n-epochs", type=int, default=None, dest="n_epochs",
                   help="PPO passes per rollout (default config.N_EPOCHS)")
    p.add_argument("--curriculum-glob", default=None, dest="curriculum_glob",
                   help="glob for curriculum start-states (default: all states/*.state); "
                        "e.g. 'states/l3_wall.state' to drill ONE section")
    p.add_argument("--curriculum-mix", type=float, default=None, dest="curriculum_mix",
                   help="P(episode starts from a curriculum state vs the level start); "
                        f"default C.CURRICULUM_MIX={C.CURRICULUM_MIX}")
    p.add_argument("--frame-skip", type=int, default=None, dest="frame_skip",
                   help=f"override env frame-skip for this run (default C.FRAME_SKIP={C.FRAME_SKIP})")
    p.add_argument("--reward-score-scale", type=float, default=None,
                   help=f"override score-delta reward scale (default {C.REWARD_SCORE_SCALE})")
    p.add_argument("--reward-alive", type=float, default=None,
                   help=f"override per-step alive reward (default {C.REWARD_ALIVE})")
    p.add_argument("--reward-death", type=float, default=None,
                   help=f"override life-loss penalty magnitude (default {C.REWARD_DEATH})")
    p.add_argument("--reward-xpos", type=float, default=None,
                   help=f"override forward-position per-step reward (default {C.REWARD_XPOS})")
    p.add_argument("--x-front-frac", type=float, default=None,
                   help=f"override forward-position reward gate (default {C.X_FRONT_FRAC})")
    p.add_argument("--reward-move-cost", type=float, default=None, dest="reward_move_cost",
                   help=f"per-step penalty for movement != HOLD (default C.REWARD_MOVE_COST="
                        f"{C.REWARD_MOVE_COST}); anti-jitter, prefers stillness")
    p.add_argument("--reward-churn", type=float, default=None, dest="reward_churn",
                   help=f"per-step penalty when the movement action CHANGES vs the previous "
                        f"step (default C.REWARD_CHURN={C.REWARD_CHURN}); targets vibration")
    p.add_argument("--reward-xmax", type=float, default=None,
                   help=f"override episode-local x-ratchet reward scale (default {C.REWARD_XMAX})")
    p.add_argument("--gamma", type=float, default=None,
                   help="discount factor (default config.GAMMA); raise (e.g. 0.997) to "
                        "propagate delayed payoffs further back (e.g. a fork's reward)")
    args = p.parse_args()
    starts = None
    if args.level_starts:
        if args.initial_state or args.curriculum_glob or args.curriculum_mix:
            p.error("--level-starts replaces --initial-state and the save-state curriculum")
        try:
            starts = parse_starts(args.level_starts)
        except ValueError as exc:
            p.error(str(exc))
        if args.reward_xpos is None:
            args.reward_xpos = 0.0
        if args.reward_xmax is None:
            args.reward_xmax = 0.0
        print("Balanced level starts:", starts)

    if args.smoke:
        args.timesteps, args.n_envs = 4096, 2

    # Each run gets its own folder so resumed runs don't overwrite each other's
    # checkpoints (SB3 resets the step counter on resume). The TensorBoard run
    # uses the same name, so curves and checkpoints line up.
    run_name = args.run_name or datetime.datetime.now().strftime("run-%Y%m%d-%H%M%S")
    run_dir = os.path.join(C.CHECKPOINT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run: {run_name}  ->  checkpoints in {run_dir}/ , TensorBoard run '{run_name}'")

    # On resume, load that checkpoint's normalization stats from beside it.
    load_norm = vecnorm_for(args.resume) if args.resume else None
    venv = build_vec_env(args.n_envs, load_norm=load_norm,
                         initial_state=args.initial_state, level_starts=starts,
                         curriculum_glob=args.curriculum_glob,
                         curriculum_mix=args.curriculum_mix,
                         frame_skip=args.frame_skip,
                         reward_score_scale=args.reward_score_scale,
                         reward_alive=args.reward_alive,
                         reward_death=args.reward_death,
                         reward_xpos=args.reward_xpos,
                         x_front_frac=args.x_front_frac,
                         reward_xmax=args.reward_xmax,
                         reward_move_cost=args.reward_move_cost,
                         reward_churn=args.reward_churn)
    if not starts and (args.curriculum_glob or args.curriculum_mix is not None):
        import glob as _glob
        pat = args.curriculum_glob or os.path.join(C.CURRICULUM_DIR, "*.state")
        mix = C.CURRICULUM_MIX if args.curriculum_mix is None else args.curriculum_mix
        print(f"Curriculum: mix={mix}  states={_glob.glob(pat)}")
    if args.initial_state:
        print(f"Real reset state: {args.initial_state}")
    if args.frame_skip is not None:
        print(f"Frame skip override: {args.frame_skip} (config default {C.FRAME_SKIP})")
    reward_overrides = {
        "score_scale": args.reward_score_scale,
        "alive": args.reward_alive,
        "death": args.reward_death,
        "xpos": args.reward_xpos,
        "x_front_frac": args.x_front_frac,
        "xmax": args.reward_xmax,
        "move_cost": args.reward_move_cost,
        "churn": args.reward_churn,
    }
    reward_overrides = {k: v for k, v in reward_overrides.items() if v is not None}
    if reward_overrides:
        print(f"Reward overrides: {reward_overrides}")

    device = resolve_device(args.device)
    print(f"Device: {device}")
    ent_coef = args.ent_coef if args.ent_coef is not None else C.ENT_COEF
    batch_size = args.batch_size or C.BATCH_SIZE
    n_steps = args.n_steps or C.N_STEPS
    n_epochs = args.n_epochs or C.N_EPOCHS
    gamma = args.gamma or C.GAMMA
    if args.resume:
        print(f"Resuming from {args.resume}")
        # The GRU is fitted separately to a frozen actor and would become stale.
        model = PPO.load(args.resume, env=venv, tensorboard_log=C.TB_LOG_DIR, device=device,
                         custom_objects={"object_memory": None})
        model.ent_coef = ent_coef          # allow raising exploration on resume
        model.batch_size, model.n_epochs = batch_size, n_epochs  # safe to change on resume
        model.gamma = gamma                # used in GAE during rollout; takes effect on resume
        if args.n_steps and args.n_steps != model.n_steps:
            print("warning: --n-steps only takes effect on a fresh run (it sizes the "
                  "rollout buffer at construction); ignoring on resume")
    else:
        lr = linear_schedule(C.LEARNING_RATE, C.LR_FLOOR) if C.LR_ANNEAL else C.LEARNING_RATE
        model = PPO(
            "CnnPolicy", venv,
            n_steps=n_steps, n_epochs=n_epochs, batch_size=batch_size,
            learning_rate=lr, gamma=gamma, gae_lambda=C.GAE_LAMBDA,
            clip_range=C.CLIP_RANGE, ent_coef=ent_coef, target_kl=C.TARGET_KL,
            tensorboard_log=C.TB_LOG_DIR, verbose=1, device=device,
        )

    # CheckpointCallback's save_freq counts per-env steps, so divide the desired
    # total-timestep interval by the number of envs.
    # save_vecnormalize=True writes the reward-norm stats next to each checkpoint,
    # so any mid-run checkpoint is independently resumable (vecnorm_for finds them).
    ckpt = CheckpointCallback(
        save_freq=max(args.save_freq // args.n_envs, 1),
        save_path=run_dir, name_prefix="lifeforce_ppo",
        save_vecnormalize=True,
    )
    model.learn(total_timesteps=args.timesteps,
                callback=[ckpt, LifeForceStatsCallback()],
                progress_bar=True, tb_log_name=run_name)

    final = os.path.join(run_dir, "lifeforce_ppo_final.zip")
    model.save(final)
    if isinstance(venv, VecNormalize):
        venv.save(os.path.join(run_dir, VECNORM_NAME))  # reward-norm stats (for resume)
    print(f"Saved final model -> {final}")
    venv.close()


if __name__ == "__main__":
    main()
