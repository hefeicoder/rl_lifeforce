"""Central config for the Life Force RL project.

One place for the game/integration constants, the RAM addresses we found (see
docs/ram_map.md), the action set, the reward shaping weights, and PPO
hyperparameters. Tune training behavior here, not scattered across modules.
"""

# --- Game / integration ------------------------------------------------------
GAME = "LifeForce-Nes-v0"
STATE = "1Player.Level1"

# RAM addresses (decimal). Confirmed via tools/ram_hunt.py + Data Crystal.
ADDR_LIVES = 0x34          # P1 lives (also exposed in info by bundled data.json)
ADDR_SCORE = 0x7E4         # P1 score, 3 packed-BCD bytes (internal value = HUD / 10)
ADDR_X_POS = 0x350         # P1 X position (15..232)
ADDR_Y_POS = 0x32F         # P1 Y position (24..197)
ADDR_SPRITE = 0x30E        # sprite codes parallel to the Y and X tables
OBJECT_SLOTS = 19          # P1, unused P2, then 17 object candidates
ADDR_STAGE_NUM = 0x23      # "Demo Stage Num?" — remains 0 across the Level 1 clear
ADDR_STAGE_VERTICAL = 0x40  # confirmed clear signal: flips 0->1 on vertical Stage 2

# Power-up / weapon state (Data Crystal, verified via tools/ram_hunt). The agent
# can read these to learn the Gradius-style meter: collect capsules (0x78 cursor
# advances), then spend to gain upgrades. Caps are inherent (e.g. options <= 2).
ADDR_POWERBAR = 0x78       # power-bar cursor (1=speed,2=missile,3=ripple,4=laser,5=option,6=force field)
SPEED_SLOT = 1             # cursor value where activating gives Speed (verified)
MISSILE_SLOT = 2           # cursor value for Missile (verified via farm beam ACT at bar=2)
OPTION_SLOT = 5            # cursor value for Option (verified via auto-buy at bar=5)
# AUTO_BUY: the Discretizer presses A automatically at MISSILE_SLOT (if no
# missile) and OPTION_SLOT (if <2 options). The meter strategy is fixed, so —
# like hardwiring fire on B — we don't ask the agent to learn purchase timing;
# it only has to learn to EAT capsules (which reward shaping + the farm demo
# teach). Measured before this flag: policies banked 6 capsules and never spent.
AUTO_BUY = True
ADDR_SPEED = 0x80          # speed level (up to 10)
ADDR_SHIELD = 0x82         # Force Field / shield strength (starts at 5 hits when activated)
ADDR_MISSILE = 0x86        # Missile equipped
ADDR_OPTIONS = 0x8A        # Options / Multiples (up to 2)
ADDR_WEAPON = 0x76         # 0=Normal, 1=Ripple, 2=Laser
ADDR_CTRL = 0x70           # player control state (3=active, 4/5=dying, 1/2=flying in)

# --- Action set --------------------------------------------------------------
# Action space: MultiDiscrete([len(MOVES), 2]) — two INDEPENDENT decisions:
#   head 1: movement (fire B is hardwired on, since shooting is weakly dominant)
#   head 2: press the power-up button (A) or not
# This lets the agent activate a power-up WHILE moving (faithful to the game and
# removes the survival-vs-activate conflict). Factoring the two decisions is more
# sample-efficient than a flat Discrete(18): the "when to activate" policy is
# learned once and generalizes across all movements.
# NES buttons available: B, SELECT, START, UP, DOWN, LEFT, RIGHT, A.
MOVES = [
    ["B"],                    # 0 hold position (fire)
    ["UP", "B"],             # 1
    ["DOWN", "B"],           # 2
    ["LEFT", "B"],           # 3
    ["RIGHT", "B"],          # 4
    ["UP", "LEFT", "B"],     # 5
    ["UP", "RIGHT", "B"],    # 6
    ["DOWN", "LEFT", "B"],   # 7
    ["DOWN", "RIGHT", "B"],  # 8
]
ACTIVATE_BUTTON = "A"        # pressed when the activate head outputs 1

# --- Reward shaping ----------------------------------------------------------
# Base reward (score-delta x10) comes from the bundled scenario.json. These add
# survival + level-clear shaping on top. Priorities: 1) stay alive  2) score
#  3) pass the level.
#
# Design note: survival is made #1 NOT by a big alive bonus (that just pays the
# agent to idle -> "camping") but by END_ON_LIFE_LOSS — dying forfeits all
# remaining reward, so staying alive is essential, and the only way to cash in on
# being alive is to SCORE. Score is therefore the main positive signal, which
# keeps play active and fun to watch. The alive bonus is just a small dense nudge.
# DE-BAITED reward (survival-dominant). The fork's dead-end channel dangles an enemy
# (immediate score) and the dead-end is off-screen -> with score-dominant reward the
# agent takes the bait. Fix: make SURVIVAL the dominant signal and score minor, so a
# kill right before dying can't outweigh surviving longer (= getting further; in this
# auto-scroller "progress" == survival time). Death's real cost is forfeiting all
# future survival reward (terminated-on-death), with REWARD_DEATH as an extra nudge.
REWARD_SCORE_SCALE = 0.05   # score heavily down-weighted so the kill-bait is negligible
REWARD_ALIVE = 0.2          # survival is now the dominant, dense signal (the "progress" proxy)
REWARD_DEATH = 10.0         # bigger explicit death penalty (forfeiture is the main cost)
REWARD_CLEAR = 100.0        # bonus for clearing the stage (the goal)
END_ON_LIFE_LOSS = True     # the real "survival is #1" lever: death ends the episode
# Level 1 extends beyond 3,200 agent steps, and the Level-2 boss is still active
# beyond 4,300. Old ceilings silently truncated golden policies and made search
# unable to establish a true gain. Stage-clear and life-loss termination still
# end normal episodes before this safety ceiling.
MAX_EPISODE_STEPS = 7000    # agent-step time limit (post frame-skip)

# Power-up shaping (one-time bonuses on STATE INCREASES, so upgrade caps are
# self-enforcing — a maxed upgrade can't increase, so it earns nothing and the
# agent learns not to waste capsules on it). Teaches: eat capsules, accumulate,
# spend well. Priority for scoring: Missile > Option > Force Field.
# Loadout priority: Missile > Option > Force Field. SPEED is HARD-CAPPED at
# MAX_SPEED: the Discretizer (env.py) refuses to activate the power-up on the
# speed slot once speed >= MAX_SPEED, so the agent physically can't over-speed.
# Why a hard cap and not a penalty: speed is net-positive early (dodge -> survive
# -> score), and the place it hurts (gauntlet overshoot) is ~600 steps away,
# γ-discounted to nothing — so the agent kept over-speeding even at a -5/level
# penalty. The REWARD_SPEED/REWARD_OVERSPEED weights below are now a backstop;
# the mask is the real enforcer.
REWARD_CAPSULE = 0.5        # ate a capsule (cursor advanced) — currency for upgrades
REWARD_MISSILE = 4.0        # acquired Missile (top priority)
REWARD_OPTION = 3.0         # acquired an Option (max 2)
REWARD_FORCEFIELD = 2.0     # gained Force Field / refilled shield
MAX_SPEED = 4              # raised 2->4: the closing wall needs a FAST back->front rush
                           # ("fly front soon"), and speed 2 was too slow to survive it, so the
                           # agent stayed back there. Speed-cap was an old over-speed-in-gauntlet
                           # crutch that de-bait likely dissolved. Now de-bait/survival arbitrates
                           # speed too (over-speeding where it kills -> death -> learns to time it).
REWARD_SPEED = 0.5         # bonus per speed level gained up to MAX_SPEED
REWARD_OVERSPEED = -5.0    # penalty per speed level gained ABOVE MAX_SPEED (much heavier)

# Forward-position reward (general; survival-arbitrated). Reward the ship for being
# in the FRONT quarter of the screen. Rationale: "stay back" is mostly a HUMAN
# reaction-time crutch; a machine can thread a deterministic level from the front by
# adjusting Y, and being front keeps it ahead of closing walls. We keep this MILD and
# let the survival-dominant reward ARBITRATE: the agent plays front where it's safe
# (most of the level + the closing wall) and survival overrides where front kills
# (gauntlet #1: front forfeits all future survival reward, so it stays back there on
# its own). That yields LEARNED dynamic positioning — better than a hard-coded "back"
# or "front". CAUTION: too large re-breaks gauntlet #1; watch best_steps. 0.0 disables.
# Anti-jitter (measured: flagship churns its movement action 64% of steps and
# HOLDs only 7% — near-uniform vibration, deadly in carve-a-path terrain like
# the step-1736 web). Two knobs, defaults OFF; enable per-run via train.py flags:
REWARD_MOVE_COST = 0.0     # per-step penalty for any movement != HOLD (prefer stillness)
REWARD_CHURN = 0.0         # per-step penalty when the movement CHANGES vs the previous
                           # step (targets vibration; sustained moves and HOLD are free)
REWARD_XPOS = 0.05         # per-step bonus when in/forward of the X_FRONT_FRAC line
# Lowered 0.75 -> 0.25 (x >= ~69): the ratchet got the ship to TRY forward (max_x
# 29->82) but it darts out and RETREATS (mean_x flat ~30, terminal_x ~16). This
# standing "hold a forward screen position" bonus rewards STAYING forward, not just
# touching it — survival still arbitrates where forward kills. Generic, not L3-specific.
X_FRONT_FRAC = 0.25        # reward when (x - min) / (max - min) >= this

# Furthest-progress "ratchet" reward (general; survival-arbitrated). EPISODE-LOCAL:
# reward only NEW ground beyond the furthest x_frac reached SO FAR THIS EPISODE,
# i.e. REWARD_XMAX * max(0, x_frac - best_x_frac_this_episode), updating best.
# Rationale: at the L3 cave/flame wall the policy pokes right, RETREATS, and dies
# left, so plain per-step occupancy bait-camps the front and plain x-DELTA telescopes
# to ~0 (it claws back the gains on retreat). The ratchet telescopes to (max_reached -
# start): it pays for the EXCURSION, never claws back on retreat, and doesn't reward
# sitting at the front (only BEATING your own best does). Episode-local so every worker
# re-earns the forward path from the start state (a global "ever reached" signal would
# vanish after one worker found it). Survival still arbitrates: if the new ground is
# lethal, the death penalty + lost alive reward overrides. 0.0 disables.
# Sizing: measured valley ~15 lost steps ~= 3.0 alive; greedy max x_frac 0.065 ->
# stochastic 0.22 is ~0.16 normalized, so coeff 30 -> ~4.8 for the excursion (> 3.0).
# Watch true max_x AND ep_steps: max_x up + steps recovering = basin escape; max_x up
# but steps collapsing = coeff too high (lower it or add a cap).
REWARD_XMAX = 30.0         # per-unit-of-new-ground bonus (episode-local ratchet)
X_RATCHET_JUMP_CAP = 0.25  # dx_frac above this = implausible snap: advance best, pay nothing

# --- Positional cap (action mask, like the speed cap) ------------------------
# Hugging the leading (front/right) edge leaves no time to react to terrain and
# enemies that scroll in from the front — which is exactly how the agent dies at
# the gauntlet. So we MASK the RIGHT button once the ship is at/forward of
# X_SAFE_FRONT: it physically cannot advance past the back zone (it can still
# hold position, retreat, and move vertically). A mask, not a positional penalty,
# for the same reason the speed cap is a mask — a penalty fights an arms race.
# x_pos ranges ~15 (far back/left) .. 232 (front/right edge).
X_POS_MIN = 15
X_POS_MAX = 232
# X_SAFE_FRONT: mask RIGHT at/forward of this x (keep the ship back). None = cap OFF
# (full positional freedom). Set to 100 (back ~40%) it SOLVED gauntlet #1 (front-hugging
# = no reaction time there). But it may FUNNEL the ship into the fork's dead-end channel
# by forbidding front positioning — so we're testing cap-off + higher exploration to see
# if the agent can find a passing line the cap was hiding. Fallback if gauntlet #1
# regresses: score-gate the cap (on for score < ~250, off at the fork).
X_SAFE_FRONT = None        # cap OFF — let the model learn positioning itself (no hand-tuned crutch).

# --- Preprocessing -----------------------------------------------------------
FRAME_SKIP = 4
FRAME_SIZE = 128            # 84 aliased the trap-fork with similar coral scenes; 128 (~2.3x
                            # detail) to let the CNN distinguish the fork landmark. Fresh train.
FRAME_STACK = 4

# --- PPO / training ----------------------------------------------------------
# N_ENVS is the #1 throughput lever on MPS (see docs/devlog.md): the bottleneck is
# per-step policy inference (CPU<->GPU transfer), and more envs amortize it over a
# bigger batch per call. Benchmarked on M1 Max: 8->629, 16->943, 32->1378 fps.
# Cost: rollout-buffer memory grows with N_ENVS, and very large counts can slightly
# dent sample efficiency. 16 is a safe 1.5x; bump via --n-envs 24/32 for raw speed.
N_ENVS = 16
N_STEPS = 512
N_EPOCHS = 4
BATCH_SIZE = 1024
LEARNING_RATE = 2.5e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.1
ENT_COEF = 0.01
TARGET_KL = 0.02             # early-stop an update if policy moves too far (anti-collapse)
NORM_REWARD = True           # VecNormalize returns to ~unit variance (stabilizes the critic
                             # against large/high-variance rewards -> damps reward oscillation)
CLIP_REWARD = 10.0           # clip the normalized reward to this range
LR_ANNEAL = True             # linearly decay learning rate over training (stability)
LR_FLOOR = 0.1               # anneal down to this fraction of initial LR (0.0 = all the way to 0).
                             # A small floor keeps the policy learning at the end of a run, which
                             # suits exploratory/unknown-horizon training; use 0.0 for a final run.
TOTAL_TIMESTEPS = 2_000_000  # a CEILING, not a commitment: runs plateau early, so watch
                             # best_score and Ctrl-C when flat (latest checkpoint is resumable).
                             # ~35 min at ~950 fps; use --timesteps 5M for a deliberate long run.
CHECKPOINT_EVERY = 100_000   # save a checkpoint every N total timesteps (--save-freq)

# --- Curriculum (save-state practice for hard sections) ----------------------
# Drop-in design: any *.state file in CURRICULUM_DIR becomes a possible start
# state. Capture one at a wall with tools/capture_state.py, then just resume —
# no code/config edits per wall. The level's real start is always kept too, so
# the agent still learns the whole stage and we can measure true clears.
CURRICULUM_DIR = "states"   # directory of *.state files (gitignored; regenerate via capture)
CURRICULUM_MIX = 0.5        # P(episode starts from a random curriculum state vs the level start)

# --- Paths -------------------------------------------------------------------
CHECKPOINT_DIR = "checkpoints"
TB_LOG_DIR = "tb_logs"
VIDEO_DIR = "videos"
RAM_DUMP_DIR = "ram_dumps"
