# RL Life Force (NES)

**One agent clears Levels 1–3 on a single life.** It scored 8,688 across
11,376 decisions in each of three continuous runs. On held-out Level 4,
both the two-level and three-level agents lost a life at step 580.

![Life Force on NES, Level 1](images/lifeforce.png)

The agent learns from gameplay in [stable-retro](https://github.com/Farama-Foundation/stable-retro).
We started with [PPO](https://github.com/DLR-RM/stable-baselines3), then trained
one visual policy on successful routes and 499 recoveries. Motion feedback
raised survival after a forced move from 25/60 to 32/60 on fresh tests.
See [results and reproduction steps](docs/multilevel.md).

## Object perception and short-term memory

The experimental controller adjusts the visual policy's movement scores
using nearby objects and the last 16 decisions (about one second).

```mermaid
flowchart TD
    F["Four grayscale frames"] --> CNN["Frozen visual policy"]
    CNN --> V["Movement scores"]
    R["Emulator object slots"] --> O["Six nearest objects<br/>Position, distance and motion"]
    P["Ship motion and previous command"] --> H["Last 16 decisions"]
    O --> H
    V --> H
    H --> G["GRU · 128 units"]
    G --> D["Score adjustments"]
    V --> A["Combine scores and choose movement"]
    D --> A
    A -->|Next decision| P
```

The GRU cleared Levels 1–3 and survived 30/60 recovery trials. The shared
agent with motion rules remains the default at 32/60. See the
[comparison and training commands](docs/memory.md).

## Quickstart

Use Python 3.12 and your own NES ROM. The repository contains controller
inputs, while the ROM, emulator states and trained weights stay outside Git.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./scripts/setup_stable_retro.sh  # Apple Silicon. On Linux use python -m pip install stable-retro
python -m stable_retro.import /path/to/your/roms/
```

### Run the released Level 1 agent

The [public release](https://github.com/hefeicoder/rl_lifeforce/releases/tag/level1-clear-v1)
contains the Level 1 checkpoint and [video](https://github.com/hefeicoder/rl_lifeforce/releases/download/level1-clear-v1/l3_level1_clear.mp4).

```bash
base=checkpoints/l3-level1-clear/lifeforce_ppo_bc5_lr1e4.zip
mkdir -p checkpoints/l3-level1-clear
curl -fL https://github.com/hefeicoder/rl_lifeforce/releases/download/level1-clear-v1/lifeforce_ppo_bc5_lr1e4.zip -o "$base"
echo "4b06e817640cfaaa0e2af2f5418f9cd16e75d20e5332cd654889eca61df6aac2  $base" | shasum -a 256 -c -
python -m src.play --model "$base" --deterministic --episodes 1
```

### Run the shared agent

On a fresh checkout, [build the shared checkpoint](docs/multilevel.md#rebuild-the-agent)
from the Level 1 release first. If you already have it locally, run the player directly.

```bash
python -m src.play --model checkpoints/joint-recovery-v1/agent.zip \
  --deterministic --stages 3 --episodes 1
```

Add `--render none` for a headless check or `--no-audio` for silent playback.
Run `python -m unittest discover -s tests` for the ROM-free tests.

## Project notes

- [Current handoff and experiment history](RESUME.md)
- [RAM map](docs/ram_map.md) and [Apple Silicon build notes](docs/macos_arm64_build.md)
- [Shared training, recovery tests and optional PPO](docs/multilevel.md)

Project code is [MIT licensed](LICENSE). Stable-retro uses MIT and the
FCEUmm NES core uses GPLv2. The build script compiles the core locally.
