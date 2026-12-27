# Shared agent for Levels 1–3

The same checkpoint cleared Levels 1–3 in three continuous runs, scoring 8,688.
The table compares separate starts from the same settled emulator states.
The three-level agent also reproduced these results without reloading between stages.

| Stage | Trained on 1–2 | Trained on 1–3 |
|---|---:|---:|
| 1 | Clear in 3,642 | Clear in 3,642 |
| 2 | Clear in 4,721 | Clear in 4,721 |
| 3 | Life lost at 508 | Clear in 3,013 |
| 4 | Life lost at 580 | Life lost at 580 |

Both runs used 65 epochs with equal weight per level. Adding Level 3 increased
the number of updates. Neither agent saw Level 4 during training. One fixed
start per level limits what we can conclude about transfer.

## Recovery after a wrong move

At ten fresh points per level, we forced one horizontal and one vertical
move in separate trials. Each override lasted four emulator frames.
The table counts trials that survived another 300 decisions.

| Controller | Level 1 | Level 2 | Level 3 | Total |
|---|---:|---:|---:|---:|
| Recorded moves | 14 | 9 | 7 | 30/60 |
| Visual policy trained on routes | 15 | 4 | 6 | 25/60 |
| Add correction examples | 15 | 5 | 5 | 25/60 |
| Add motion feedback | 17 | 4 | 11 | 32/60 |

Only the intervention times were new. The clean routes were training data.
Level 2 remains the main weakness.

## How it works

- **Routes.** The Level 2 search found a clear by attacking from below.
  A temporary invulnerability probe helped diagnose the fight. Training and
  evaluation used ordinary inputs from reset. The player runs without the
  [recorded moves](../tools/clear_moves.json).
- **Training.** Freeze the Level 1 convolutional filters. Fit movement from
  four grayscale frames across all three routes and 499 verified recoveries.
  Exclude forced errors and blank frames. The selected actor came from epoch
  52. Its inherited PPO critic is uncalibrated for joint training.
- **Control.** Eight learned rules map the previous command and measured ship
  displacement to corrections. None fired on the clean run. Use the project
  player to apply feedback and preserve [transition timing](ram_map.md#stage-transitions).
  The policy receives no level ID.

## Rebuild the agent

Complete the [quickstart](../README.md#quickstart) and download the released
Level 1 checkpoint. Use fresh output paths. Run from the project root with
the virtual environment active.

```bash
base=checkpoints/l3-level1-clear/lifeforce_ppo_bc5_lr1e4.zip
data=demos/joint-rebuild
out=checkpoints/joint-recovery-v1
python -m tools.record_routes --out "$data"
python -m tools.recovery --demo "$data/l1.npz" --out "$data/r1.npz"
for i in 2 3; do
  python -m tools.recovery --demo "$data/l$i.npz" \
    --initial-state "$data/l${i}_start.state" --out "$data/r$i.npz"
done

python -m tools.joint_train --base "$base" --epochs 65 \
  --routes "$data/l1.npz" "$data/l2.npz" "$data/l3.npz" \
  --recoveries "$data/r1.npz" "$data/r2.npz" "$data/r3.npz" --out "$out/recovery.zip"
python -m tools.fit_feedback --model "$out/recovery.zip" \
  --recoveries "$data/r1.npz" "$data/r2.npz" "$data/r3.npz" --out "$out/agent.zip"
```

For the two-level comparison, omit the third route and recovery file throughout.
For route-only training, omit `--recoveries`, use the default epoch limit and
skip feedback fitting. Save each model separately.

## Verify

```bash
# Independent starts, including the held-out fourth level
python -m tools.level_eval --model "$out/agent.zip" --starts \
  L1=RESET L2="$data/l2_start.state" L3="$data/l3_start.state" L4="$data/heldout/l4_start.state"

# Continuous run from Level 1
python -m src.play --model "$out/agent.zip" --deterministic --stages 3 --episodes 1 --render none

# Fresh recovery trials. Add other checkpoints after --evaluate to compare them.
python -m tools.recovery --demo "$data/l1.npz" --fresh --evaluate "$out/agent.zip" --out "$out/fresh1.csv"
for i in 2 3; do
  python -m tools.recovery --demo "$data/l$i.npz" --initial-state "$data/l${i}_start.state" \
    --fresh --evaluate "$out/agent.zip" --out "$out/fresh$i.csv"
done
```

## Optional PPO training

`python -m src.train --level-starts L1=RESET L2="$data/l2_start.state" L3="$data/l3_start.state"`
shuffles starts once per worker per cycle, bypasses the curriculum directory
and defaults to zero horizontal position rewards. TensorBoard reports steps
and clears per level. This is a separate experiment from the imitation run above.
