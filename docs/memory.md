# Object perception and short-term memory

The experimental controller cleared Levels 1–3 continuously in 11,376 decisions
with a score of 8,688. On held-out Level 4, it changed two moves from the
visual policy and still lost a life at step 580.

## How it works

- The frozen CNN scores nine movements from four grayscale frames.
- [Emulator slots](ram_map.md#object-candidates) supply up to six nearby
  objects. We estimate their position relative to the ship, distance and
  screen velocity. Slots can be reused. They have no reliable enemy or bullet labels.
- A 128-unit GRU reads the last 16 visible decisions, including the visual
  scores, objects, ship position, displacement and previous command. Its
  adjustments add to half the current visual scores. It replaces the eight
  motion rules. Each new stage or episode starts with empty history.
- Training used Levels 1–3 and 491 of 499 recovery sequences. Eight lacked
  the first observation after a deviation. We chose epoch 27 using training
  errors alone. Neither the level ID nor the forced command is an input.

## Reproduce

Follow the [shared agent build](multilevel.md#rebuild-the-agent) on this
branch. Older demonstrations lack object snapshots, so regenerate the
route and recovery files in a fresh directory. Use the same `data` and
`out` variables from that guide.

```bash
memory=checkpoints/object-memory
python -m tools.train_memory --base "$out/agent.zip" --data "$data" --out "$memory/agent.zip"
python -m tools.level_eval --model "$memory/agent.zip" --chain \
  --starts L1=RESET L2=RESET L3=RESET L4=RESET
python -m src.play --model "$memory/agent.zip" --deterministic --episodes 1 --stages 3
```

Use the project player or evaluator. Calling `PPO.predict` directly runs only
the visual policy. If you retrain that policy, fit the GRU again afterward.

## Recovery trials

We used the [same 60 trials](multilevel.md#recovery-after-a-wrong-move) for
each controller. Each trial uses the model's history on the clean route
and counts survival for 300 decisions after one forced move.

| Controller | Level 1 | Level 2 | Level 3 | Total |
|---|---:|---:|---:|---:|
| Visual policy with motion rules | 17 | 4 | 11 | 32/60 |
| GRU with objects, 1 decision | 15 | 5 | 6 | 26/60 |
| GRU without nearby objects, 16 decisions | 17 | 5 | 6 | 28/60 |
| GRU with objects, 16 decisions | 17 | 6 | 7 | 30/60 |

The full GRU did best among the three variants. Against the motion rules,
it gained two successes on Level 2 and lost four on Level 3. Keep the
rules as the default. One seed and ten intervention times per level give
limited evidence about transfer.

Run the two comparisons by repeating the training command with `--history 1`
and `--no-objects` separately. Use `one-step.zip` and `ship-only.zip` for their
respective output names. Both retain the four-frame CNN and ship motion.

```bash
for i in 1 2 3; do
  start=()
  if [ "$i" -gt 1 ]; then start=(--initial-state "$data/l${i}_start.state"); fi
  python -m tools.recovery --demo "$data/l$i.npz" "${start[@]}" --fresh \
    --evaluate "$memory/agent.zip" "$memory/one-step.zip" "$memory/ship-only.zip" "$out/agent.zip" \
    --out "$memory/compare$i.csv"
done
```
