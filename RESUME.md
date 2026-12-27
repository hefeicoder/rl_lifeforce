# Project handoff

The [shared agent](docs/multilevel.md) clears Levels 1–3 in one continuous run.
The public release covers Level 1. The local joint checkpoint lives at
`checkpoints/joint-recovery-v1/agent.zip`.

## Next experiment

The [object-aware GRU](docs/memory.md) matched all three clears. It improved
Level 2 recovery from 4/20 to 6/20 but fell from 11/20 to 7/20 on Level 3.
Keep the motion rules as the default. Investigate those four Level 3 losses
and test changes at new intervention times. Keep Level 4 out of training.

## Earlier work

- [Specialist experiments](docs/specialist_history.md) and [Level 2 playbook](docs/level2_training_playbook.md)
- [Early PPO development](docs/devlog.md) and [corridor search](docs/go-explore-l3-progress.md)

In the early logs and checkpoint names, `l3` can refer to a Level 1 obstacle.
Use the level labels in the [current evaluation guide](docs/multilevel.md).
