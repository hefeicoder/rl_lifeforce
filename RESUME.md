# Project handoff

The [shared agent](docs/multilevel.md) clears Levels 1–3 in one continuous run.
The public release covers Level 1. The local joint checkpoint lives at
`checkpoints/joint-recovery-v1/agent.zip`.

## Next experiment

Improve Level 2 recovery. The agent survived 4 of 20 fresh deviations there,
compared with 17/20 on Level 1 and 11/20 on Level 3. Try longer recovery
windows and several approaches to the boss. Check all three clears after
training, then test deviations at new times. Keep Level 4 out of training
while measuring transfer.

## Earlier work

- [Specialist experiments](docs/specialist_history.md) and [Level 2 playbook](docs/level2_training_playbook.md)
- [Early PPO development](docs/devlog.md) and [corridor search](docs/go-explore-l3-progress.md)

In the early logs and checkpoint names, `l3` can refer to a Level 1 obstacle.
Use the level labels in the [current evaluation guide](docs/multilevel.md).
