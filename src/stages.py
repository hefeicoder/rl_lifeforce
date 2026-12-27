"""Shared helpers for continuing across stage transitions in the live emulator."""
from . import config as C


def active_lives(env, previous):
    """The fly-in life bonus can precede the vertical flag change by one decision."""
    ram = env.unwrapped.get_ram()
    if previous is None or ram[C.ADDR_CTRL] == 3:
        return int(ram[C.ADDR_LIVES])
    return previous


def settle(env, lives_before):
    """Continue through the transition while player control initializes."""
    previous = int(env.unwrapped.get_ram()[C.ADDR_LIVES])
    active = 0
    for i in range(1, 121):
        env.step([0, 0])
        r = env.unwrapped.get_ram()
        lives = int(r[C.ADDR_LIVES])
        # The life counter can temporarily go up and back down during fly-in.
        if lives < lives_before:
            raise RuntimeError("Life lost during transition")
        stable = (r[C.ADDR_CTRL] == 3 and C.X_POS_MIN <= r[C.ADDR_X_POS] <= C.X_POS_MAX
                  and 0 < r[C.ADDR_Y_POS] < 240 and lives == previous)
        active = active + 1 if stable else 0
        if active >= 2:
            return i
        previous = lives
    raise RuntimeError("No settled stage start after 120 steps")


def live_reset(env):
    """Restart the wrappers and match RetroEnv's neutral frame without restoring a state."""
    original = env.unwrapped.initial_state
    try:
        env.unwrapped.initial_state = None
        return env.reset()
    finally:
        env.unwrapped.initial_state = original
