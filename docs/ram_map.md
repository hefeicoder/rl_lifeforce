# Life Force (NES) — RAM map for RL

What the agent can read from the game's 2 KB RAM. The bundled stable-retro
integration only maps `score` + `lives`. We checked player and power-up values with
[`tools/ram_hunt.py`](../tools/ram_hunt.py) (constant-byte and monotonic-byte
scans) and the public
[Data Crystal RAM map](https://datacrystal.tcrf.net/wiki/Life_Force_(NES)/RAM_map).

## Confirmed (used / usable now)

| Address | Bytes | Meaning | How confirmed |
|--------:|-------|---------|---------------|
| `0x0034` (52)   | 1  | **P1 lives** | bundled integration; scan reads 2 at Stage-1 start; Data Crystal |
| `0x07E4` (2020) | 4* | **P1 score** (BCD digits 0x7E4..0x7E6) | bundled integration (`<d4`); Data Crystal |
| `0x0350` (848)  | 1  | **P1 X position** (15..232) | scan: climbed 96→232 when holding RIGHT (hits documented max); Data Crystal |
| `0x032F` (815)  | 1  | **P1 Y position** (24..197) | scan; Data Crystal |
| `0x002F` (47)   | 1  | **auto-scroll clock** — increments ~0.25/frame regardless of input, wraps at 256 | scan (monotonic, input-independent) |

\* score is 3 meaningful BCD bytes; the bundled integration reads it as a 4-byte
little-endian value at `0x07E4`. **Note:** the HUD shows score ×10 (the internal
counter is 1/10 of the displayed number — e.g. internal 262 = HUD `2620`).

## Object candidates

The [memory controller](memory.md) reads three parallel tables. At index
`i`, the candidate sprite code is at `0x30E + i`, Y at `0x32F + i` and X at
`0x350 + i`. Index 0 is the ship. We use indices 2–18 with a nonzero code,
positive X and Y, and Y below 208. Inactive slots can retain old coordinates.

These are estimates. Across the three recorded routes, 95%, 88% and 91% of
candidate positions fell within 10 pixels on both axes of a sprite center
estimated from the sprite buffer at `0x200`. That check measures proximity
only. The codes do not reliably identify enemy types or collision boundaries.

## Power-up / weapon state (Data Crystal, verified via ram_hunt)

The Gradius-style meter: collect capsules (cursor `0x78` advances), then press the
power-up button to spend the cursor's current slot. Used by the power-up reward
shaping in `src/config.py`.

| Address | Meaning | Notes |
|--------:|---------|-------|
| `0x0078` (120) | **power-bar cursor** | 1=speed, 2=missile, 3=ripple, 4=laser, 5=option, 6=force field. Advances on capsule pickup; resets to 0 on activation (verified). |
| `0x0080` (128) | **speed** level (≤10) | verified 0→1 on activating at slot 1 |
| `0x0082` (130) | **Force Field / shield** | starts at 5 hits when activated |
| `0x0086` (134) | **Missiles** | "two speeds" (≈ two levels) |
| `0x008A` (138) | **Options** (≤2) | floating drones |
| `0x0076` (118) | **current weapon** | 0=Normal, 1=Ripple, 2=Laser |
| `0x0070` (112) | **player control state** | 3=active, 4/5=dying, 1/2=flying-in — a precise death signal (verified via the death/respawn cycle) |
| `0x0084` (132) | **invulnerability frames** | 128 on spawn, counts down (verified) |

## Stage transitions

The vertical flag at `0x0040` changed on all three verified clears.
The candidate stage number at `0x0023` remained zero. The flag identifies
scroll direction, so use the sequence of transitions to identify the stage.

| Transition | Vertical flag | Decisions to clear | Fly-in decisions |
|---|---|---:|---:|
| 1 → 2 | 0 → 1 | 3,642 | 21 |
| 2 → 3 | 1 → 0 | 4,721 | 26 |
| 3 → 4 | 0 → 1 | 3,013 | 21 |

Lives can briefly increase and then return to their previous value during
a fly-in. [Stage handling](../src/stages.py) compares against the last
active life count and waits for two stable, player-controlled steps.
[Replay the routes](multilevel.md#rebuild-the-agent) to capture settled starts.

## Reproduce

```bash
python tools/ram_hunt.py baseline --steps 600   # capture + analyze Stage 1
```
