# Sim bench: Praxis-1 on Thor driving a simulated SO-101

<p align="center"><img src="../docs/img/sim-cardboard-box-into-bin.gif" width="480" alt="Praxis-1 on Thor moving the cardboard box over the bin in Isaac Sim"></p>
<p align="center"><i>"Place the cardboard box in the plastic bin": Isaac Sim viewport at 12x speed. Bench success (box over the bin for 3 s; still in the gripper when the episode ended).</i></p>

Hardware in the loop: the Praxis-1 server runs on the Jetson AGX Thor exactly
as for the real arm, and the robot, cameras and scene come from the
SO-101 Bench pick-and-place task in Isaac Lab 3 (Isaac Sim 6.0) on a laptop.
The sim talks to the Thor over the same websocket session as the real-arm
client, and shows the same dashboard on `:8780`.

| | |
|---|---|
| Policy | `praxis-1-so101-nvfp4` on the Thor, default preset (4 steps, video guidance 4.0, periodic chunked) |
| Sim | SO-101 Bench `So101Bench-Bin-v0`, control 30 Hz, physics 240 Hz |
| Views | `image.exterior` from the overhead camera, `image.wrist` from the wrist camera, 640x480 fitted to 416 px |
| State | LeRobot `use_degrees` readings, mapped from sim joints with the bench's real-arm calibration |
| Latency | `realtime`: every call's wall round trip is charged to the sim clock, so the arm holds while the Thor computes, as on the real arm |
| Success | the bench's check: the target's centre inside the bin's XY footprint for 3 s (release is not checked) |

## Clips (Isaac Sim viewport left, exterior view sent to Praxis right, 12x speed)

| Yellow toy car (28.3 s) | Cooking spoon (59.6 s) | Yellow screwdriver (58.8 s) |
|---|---|---|
| <img src="../docs/img/sim-yellow-toy-car-into-bin.gif" width="300"> | <img src="../docs/img/sim-cooking-spoon-into-bin.gif" width="300"> | <img src="../docs/img/sim-yellow-screwdriver-into-bin.gif" width="300"> |

Each object is lifted and carried over the bin (bench success). Times are sim
time to success, excluding the 3 s hold check. These recordings are single
runs on top of the table below; a sponge recording run timed out this time.

## Files

| File | What it is |
|---|---|
| `so101_bench/utils/praxis.py` | Praxis remote policy for the bench: joint and gripper mapping, camera views, sim-clock executor, timing log, dashboard |
| `run_praxis_hil.sh` | launcher (Isaac Sim window + dashboard, episode timeout, number of episodes) |
| `tasks/praxis_mix.jsonl` | 10 bench objects, one per episode: "Place the X in the plastic bin" |
| `results/` | summaries and per-episode records of the 60 s and 180 s runs |

The episode runner (`scripts/praxis_eval.py` in the bench checkout) is the
bench's own evaluation loop with this policy plugged in, and is not
included here. The adapter needs Runway's `demo/so101/so101_client.py`
(unmodified, imported as `praxis_so101_client`), Positronic 0.4.6 and
`websockets>=15` on `PYTHONPATH`.

## Results

10 objects, one episode each, default preset, real Thor latency:

| Object | 60 s timeout | 180 s timeout: time to success |
|---|---|---|
| yellow toy car | timeout | 35.3 s |
| yellow screwdriver | **25.8 s** | 44.0 s |
| cooking spoon | timeout | 44.3 s |
| sponge | timeout | 49.2 s |
| cardboard box | timeout | 50.4 s (28.4 s and 102.7 s on later single runs) |
| pink eraser | timeout | 101.8 s |
| altoids container | timeout | 113.3 s |
| flower pot | never lifted | never lifted |
| black tape | never lifted | never lifted |
| red pen | never lifted | never lifted |
| **Success** | **1 / 10** | **7 / 10** |

Time to success excludes the bench's 3 s hold check.

- Chunk round trip over 207 calls: median 4.3 s, p90 4.5 s, max 6.4 s.
  A chunk plays 1.6 s, so the arm moves about 35 % of the time.
- Successes took 35–113 s of sim time (median 49 s). **Use a timeout of
  about 150 s** with the default preset; 60 s cuts off most of them.
- The three failures were never lifted even with ~50 s of motion: a grasp
  problem (round pot, flat tape ring, thin pen), not a time limit.
- The sim runs at about 0.2x real time with the window open, so a 150 s
  episode takes up to ~12 minutes of wall time.
