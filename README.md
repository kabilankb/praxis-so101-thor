# Praxis-1 on Jetson Thor with an SO-101 arm

<p align="center"><img src="docs/img/jetson-thor.png" width="420" alt="Jetson AGX Thor"></p>

Run Runway's **Praxis-1** world action model zero-shot on a LeRobot **SO-101**
follower arm, with the policy served on a **Jetson AGX Thor** in NVFP4.

**Project page with videos:** https://kabilankb.github.io/praxis-so101-thor/

Praxis-1 takes the camera views, the robot state and a text instruction, and
predicts the next chunk of robot actions together with the video it expects to
see. This repository holds the scripts, a patched client wrapper and the notes
needed to run the `praxis-1-so101` checkpoint on real hardware. The model
code is Runway's [praxis-1-oss](https://github.com/runwayml/praxis-1-oss),
used as it is. The Thor setup follows the
[Jetson AI Lab Praxis-1 guide](https://www.jetson-ai-lab.com/models/praxis-1/),
which serves the DROID checkpoint, adapted here to the SO-101 rig.

| | |
|---|---|
| Model | Praxis-1, 27B mixture of experts (~3B active per token) + Wan2.2 VAE + Qwen3.5-2B text encoder |
| Checkpoint | [`runwayml/praxis-1-so101-nvfp4`](https://huggingface.co/runwayml/praxis-1-so101-nvfp4) (gated, 54.4 GB) |
| Robot | SO-101 follower (LeRobot, `use_degrees=True`), 5 joints + gripper |
| Cameras | exterior (scene) + wrist, 640x480 USB |
| Server | Jetson AGX Thor 128 GB, routed experts in NVFP4 (SM110) |
| Mode | **Zero-shot**: no fine-tuning on this arm, table or cameras |

## Demos

Zero-shot runs on our table, recorded from the client dashboard (exterior view,
wrist view, joints, model badge). Settings: 2 Euler steps, video guidance 1.0
(`FAST=1`), periodic chunked schedule.

| Instruction | Result |
|---|---|
| "Pick up the black cube and put it in the orange box." | success ([video](docs/videos/black-cube-into-box.mp4)) |
| "Pick up the yellow cube and put it in the orange box." | success ([video](docs/videos/yellow-cube-into-box.mp4)) |
| "Pick up the black cube from orange box" | success on a later run; the video shows an earlier attempt that reaches into the box without lifting the cube ([video](docs/videos/black-cube-out-of-box.mp4)) |
| "Pick up the yellow cube from orange box" | success on a later run; the video shows an earlier attempt that closes on the cube inside the box ([video](docs/videos/yellow-cube-out-of-box.mp4)) |

All four tasks succeeded at least once (the take-out successes came after the camera fix and are not recorded yet). These are individual runs, not a success rate.

## Measured on Thor

| | |
|---|---|
| Server boot | NVFP4 packing of 17 MoE layers, then a 80.7 s warmup; peak GPU memory 29 GB |
| Default preset (4 steps, video guidance 4.0) | model 4.2 s per chunk, round trip ~5 s: the arm pauses ~3 s between chunks |
| Video guidance 1.0 | model 2.6 s per chunk |
| **`FAST=1`** (2 steps, video guidance 1.0) | **model ~0.46 s, round trip ~0.97 s**, shorter than the 1.6 s a 24-row chunk plays: continuous motion |

A chunk is 24 rows at 15 Hz (the client interpolates to 30 Hz). The
periodic schedule precomputes the next chunk, so every other call of the
default preset answers in ~0.5 s.

Tested with: JetPack 7.0 (L4T R38.1), CUDA 13.0, praxis-1-oss `2042edf`,
torch 2.13.0+cu130, flash-attn-4 4.0.0b37, quack-kernels 0.6.5,
flashinfer 0.6.18.post1, LeRobot 0.7.0, Positronic 0.4.6.

## Sim bench: hardware in the loop

The same Thor server also drives a simulated SO-101 in the SO-101 Bench
pick-and-place task (Isaac Lab 3) on a laptop, with real Thor latency charged
to the sim clock. Across 10 bench objects, the default preset succeeded on
1/10 with a 60 s timeout and 7/10 with 180 s; successes took 35-113 s
(median 49 s), so use about 150 s. Details, code and results: [`sim/`](sim/).

<p align="center"><img src="docs/img/sim-cardboard-box-into-bin.gif" width="480" alt="Praxis-1 on Thor moving the cardboard box over the bin in Isaac Sim"><br><i>Isaac Sim, 12x speed: the box carried over the bin (the bench's XY success test).</i></p>

## Setup

Everything runs on the Thor, with the arm and the cameras plugged into it. The
scripts use `PRAXIS_DIR` (default `~/praxis-1-oss`) for the Runway checkout,
the weights and the virtual environments.

```bash
git clone https://github.com/kabilankb/praxis-so101-thor.git
cd praxis-so101-thor

./scripts/setup_env.sh          # clone praxis-1-oss, server venv (torch cu130, sm_110 kernels)
hf auth login                   # an account with access to runwayml/praxis-1-so101-nvfp4
./scripts/download_weights.sh   # VAE, Qwen3.5-2B, the checkpoint; checks SHA256SUMS
./scripts/setup_client.sh       # client venv: lerobot[feetech], positronic
```

Request access to the gated `runwayml/praxis-1-*` repositories with the same
Hugging Face account you download with: access is per account.

### Serve the policy

```bash
./scripts/serve_so101.sh            # tmux "praxisserve", ws://<thor-ip>:8000/api/v1/session
./scripts/serve_so101.sh --stop
```

The first start packs the routed experts to NVFP4 into
`checkpoints/nvfp4-cache`; later starts load the cache. The server is ready
when its log (`$PRAXIS_DIR/logs/serve_*.log`) says `Uvicorn running`.

### Run the arm

Calibrate the follower with LeRobot first (`lerobot-calibrate`). Then:

```bash
export ROBOT_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_XXXXXXXX-if00
export ROBOT_ID=my_so101_follower                 # the LeRobot calibration id
export TOP_CAM=/dev/v4l/by-path/...-video-index0  # exterior camera
export WRIST_CAM=/dev/v4l/by-path/...-video-index0

# 1. gripper readings, closed and open by hand (torque off)
./scripts/run_so101.sh --measure-grip

# 2. dry run: prints the targets, never moves the arm
./scripts/run_so101.sh --dry-run --max-chunks 3 \
    --prompt "Pick up the black cube and put it in the orange box."

# 3. live, with the dashboard at http://127.0.0.1:8780/
FAST=1 GRIP_CLOSED=<closed> GRIP_OPEN=<open> ./scripts/run_so101.sh \
    --prompt "Pick up the black cube and put it in the orange box." \
    --max-relative-target 10 --ui-port 8780
```

From another machine: `ssh -L 8780:127.0.0.1:8780 <user>@<thor-ip>`, then open
http://127.0.0.1:8780/. The page shows both views as the model gets them, the
joints, the round trip and the model time, a prompt box and
Start / Stop / Return to rest. The client folds the arm to the training rest
pose before the first chunk; Ctrl-C returns it to rest and ends the client.

Camera sources can be `/dev/...` devices, OpenCV indices, or `http://` MJPEG
streams (for cameras that another service already holds open). Leave
`WRIST_CAM` empty for a 1-view session.

## What the client wrapper changes

`client/so101_stream_client.py` loads the unmodified
`demo/so101/so101_client.py` from praxis-1-oss and patches it in memory:

1. **MJPEG URL cameras.** LeRobot sets width/height on every camera, which an
   HTTP stream refuses; for URLs the wrapper checks the size instead, and uses
   3 s stream timeouts instead of FFmpeg's 30 s.
2. **Camera reconnects.** A USB camera that drops off the bus made LeRobot end
   its reader thread; the camera, then the whole robot, reported "not
   connected", and the client exited and released the arm's torque. The
   wrapper keeps reopening the camera until frames return and keeps it
   "connected" meanwhile. A short drop is bridged; a drop longer than the
   client's 6 s frame wait ends that session, the client and the page stay up.
3. **Dashboard badge.** A "Praxis-1 · SO-101 / Zero-shot" badge with the
   server's checkpoint and sampling settings from the session handshake.

Tests (on the Thor, with the client venv):

```bash
$PRAXIS_DIR/.venv-client/bin/python tests/test_stream_drop.py                   # URL outage
$PRAXIS_DIR/.venv-client/bin/python tests/test_device_cam.py /dev/v4l/by-path/... # device outage
```

`tools/jitter.py` compares the joint-target jitter of `so101_client.py
--log-jsonl` files (within a chunk and at chunk junctions).

## Notes and known issues

- **Zero-shot.** The checkpoint never saw this table, light or camera
  placement. Expect variance between runs: the take-out tasks failed first and succeeded later. Cube placement matters.
  Short imperative prompts work best ("Pick up the X and put it in the Y.").
- **Shaking with `FAST=1`.** 2 steps without video guidance gives rougher
  targets than the default preset. The server also offers per-session
  Savitzky-Golay smoothing (`--session '{"smoothing": "savgol"}'`) and
  real-time chunking (`"schedule": "rtc"`); compare them with `tools/jitter.py`.
- **USB.** A wrist camera behind two chained hubs dropped off the bus whenever
  the arm moved, and once took the arm's serial adapter with it. Give the wrist
  camera its own port on the Thor or a powered hub, and its cable slack.
- **Rest pose.** The client folds to `shoulder_lift -100, elbow_flex 95`. With
  our calibration the fold stops at about -86 / 82; the client's 25° check
  accepts that.
- **Tools.** `scripts/benchmark_inference.py` and `praxis.serve.latency` of
  praxis-1-oss accept the single-arm checkpoint only; time the SO-101 rig with
  `so101_client.py --fake-robot --log-jsonl`.
- The Jetson AI Lab guide recommends the `nvcr.io/nvidia/cuda:13.0.3-devel-ubuntu24.04`
  container; these scripts were run on the host.

## Credits

- [Praxis-1](https://runway.com/research/praxis-1-video-pretraining-to-robot-control)
  and [praxis-1-oss](https://github.com/runwayml/praxis-1-oss) by Runway
  (Apache-2.0); checkpoints on [Hugging Face](https://huggingface.co/collections/runwayml/praxis-1).
- [Jetson AI Lab: Praxis-1](https://www.jetson-ai-lab.com/models/praxis-1/) for the Thor setup;
  the Jetson AGX Thor illustration is from [NVIDIA Jetson AI Lab](https://www.jetson-ai-lab.com/).
- [LeRobot](https://github.com/huggingface/lerobot) for the SO-101 driver and
  [Positronic](https://github.com/Positronic-Robotics/positronic) for the client protocol.

## License

Apache-2.0 for the scripts and the wrapper in this repository. The model
weights and praxis-1-oss keep their own licenses.
