"""Runway Praxis-1 (SO-101) remote-policy helpers for the SO-101 Isaac Lab environment.

The policy is served by ``python -m praxis.serve --config configs/serve_so101.yaml``
(praxis-1-oss, on the Jetson Thor). This client speaks the same protocol as Runway's
``demo/so101/so101_client.py``: Positronic's ``RemotePolicy`` over the websocket session
``ws://<host>:8000/api/v1/session``, with the client stack the server declares in its
handshake. That module is vendored unmodified (``vendor_praxis/praxis_so101_client.py``)
and supplies the codec, the gripper mapping, the session runner and the row interpolation.

What this module adds is the simulator side of the robot:

* **State.** Praxis was trained on LeRobot readings with ``use_degrees=True``: five joints
  in degrees around each motor's calibrated range midpoint, and ``gripper.pos`` in 0..100.
  Through the bench's real-arm calibration (``REAL_SO101_CALIBRATION``) a LeRobot degree is a
  sim degree plus a per-joint offset, ``(range_mid - 2047.5) * 360 / 4095``. The gripper is
  0..100 over the USD jaw range, as in the bench's own ``SO101JointMapper``.
* **Views.** ``image.exterior`` comes from the bench's overhead camera, ``image.wrist`` from
  its wrist camera, each fitted to a 416 px box like the real client.
* **Clock.** Positronic's ``Executor`` runs on the *simulation* clock, one row every 1/15 s of
  sim time (two 30 Hz control steps). ``latency_mode="realtime"`` charges every call's wall
  round trip to the sim clock: an answer becomes visible only after the sim has run for as
  long as the Thor took, and meanwhile the robot holds, as on the real arm.
  ``latency_mode="frozen"`` pauses the sim during each call (the latency-free upper bound).

Each episode is one fresh server session (fresh context), like Stop/Start on the dashboard.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np
import torch

from so101_bench.utils.groot import GR00TRemotePolicy
from so101_bench.utils.lerobot_calibration import (
    LEROBOT_JOINT_ORDER,
    REAL_SO101_CALIBRATION,
    SIM_LIMIT_MARGIN_DEG,
    STS3215_CENTER_POSITION,
    STS3215_DEGREES_PER_TICK,
    USD_SIM_JOINT_LIMITS_DEG,
)


def _client_module():
    """Runway's so101_client.py (vendored); imported lazily so a missing vendor dir fails late and clearly."""
    try:
        import praxis_so101_client as client
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "praxis_so101_client / positronic not found: put so101-thor-client/vendor_praxis on PYTHONPATH "
            "(run_praxis_hil.sh does)."
        ) from exc
    return client


# -- the dashboard of the real-arm client ------------------------------------------
# Runway's page (praxis_so101_client.Ui): live views, prompt, chunk / round trip /
# policy time, Start / Stop / Return to rest. The model badge is the one the Thor's
# so101_stream_client.py wrapper adds, tagged "Sim HIL" here.

_BADGE_HTML = """
    <div class="model-badge" aria-label="Model">
      <div class="mb-top">
        <span class="mb-name">Praxis-1 &middot; SO-101</span>
        <span class="mb-tag">Sim HIL</span>
      </div>
      <div id="model" class="mb-detail">Checkpoint shown after the session opens</div>
    </div>"""
_BADGE_CSS = """
  .model-badge { display: flex; flex-direction: column; gap: 6px; padding: 16px 20px;
    border-radius: var(--radius); color: #fff;
    background: linear-gradient(135deg, #4338ca 0%, #7c3aed 100%);
    box-shadow: 0 6px 20px rgba(76, 29, 149, 0.25); }
  .mb-top { display: flex; align-items: center; justify-content: space-between;
    gap: 12px; flex-wrap: wrap; }
  .mb-name { font-size: 24px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; }
  .mb-tag { flex: none; padding: 4px 12px; border-radius: 999px; background: #fff;
    color: #4338ca; font-size: 12px; font-weight: 800; letter-spacing: 0.08em;
    text-transform: uppercase; }
  .mb-detail { font-size: 13px; opacity: 0.88; font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere; }
</style>"""
_MODEL_JS = (
    "$('model').textContent = s.model ? s.model"
    " + (s.model_settings ? ' \\u00b7 ' + s.model_settings : '')"
    " : 'Checkpoint shown after the session opens';\n    "
)


def make_dashboard(client: Any, port: int, prompt: str, views: list[str], host: str = "127.0.0.1") -> Any:
    """Runway's client page with the model badge, serving on ``host:port``."""
    page = client.PAGE
    if '<aside class="panel">' in page and "$('policy').textContent =" in page and "</style>" in page:
        page = page.replace('<aside class="panel">', '<aside class="panel">' + _BADGE_HTML, 1)
        page = page.replace("</style>", _BADGE_CSS, 1)
        page = page.replace("$('policy').textContent =", _MODEL_JS + "$('policy').textContent =", 1)
        client.PAGE = page
    else:
        print("[praxis] dashboard layout changed upstream: no model badge", flush=True)
    return client.Ui(host, port, prompt, views)


#: Praxis's folded rest pose of the training episodes (LeRobot degrees, use_degrees=True).
PRAXIS_REST_DEG = (0.0, -100.0, 95.0, 70.0, 0.0)
N_ARM = 5


class PraxisJointMapper:
    """Sim radians <-> LeRobot ``use_degrees`` readings (5 joints in degrees, gripper 0..100)."""

    def __init__(self, device: str):
        self.device = device
        offsets = []
        for name in LEROBOT_JOINT_ORDER[:N_ARM]:
            cal = REAL_SO101_CALIBRATION[name]
            mid = (cal.range_min + cal.range_max) / 2.0
            offsets.append((mid - STS3215_CENTER_POSITION) * STS3215_DEGREES_PER_TICK)
        # lerobot_deg = sim_deg - offset ; sim_deg = lerobot_deg + offset
        self.offset_deg = torch.tensor(offsets, dtype=torch.float32, device=device)
        lims = [USD_SIM_JOINT_LIMITS_DEG[name] for name in LEROBOT_JOINT_ORDER]
        self.usd_min = torch.tensor([lo for lo, _ in lims], dtype=torch.float32, device=device)
        self.usd_max = torch.tensor([hi for _, hi in lims], dtype=torch.float32, device=device)

    def sim_to_reading(self, sim_rad: torch.Tensor) -> np.ndarray:
        deg = torch.clamp(sim_rad.to(torch.float32) * 180.0 / torch.pi, self.usd_min, self.usd_max)
        out = torch.empty(N_ARM + 1, dtype=torch.float32, device=deg.device)
        out[:N_ARM] = deg[:N_ARM] - self.offset_deg
        out[N_ARM] = (deg[N_ARM] - self.usd_min[N_ARM]) / (self.usd_max[N_ARM] - self.usd_min[N_ARM]) * 100.0
        return out.cpu().numpy().astype(np.float64)

    def reading_to_sim(self, reading: np.ndarray) -> torch.Tensor:
        r = torch.as_tensor(np.asarray(reading, np.float64), dtype=torch.float32, device=self.device)
        deg = torch.empty(N_ARM + 1, dtype=torch.float32, device=self.device)
        deg[:N_ARM] = r[:N_ARM] + self.offset_deg
        g = torch.clamp(r[N_ARM], 0.0, 100.0) / 100.0
        deg[N_ARM] = self.usd_min[N_ARM] + g * (self.usd_max[N_ARM] - self.usd_min[N_ARM])
        deg = torch.clamp(deg, self.usd_min + SIM_LIMIT_MARGIN_DEG, self.usd_max - SIM_LIMIT_MARGIN_DEG)
        return deg * torch.pi / 180.0


@dataclass
class ChunkRecord:
    sim_t: float  # sim seconds into the episode when the answer became visible
    rtt_ms: float  # wall round trip of the call
    policy_ms: float  # model time reported by the server
    rows: int


@dataclass
class EpisodeTiming:
    session_open_s: float = 0.0
    chunks: list[ChunkRecord] = field(default_factory=list)
    first_rows_sim_t: float | None = None
    rows_played: int = 0
    wall_start: float = field(default_factory=time.monotonic)

    def summary(self) -> dict[str, Any]:
        rtts = [c.rtt_ms for c in self.chunks]
        pol = [c.policy_ms for c in self.chunks]

        def pct(v: list[float], q: float) -> float | None:
            if not v:
                return None
            s = sorted(v)
            return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 1)

        return {
            "session_open_s": round(self.session_open_s, 2),
            "chunks": len(self.chunks),
            "first_rows_sim_s": None if self.first_rows_sim_t is None else round(self.first_rows_sim_t, 2),
            "rtt_ms_mean": round(statistics.fmean(rtts), 1) if rtts else None,
            "rtt_ms_p50": pct(rtts, 0.5),
            "rtt_ms_p90": pct(rtts, 0.9),
            "rtt_ms_max": round(max(rtts), 1) if rtts else None,
            "policy_ms_mean": round(statistics.fmean(pol), 1) if pol else None,
            "rows_played": self.rows_played,
            "wall_s": round(time.monotonic() - self.wall_start, 1),
        }


class PraxisRemotePolicy:
    """Praxis-1 SO-101 session driving the bench robot, one call per 15 Hz row of sim time.

    Same public surface as Cosmos3RemotePolicy/GR00TRemotePolicy (connect, reset,
    set_language_instruction, set_episode_initial_observation, get_action, _camera_frame).
    """

    def __init__(
        self,
        device: str,
        cameras: dict[str, dict[str, int]],
        url: str,
        control_dt: float,
        lang_instruction: str = "Place the object in the plastic bin.",
        grip_closed: float = 1.4,
        grip_open: float = 42.1,
        session_params: dict[str, Any] | None = None,
        latency_mode: str = "realtime",
        exterior_camera: str = "overhead",
        wrist_camera: str | None = "wrist",
        jpeg_quality: int = 90,
        connect_timeout_s: float = 1800.0,
        infer_timeout_s: float = 60.0,
        log_jsonl: Path | None = None,
        ui_port: int = 0,
    ):
        if latency_mode not in ("realtime", "frozen"):
            raise ValueError(f"latency_mode must be realtime or frozen, got {latency_mode!r}")
        self.client = _client_module()
        self.device = device
        self.cameras = cameras
        self.url = url
        self.control_dt = control_dt
        self.lang_instruction = lang_instruction
        self.grip = self.client.Grip(grip_closed, grip_open)
        self.session_params = dict(session_params or {})
        self.latency_mode = latency_mode
        self.views = {"exterior": exterior_camera}
        if wrist_camera:
            self.views["wrist"] = wrist_camera
        for view, cam in self.views.items():
            if cam not in cameras:
                raise KeyError(f"Praxis view {view!r} needs sim camera {cam!r}; have {list(cameras)}")
        self.jpeg_quality = jpeg_quality
        self.connect_timeout_s = connect_timeout_s
        self.infer_timeout_s = infer_timeout_s
        self.mapper = PraxisJointMapper(device)
        self.sub = max(1, round(1.0 / (self.client.FPS * control_dt)))  # control steps per row (2 at 30 Hz)
        self.log_path = log_jsonl
        self._log = open(log_jsonl, "a") if log_jsonl else None
        self.meta: dict[str, Any] = {}
        self._run: Any = None
        self._calls: Any = None
        self._step = 0
        self._pending: list[np.ndarray] = []
        self._cmd: np.ndarray | None = None
        self._seen = 0
        self.timing = EpisodeTiming()
        self.episode_label = ""
        self.ui = None
        if ui_port:
            self.ui = make_dashboard(self.client, ui_port, lang_instruction, list(self.views))
            self.ui.update(mode="running", phase="starting the simulation")
            print(f"[praxis] dashboard: {self.ui.url}", flush=True)

    # -- clock -----------------------------------------------------------------------

    def _now_ns(self) -> int:
        return round(self._step * self.control_dt * 1e9)

    @property
    def sim_time_s(self) -> float:
        return self._step * self.control_dt

    # -- session ---------------------------------------------------------------------

    def _query(self) -> str:
        q: dict[str, str] = {"views": str(len(self.views)), "prompt": self.lang_instruction}
        q["grip_closed"] = json.dumps(self.grip.closed)
        q["grip_open"] = json.dumps(self.grip.open)
        for k, v in self.session_params.items():
            q[k] = json.dumps(v)
        return urlencode(q)

    def connect(self) -> None:
        """The session opens per episode (reset); this only checks the vendored client."""
        print(f"[INFO]: Praxis server {self.url}, latency mode {self.latency_mode}, "
              f"{self.sub} control steps per 15 Hz row, session {self.session_params or 'server defaults'}")

    def _close_run(self) -> None:
        if self._run is not None:
            try:
                self.client.report_schedule(self._run.runtime.metadata_snapshot())
            except Exception:
                pass
            self._run.close()
            self._run = None

    def reset(self, initial_visual_obs: dict | None = None, *, reset_remote: bool = True) -> None:
        del initial_visual_obs, reset_remote  # every episode gets a fresh session
        self._close_run()
        from positronic.policy.executor import Executor

        self._step = 0
        self._pending, self._cmd, self._seen = [], None, 0
        self.timing = EpisodeTiming()
        self._calls = self.client.CallLog()
        # The call log times each call on the wall clock (the Thor round trip); the
        # executor below runs on the sim clock.
        policy = self.client.make_policy(
            self.url, self._query(), self.grip, self._calls, time.monotonic_ns,
            headers=None, connect_timeout=self.connect_timeout_s,
            recv_timeout=self.infer_timeout_s, jpeg_quality=self.jpeg_quality,
        )
        run = self.client.PolicyRun(policy, self._now_ns, virtual=True)
        run.runtime = Executor(self._now_ns, simulated=True,
                               charge_inference_time=self.latency_mode == "realtime")
        t0 = time.monotonic()
        self.meta = run.open(None)
        self.timing.session_open_s = time.monotonic() - t0
        if self.client.on_grid_offsets(self.meta):
            raise RuntimeError("the server declares frame-stack offsets on the row grid; redeploy the so101 server")
        self._run = run
        if self.ui is not None:
            settings = ", ".join(x for x in (
                self.meta.get("num_steps") is not None and f"{self.meta['num_steps']} steps",
                self.meta.get("cfg_video_scale") is not None and f"video CFG {self.meta['cfg_video_scale']}",
                self.meta.get("schedule"), f"latency {self.latency_mode}") if x)
            self.ui.update(model=self.meta.get("arm") or "unknown", model_settings=settings, mode="running",
                           phase=f"episode {self.episode_label}: running", message="", chunk=None,
                           rows=None, rtt_ms=None, policy_ms=None, effective_prompt=self.lang_instruction)
        print(f"[praxis] session open in {self.timing.session_open_s:.1f}s: {self.meta.get('arm')} "
              f"views {self.meta.get('views')}, schedule {self.meta.get('schedule', 'chunked')}, "
              f"steps {self.meta.get('num_steps')}, cfg_video {self.meta.get('cfg_video_scale')}, "
              f"context {self.meta.get('max_context_chunks')}, grip {self.meta.get('grip_range')}", flush=True)

    def take_skip_request(self) -> bool:
        """Stop or Return to rest on the dashboard: end the episode (the sim goes on)."""
        if self.ui is None:
            return False
        command = self.ui.take()
        self.ui.interrupt.clear()
        return command in ("stop", "rest")

    def show(self, **values: Any) -> None:
        if self.ui is not None:
            self.ui.update(**values)

    def close(self) -> None:
        self._close_run()
        if self.ui is not None:
            self.ui.update(mode="idle")
            self.ui.close()
            self.ui = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def set_language_instruction(self, instruction: str) -> None:
        self.lang_instruction = instruction
        if self.ui is not None:
            self.ui.set_prompt(instruction)

    def set_episode_initial_observation(self, visual_obs: dict) -> None:
        del visual_obs  # no working-memory conditioning

    # -- observation -----------------------------------------------------------------

    def _camera_frame(self, visual_obs: dict, camera: str, env_index: int = 0) -> np.ndarray:
        key = f"rgb_{camera}"
        image = visual_obs[key]
        if isinstance(image, torch.Tensor):
            if image.ndim >= 4:
                image = image[env_index]
        else:
            image = np.asarray(image)
            if image.ndim >= 4:
                image = image[env_index]
        return GR00TRemotePolicy._to_uint8_rgb(image)

    def rest_sim_radians(self) -> torch.Tensor:
        """Praxis's training rest pose, gripper at the closed reading, in sim radians."""
        return self.mapper.reading_to_sim(np.array([*PRAXIS_REST_DEG, self.grip.closed]))

    # -- control ---------------------------------------------------------------------

    def get_action(self, joint_positions: torch.Tensor, visual_obs: dict) -> torch.Tensor:
        """The joint target of this control step. Call once per env step."""
        if self._run is None:
            raise RuntimeError("Call reset() before get_action().")
        reading = self.mapper.sim_to_reading(joint_positions)
        if self._cmd is None:
            self._cmd = reading.copy()
        if self._step % self.sub == 0:  # a 15 Hz row
            frames = {v: self.client.fit_frame(self._camera_frame(visual_obs, cam)) for v, cam in self.views.items()}
            if self.ui is not None:
                for view, frame in frames.items():
                    self.ui.publish(view, frame)
                # the joints panel, as the real client fills it (LeRobot degrees, gripper 0..100)
                self.ui.update(state=[round(float(x), 1) for x in reading])
                typed = self.ui.get_prompt()
                if typed != self.lang_instruction:  # a prompt typed on the page goes with the next request
                    print(f"[praxis] prompt from the dashboard: {typed!r}", flush=True)
                    self.lang_instruction = typed
            obs = self.client.observation(reading, frames, self.lang_instruction, self.grip)
            steps, _due = self._run.step(obs)
            for call in self._calls.since(self._seen):
                self._seen += 1
                rec = ChunkRecord(self.sim_time_s, call.seconds * 1e3,
                                  float(call.served.get("infer_ms", 0.0)), len(call.rows))
                self.timing.chunks.append(rec)
                if self.timing.first_rows_sim_t is None:
                    self.timing.first_rows_sim_t = self.sim_time_s
                if self.ui is not None:
                    self.ui.update(chunk=self._seen, rows=rec.rows, rtt_ms=round(rec.rtt_ms),
                                   policy_ms=round(rec.policy_ms), effective_prompt=call.prompt)
                print(f"[praxis] chunk {self._seen}: t={rec.sim_t:6.2f}s sim, {rec.rows} rows, "
                      f"rtt {rec.rtt_ms:.0f} ms (policy {rec.policy_ms:.0f} ms)", flush=True)
                if self._log is not None:
                    self._log.write(json.dumps({"episode": self.episode_label, "chunk": self._seen,
                                                "sim_t": rec.sim_t, "rtt_ms": rec.rtt_ms,
                                                "policy_ms": rec.policy_ms, "rows": rec.rows,
                                                "served": call.served}) + "\n")
                    self._log.flush()
            row = None
            for commands in steps:
                row = self.client.targets(commands, self.grip) if commands else row
            if row is not None:
                self._pending = list(self.client.interpolate_rows(self._cmd, row, self.sub))
                self.timing.rows_played += 1
        if self._pending:
            self._cmd = self._pending.pop(0)
        self._step += 1
        return self.mapper.reading_to_sim(self._cmd)
