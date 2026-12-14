# Multi-Taku Coordination in MuJoCo

Physical dual-robot coordination built on Dyna Robotics' open-source [`dyna_taku`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/dyna_taku) MJCF model in MuJoCo (`MjSpec`).

Two 100 kg Dyna Taku mobile manipulators (62 total actuators) coordinate a **physically simulated laundry basket relay**—no kinematic welds, no teleporting:
1. **Taku 1** bimanually grasps a free-jointed laundry basket off the washer counter using its parallel DynaClaw grippers.
2. **Taku 1** executes a **holonomic 4-wheel swerve + 180° turn** to the center handoff zone while **Taku 2** stages and tracks with active 3-DoF neck gaze.
3. **Taku 2** aligns onto the outer grasp rails for a **real dual-grasp mid-air physical load transfer**, then **Taku 1** releases and lifts clear.
4. **Taku 2** swerves 180° to the dryer counter and places the basket down squarely while **Taku 1** returns to ready stance.

---

## Quick Start

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Fetch dyna_taku MJCF & meshes from google-deepmind/mujoco_menagerie
uv run python scripts/fetch_assets.py

# 3. Run the live Dual-Taku Laundry Relay in MuJoCo
# (Use `mjpython` on macOS, `python` on Linux/Windows)
uv run mjpython scripts/run_sim.py --relay
```

### Other Modes

```bash
# Render a 1080p60 H.264 MP4 with orbit camera + built-in Taku head-cam PiP feeds
uv run python scripts/render_video.py

# Render clean cinema-only MP4 (no PiP / no HUD)
uv run python scripts/render_video.py --no-pip --no-hud --out outputs/laundry_relay_clean.mp4

# Synchronized holonomic swerve + dual-arm IK + mutual gaze sanity demo
uv run mjpython scripts/run_sim.py --demo

# Fast headless physics verification (no GUI)
uv run python scripts/run_sim.py --relay --headless-steps 23000
```

---

## Architecture

| Module | Role |
|---|---|
| `src/multi_taku/scene.py` | Composes two `dyna_taku` models (`taku_1/`, `taku_2/`) via `mujoco.MjSpec` + studio laundry bay & 4-rail basket |
| `src/multi_taku/swerve.py` | Exact 4-wheel holonomic swerve mixer (dynamic wheel geometry lookup, unwrapped shortest-angle steering, wheel-flip optimization, scrub attenuation) + SE(2) pose tracker |
| `src/multi_taku/ik.py` | Per-robot damped least-squares Jacobian differential IK (`mj_jacSite`) with `qfrc_bias / kp` gravity feedforward + analytical 3-DoF neck `ActiveGaze` |
| `src/multi_taku/controller.py` | Unified `TakuController(model, data, prefix)` wrapping all 31 actuators per robot |
| `src/multi_taku/coordinator.py` | 13-phase `LaundryRelayCoordinator` FSM with minimum-jerk trajectories and closed-loop live handle tracking |
| `src/multi_taku/render.py` | Offscreen 1080p60 cinema orbit camera + built-in head-camera PiP compositor → H.264 MP4 |

---

## Roadmap

- [x] Multi-Taku `MjSpec` scene composition (62 actuators) + commercial laundromat environment
- [x] Classical whole-body control stack (4-wheel holonomic swerve, dual-arm differential IK + gravity feedforward, active 3-DoF gaze)
- [x] Real-contact dual-grasp laundry relay + 1080p60 cinema/PiP renderer
- [ ] Domain-randomized demonstration collection from onboard stereo head & wrist cameras
- [ ] Decentralized visuomotor policies (ACT / Diffusion Policy) & RL whole-body control for multi-Taku coordination

---

## Credits & License

- Robot model: [`dyna_taku`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/dyna_taku) by [Dyna Robotics](https://github.com/dyna-robotics/dyna_robot_description) via Google DeepMind's MuJoCo Menagerie (Apache 2.0).
- Code in this repository is released under Apache 2.0.
