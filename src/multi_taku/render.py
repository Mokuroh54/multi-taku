"""Offscreen 1080p60 cinema + PiP video renderer for the Dual-Taku Laundry Relay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from multi_taku.controller import TakuController
from multi_taku.coordinator import LaundryRelayCoordinator
from multi_taku.scene import compile_dual_taku

PHASE_LABELS: dict[str, str] = {
    "T1_PREGRASP": "1. Bimanual Approach (Taku 1)",
    "T1_DESCEND": "1. Bimanual Grasp (Taku 1)",
    "T1_CLOSE": "1. DynaClaw Pinch (Taku 1)",
    "T1_LIFT": "2. Lift & Stabilize",
    "SWERVE_TO_HANDOFF": "3. Holonomic Swerve + 180° Turn",
    "T2_APPROACH": "4. Partner Approach (Taku 2)",
    "T2_PREGRASP": "4. Handoff Alignment",
    "T2_DESCEND": "4. Handoff Alignment",
    "DUAL_GRASP": "5. Dual-Grasp Physical Handoff",
    "T1_RELEASE": "5. Load Transfer Complete",
    "SWERVE_TO_DRYER": "6. Holonomic Swerve to Dryer",
    "T2_PLACE": "7. Precision Placement",
    "T2_RELEASE": "7. Release & Clear",
    "T2_TURN_BACK": "8. Regroup",
    "CELEBRATE": "Relay Complete!",
    "DONE": "Relay Complete!",
}


@dataclass(frozen=True)
class CameraKeyframe:
    t: float
    lookat: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float


# Keyframes tuned for the ~26.4s Dual-Taku Laundry Relay + Celebration
CAMERA_KEYFRAMES: tuple[CameraKeyframe, ...] = (
    CameraKeyframe(0.0, (-0.95, 0.00, 0.88), 3.60, 114.0, -18.0),
    CameraKeyframe(4.0, (-0.85, 0.00, 0.90), 3.65, 108.0, -19.0),
    CameraKeyframe(8.5, (-0.08, 0.00, 0.90), 3.70, 94.0, -20.0),
    CameraKeyframe(11.5, (0.00, 0.00, 0.88), 2.75, 86.0, -16.0),
    CameraKeyframe(14.5, (0.05, 0.00, 0.88), 2.95, 84.0, -17.0),
    CameraKeyframe(19.0, (0.75, 0.00, 0.88), 3.65, 72.0, -18.0),
    CameraKeyframe(21.2, (0.70, 0.00, 0.90), 3.70, 78.0, -18.0),
    CameraKeyframe(24.6, (-0.05, 0.00, 1.05), 3.90, 90.0, -16.0),
    CameraKeyframe(27.4, (-0.05, 0.00, 1.08), 4.10, 92.0, -16.0),
)


def _min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _apply_cinema_camera(cam: mujoco.MjvCamera, sim_t: float) -> None:
    """Interpolate smooth keyframed orbit/zoom camera at simulation time `sim_t`."""
    kfs = CAMERA_KEYFRAMES
    if sim_t <= kfs[0].t:
        kf = kfs[0]
        cam.lookat[:] = kf.lookat
        cam.distance = kf.distance
        cam.azimuth = kf.azimuth
        cam.elevation = kf.elevation
        return
    if sim_t >= kfs[-1].t:
        kf = kfs[-1]
        cam.lookat[:] = kf.lookat
        cam.distance = kf.distance
        cam.azimuth = kf.azimuth
        cam.elevation = kf.elevation
        return

    for i in range(len(kfs) - 1):
        a, b = kfs[i], kfs[i + 1]
        if a.t <= sim_t <= b.t:
            alpha = _min_jerk((sim_t - a.t) / max(1e-6, b.t - a.t))
            cam.lookat[:] = [
                (1.0 - alpha) * a.lookat[j] + alpha * b.lookat[j] for j in range(3)
            ]
            cam.distance = (1.0 - alpha) * a.distance + alpha * b.distance
            cam.azimuth = (1.0 - alpha) * a.azimuth + alpha * b.azimuth
            cam.elevation = (1.0 - alpha) * a.elevation + alpha * b.elevation
            return


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _overlay_pip(
    frame: np.ndarray,
    pip_img: np.ndarray,
    x: int,
    y: int,
    label: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    border: int = 2,
) -> None:
    """Composite a framed Picture-in-Picture sensor feed with a subtle label bar."""
    ph, pw = pip_img.shape[:2]
    # Border rectangle
    frame[y - border : y + ph + border, x - border : x + pw + border] = (235, 240, 246)
    frame[y : y + ph, x : x + pw] = pip_img

    # Semi-transparent dark caption strip at top of PiP
    bar_h = max(20, int(ph * 0.14))
    strip = frame[y : y + bar_h, x : x + pw].astype(np.float32)
    frame[y : y + bar_h, x : x + pw] = (strip * 0.35 + 14.0).astype(np.uint8)

    # Render crisp text onto the strip via PIL
    pil_strip = Image.fromarray(frame[y : y + bar_h, x : x + pw])
    draw = ImageDraw.Draw(pil_strip)
    draw.text((8, max(2, (bar_h - 14) // 2)), label, fill=(242, 246, 250), font=font)
    frame[y : y + bar_h, x : x + pw] = np.asarray(pil_strip)


def _overlay_hud(
    frame: np.ndarray,
    phase: str,
    sim_t: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    """Add a minimal bottom-left status pill."""
    h, w = frame.shape[:2]
    label = f"{PHASE_LABELS.get(phase, phase)}   |   t = {sim_t:4.1f}s"
    pad_x, pad_y = 14, 9
    dummy = Image.new("RGB", (1, 1))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    x0 = int(w * 0.02)
    y0 = h - bh - int(h * 0.03)

    patch = frame[y0 : y0 + bh, x0 : x0 + bw].astype(np.float32)
    frame[y0 : y0 + bh, x0 : x0 + bw] = (patch * 0.30 + 14.0).astype(np.uint8)

    pil_patch = Image.fromarray(frame[y0 : y0 + bh, x0 : x0 + bw])
    draw = ImageDraw.Draw(pil_patch)
    draw.text((pad_x, pad_y - 1), label, fill=(245, 248, 252), font=font)
    frame[y0 : y0 + bh, x0 : x0 + bw] = np.asarray(pil_patch)


def render_laundry_relay(
    out_path: str | Path = "outputs/laundry_relay.mp4",
    width: int = 1920,
    height: int = 1080,
    fps: int = 60,
    speed: float = 1.35,
    duration_sim: float = 27.4,
    include_pip: bool = True,
    include_hud: bool = True,
) -> Path:
    """Simulate and render the Dual-Taku Laundry Relay to an H.264 MP4."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model, data = compile_dual_taku(include_laundry_bay=True, layout="relay")
    t1 = TakuController(model, data, "taku_1/")
    t2 = TakuController(model, data, "taku_2/")
    coord = LaundryRelayCoordinator(model, data, t1, t2)

    main_renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)

    pip_w = int(round(width * 0.19))
    pip_h = int(round(pip_w * 9 / 16))
    pip_renderer = (
        mujoco.Renderer(model, height=pip_h, width=pip_w) if include_pip else None
    )
    cam_t1 = "taku_1/head_camera_left_optical_center_frame"
    cam_t2 = "taku_2/head_camera_left_optical_center_frame"

    pip_font = _load_font(max(12, int(height * 0.013)))
    hud_font = _load_font(max(16, int(height * 0.018)))

    dt = float(model.opt.timestep)
    sim_dt_per_frame = speed / float(fps)
    total_frames = int(round(duration_sim / sim_dt_per_frame))

    print(
        f"Rendering {total_frames} frames ({total_frames / fps:.1f}s @ {fps}fps, "
        f"{width}x{height}, speed={speed}x, pip={include_pip}) -> {out}"
    )

    writer = imageio.get_writer(
        str(out),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=8,
        ffmpeg_params=[
            "-profile:v",
            "high",
            "-level",
            "4.2",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
        ],
    )

    try:
        next_frame_t = 0.0
        for frame_idx in range(total_frames):
            while float(data.time) < next_frame_t - 1e-9:
                coord.step()
                mujoco.mj_step(model, data)
            if frame_idx == 0:
                mujoco.mj_forward(model, data)

            _apply_cinema_camera(cam, float(data.time))
            main_renderer.update_scene(data, camera=cam)
            frame = main_renderer.render().copy()

            if pip_renderer is not None:
                margin = int(round(width * 0.018))
                pip_renderer.update_scene(data, camera=cam_t1)
                pip1 = pip_renderer.render()
                _overlay_pip(frame, pip1, margin, margin, "TAKU 1 · HEAD CAM", pip_font)

                pip_renderer.update_scene(data, camera=cam_t2)
                pip2 = pip_renderer.render()
                _overlay_pip(
                    frame,
                    pip2,
                    width - pip_w - margin,
                    margin,
                    "TAKU 2 · HEAD CAM",
                    pip_font,
                )

            if include_hud:
                _overlay_hud(frame, coord.phase, float(data.time), hud_font)

            writer.append_data(frame)
            next_frame_t += sim_dt_per_frame

            if (frame_idx + 1) % max(1, fps * 3) == 0 or frame_idx + 1 == total_frames:
                print(
                    f"  frame {frame_idx + 1:4d}/{total_frames} "
                    f"(sim t={data.time:5.2f}s, phase={coord.phase})"
                )
    finally:
        writer.close()
        main_renderer.close()
        if pip_renderer is not None:
            pip_renderer.close()

    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Saved {out} ({size_mb:.2f} MiB)")
    return out
