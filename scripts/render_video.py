"""1-command 1080p60 MP4 export for the Dual-Taku Laundry Relay."""

from __future__ import annotations

import argparse

from multi_taku.render import render_laundry_relay


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the Dual-Taku Laundry Relay to an H.264 MP4"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/laundry_relay.mp4",
        help="Output MP4 path (default: outputs/laundry_relay.mp4)",
    )
    parser.add_argument("--width", type=int, default=1920, help="Video width")
    parser.add_argument("--height", type=int, default=1080, help="Video height")
    parser.add_argument("--fps", type=int, default=60, help="Frames per second")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.35,
        help="Simulation-to-video speed multiplier (1.35 -> ~20.3s clip)",
    )
    parser.add_argument(
        "--no-pip",
        action="store_true",
        help="Disable corner Picture-in-Picture feeds from Taku's built-in head cameras",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable bottom-left phase status pill",
    )
    args = parser.parse_args()

    render_laundry_relay(
        out_path=args.out,
        width=args.width,
        height=args.height,
        fps=args.fps,
        speed=args.speed,
        include_pip=not args.no_pip,
        include_hud=not args.no_hud,
    )


if __name__ == "__main__":
    main()
