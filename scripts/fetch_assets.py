"""Fetch the official dyna_taku MJCF model from google-deepmind/mujoco_menagerie."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
TARGET_DIR = ASSETS_DIR / "dyna_taku"


def fetch_dyna_taku(force: bool = False) -> Path:
    if TARGET_DIR.exists() and not force:
        print(f"dyna_taku already present at {TARGET_DIR}")
        return TARGET_DIR

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_repo = Path(tmp) / "menagerie"
        subprocess.run(
            [
                "git",
                "clone",
                "--depth=1",
                "--filter=blob:none",
                "--sparse",
                MENAGERIE_URL,
                str(tmp_repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_repo), "sparse-checkout", "set", "dyna_taku"],
            check=True,
        )
        src = tmp_repo / "dyna_taku"
        if not src.exists():
            raise FileNotFoundError(f"dyna_taku not found in {MENAGERIE_URL}")
        if TARGET_DIR.exists():
            shutil.rmtree(TARGET_DIR)
        shutil.copytree(src, TARGET_DIR)

    print(f"Fetched dyna_taku to {TARGET_DIR}")
    return TARGET_DIR


if __name__ == "__main__":
    fetch_dyna_taku()
