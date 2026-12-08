"""Shared Eclipse SUMO environment helpers."""

from __future__ import annotations

import os
from pathlib import Path

import sumo
import sumolib


def ensure_sumo_env() -> str:
    """Configure SUMO_HOME and PATH for embedded eclipse-sumo wheels."""
    sumo_home = str(sumo.SUMO_HOME)
    os.environ["SUMO_HOME"] = sumo_home
    bin_dir = str(Path(sumo_home) / "bin")
    current_path = os.environ.get("PATH", "")
    if bin_dir not in current_path:
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current_path}"
    return sumo_home


def get_sumo_binary(name: str) -> str:
    """Return full path to a SUMO executable (sumo, netconvert, duarouter)."""
    ensure_sumo_env()
    return sumolib.checkBinary(name)
