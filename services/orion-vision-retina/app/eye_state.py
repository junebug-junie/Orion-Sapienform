"""Can this webcam see right now, and if not, why.

A laptop camera is often blind on purpose: Juniper pauses it for a video call,
or closes the lid or the shutter while the laptop stays awake. None of those is
"nobody is there". So a blind webcam publishes NO frame: orion-vision-window
turns silence into presence `unknown` (camera dark), never `absent`. A black
picture would have done the opposite: the detector finds no person in it, and
the presence row reads "gone".

The reason is reported in system health (`eye_state`).
"""

from __future__ import annotations

import os

import numpy as np

SEEING = "seeing"
PAUSED = "paused"      # the pause file exists: the device is released
COVERED = "covered"    # the picture is black: lid closed, shutter, or no light
NO_FRAME = "no_frame"  # device missing, held by another program, or failing


def is_paused(pause_file: str | None) -> bool:
    """The switch is a file's existence, so it survives a restart and needs
    no network. An unreadable path raises nothing and reads as not paused."""
    return bool(pause_file) and os.path.exists(pause_file)


def set_paused(pause_file: str, paused: bool) -> None:
    """Flip the switch file. Raises OSError when the folder cannot be written.

    This container writes as root and Juniper's own switch script runs as her, so
    the file is left writable by all: `rm` in a terminal would otherwise stop to ask."""
    if paused:
        with open(pause_file, "a", encoding="utf-8"):
            pass
        try:
            os.chmod(pause_file, 0o666)
        except PermissionError:
            pass  # her script made it: already hers
        return
    try:
        os.unlink(pause_file)
    except FileNotFoundError:
        pass


def brightness(frame) -> float:
    """How bright the bright parts of the picture are (0-255).

    The 99th percentile, not the mean: a dark room with a face lit by the
    screen has a low mean and is still worth seeing."""
    return float(np.percentile(np.asarray(frame)[::8, ::8], 99))


def is_covered(level: float, *, max_brightness: float) -> bool:
    """True when even the bright parts of the picture are black. 0 disables."""
    return max_brightness > 0 and level <= max_brightness
