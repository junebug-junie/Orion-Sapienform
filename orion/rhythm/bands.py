"""Census band edges from the 2026-12-02 rhythm design.

Band 0 is 0.03 s to 15 s. Band 1 is 90 s to 5 min. The open interval between
those edges is the design hole. A configured period of 30 s or less that
falls in the hole is band 0 (reflex), unless the notes say the band is the
live census band and the 30 s figure is only the scheduler target. A longer
hole period may stay on band 1 when the clock notes name the hole. Band 4's
floor is 20 h: 12 h is already band 3's ceiling, and the census names the day
as 24 h.
"""

from __future__ import annotations

BAND_MIN_SEC = {
    0: 0.03,
    1: 90.0,
    2: 8 * 60.0,
    3: 1.5 * 60 * 60.0,
    4: 20 * 60 * 60.0,
    5: 7 * 24 * 60 * 60.0,
}
BAND_MAX_SEC = {
    0: 15.0,
    1: 5 * 60.0,
    2: 60 * 60.0,
    3: 12 * 60 * 60.0,
    4: 24 * 60 * 60.0,
    5: 30 * 24 * 60 * 60.0,
}
# (band 0 ceiling, band 1 floor). 100 s physiology is already inside band 1.
HOLE_LO_SEC = 15.0
HOLE_HI_SEC = 90.0
REGISTRY = "config/rhythm/clocks.yaml"
# A median gap more than this many times the configured period: the rows are not this loop's ticks.
SOURCE_MISMATCH_FACTOR = 10


def band_verdict(
    band: int,
    configured_sec: float | None,
    median_tick_gap_sec: float | None,
    burst: bool,
) -> str | None:
    """One measured clock against its band: ``source_mismatch``, ``below_band``, ``above_band``, or None.

    None means inside the band, or not checkable: an event-driven clock (``configured_sec`` null), a burst, no
    median gap, or a band with no range. The measure pass logs the same verdict (rhythm_band_alarm,
    rhythm_source_mismatch); the census carries it per clock so a reader does not recompute the bands.
    """
    if configured_sec is None or burst or median_tick_gap_sec is None:
        return None
    gap = float(median_tick_gap_sec)
    if gap > SOURCE_MISMATCH_FACTOR * configured_sec:
        return "source_mismatch"
    lo = BAND_MIN_SEC.get(band)
    hi = BAND_MAX_SEC.get(band)
    if lo is None or hi is None:
        return None
    if gap < lo:
        return "below_band"
    if gap > hi:
        return "above_band"
    return None


def _fmt(seconds: float) -> str:
    text = f"{seconds:g}"
    return text


def _band_follows_census(notes_l: str) -> bool:
    """Notes that place the band on the live census median, not the scheduler."""
    return "configured" in notes_l and "census band" in notes_l


def configured_band_problem(
    clock_id: str,
    band: int,
    configured_sec: float | None,
    notes: str,
) -> str | None:
    """A check() message when ``configured_sec`` sits outside its band.

    None means the placement is inside the band, in the 15 s–90 s hole on the
    reviewed side, named as the live census band, or already explained as a
    measured median that is slower than the poll. Event-driven clocks
    (``configured_sec`` null) are skipped.
    """
    if configured_sec is None:
        return None
    if band not in BAND_MIN_SEC or band not in BAND_MAX_SEC:
        return f"clock {clock_id!r} band {band} has no range in {REGISTRY}."
    lo = BAND_MIN_SEC[band]
    hi = BAND_MAX_SEC[band]
    if lo <= configured_sec <= hi:
        return None
    in_hole = HOLE_LO_SEC < configured_sec < HOLE_HI_SEC
    notes_l = notes.lower()
    if in_hole and configured_sec <= 30:
        if band == 0 or _band_follows_census(notes_l):
            return None
        return (
            f"clock {clock_id!r} configured_sec {configured_sec:g} is in the 15s–90s hole "
            f"and band {band}. Reviewed placement for a period of 30 s or less is band 0. "
            f"Fix: set band: 0 in {REGISTRY}."
        )
    if in_hole and band == 1 and "hole" in notes_l:
        return None
    if in_hole:
        return (
            f"clock {clock_id!r} configured_sec {configured_sec:g} is in the 15s–90s hole "
            f"on band {band}. A period above 30 s may stay on band 1 when the notes name the hole. "
            f"Fix: add that note, or move the band, in {REGISTRY}."
        )
    if "configured" in notes_l and ("measured" in notes_l or "live" in notes_l):
        return None
    return (
        f"clock {clock_id!r} configured_sec {configured_sec:g} is outside band {band} "
        f"[{_fmt(lo)}, {_fmt(hi)}]. "
        f"Fix: move the band, or note that the band is the measured median and the "
        f"configured period is the poll, in {REGISTRY}."
    )
