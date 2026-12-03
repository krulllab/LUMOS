"""Read the Glasgow cell photobleaching measurements (the paper's "H. Cells" dataset).

Layout: <cells_dir>/<cell type>/<batch>/<spot>/d.txt, one row per Raman shift, the shift then one column per
0.1 s frame (raw CCD counts). Each spot was recorded from before the laser opened to after it closed.
"""

from pathlib import Path

import numpy as np


def _laser_window(profile, laser_threshold):
    """First frame and one past the last frame above the threshold, or None when the laser never shows."""
    on = np.where(profile > laser_threshold)[0]
    return (int(on[0]), int(on[-1]) + 1) if len(on) else (None, None)


def load_spots(
    cells_dir,
    shift_range=(400.0, 1800.0),
    detector_offset=580.0,
    min_frames=100,
    start_intensity=300.0,
    align_percentile=25.0,
    align_tolerance=2.0,
    frame_duration=0.1,
):
    """Dark-subtracted frames of every usable spot, from laser on to laser off.

    The laser counts as on where the mean over shifts exceeds 1.05 x detector_offset. The dark level of a spot
    is the mean of its frames before and after the laser (the median over spots for a spot with none). Spots
    with fewer than min_frames laser frames are dropped.

    Leading frames are dropped while a spot is above start_intensity (counts over dark), then while it is above
    align_tolerance times the median start of the dimmest align_percentile % of spots, never leaving fewer than
    min_frames.

    Returns frames [N, W, T] float32 (zero past each spot's length), shifts [W], frame start times [T],
    labels [N] (the cell type) and lengths [N].
    """
    cells_dir = Path(cells_dir)
    laser_threshold = 1.05 * detector_offset
    spots, darks, shifts = [], [], None
    for cell_type in sorted(d.name for d in cells_dir.iterdir() if d.is_dir()):
        for batch in sorted(p for p in (cells_dir / cell_type).iterdir() if p.is_dir()):
            for spot in sorted(p for p in batch.iterdir() if p.is_dir()):
                if not ((spot / "d.txt").exists() and (spot / "d_times.txt").exists()):
                    continue
                data = np.loadtxt(spot / "d.txt")
                keep = (data[:, 0] >= shift_range[0]) & (data[:, 0] <= shift_range[1])
                frames = data[keep, 1:]
                shifts = data[keep, 0] if shifts is None else shifts
                profile = frames.mean(axis=0)
                t0, t1 = _laser_window(profile, laser_threshold)
                if t0 is None or t1 - t0 < min_frames:
                    continue
                outside = [f for f in (frames[:, :t0], frames[:, t1:]) if f.shape[1]]
                dark = float(np.concatenate(outside, axis=1).mean()) if outside else None
                if dark is not None:
                    darks.append(dark)
                level = detector_offset if dark is None else dark
                # First pass: trim leading frames while above the fixed start_intensity ceiling.
                while profile[t0] - level > start_intensity and t1 - t0 >= min_frames:
                    t0 += 1
                if t1 - t0 < min_frames or profile[t0] - level <= 0:
                    continue
                spots.append(dict(frames=frames, profile=profile, t0=t0, t1=t1, dark=dark, label=cell_type))

    median_dark = float(np.median(darks))
    for s in spots:
        s["dark"] = median_dark if s["dark"] is None else s["dark"]

    # Second pass: trim bright spots down to align_tolerance times the median start of the dimmest align_percentile %.
    starts = sorted(s["profile"][s["t0"]] - s["dark"] for s in spots)
    n_ref = max(1, int(len(starts) * align_percentile / 100.0))
    ceiling = float(np.median(starts[:n_ref])) * align_tolerance
    for s in spots:
        while s["profile"][s["t0"]] - s["dark"] > ceiling and s["t1"] - s["t0"] > min_frames:
            s["t0"] += 1

    lengths = np.array([s["t1"] - s["t0"] for s in spots], dtype=np.int64)
    out = np.zeros((len(spots), len(shifts), lengths.max()), dtype=np.float32)
    for i, s in enumerate(spots):
        out[i, :, : lengths[i]] = (s["frames"][:, s["t0"] : s["t1"]] - s["dark"]).astype(np.float32)
    times = np.arange(lengths.max()) * frame_duration
    return out, shifts, times, np.array([s["label"] for s in spots]), lengths
